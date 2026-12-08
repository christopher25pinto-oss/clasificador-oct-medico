"""
reentrenar_periodico.py  (version 2)

Ciclo de mejora continua: continua el fine-tuning del modelo vigente incorporando imagenes nuevas
VALIDADAS POR UN ESPECIALISTA (nuevos_datos_validacion/<CLASE>/, generadas desde la app con "Guardar
correccion") y solo reemplaza el modelo vigente si no hay regresion en VALIDACION.

Cambios respecto a la version 1:
 1. CORRECCION DE UN ERROR: las etiquetas de las imagenes nuevas se calculaban con ImageFolder, que
    numera solo las carpetas que existen. Si habia correcciones de, por ejemplo, solo ERM y RVO, esas
    imagenes recibian los indices 0 y 1 (AMD y CNV) en vez de 4 y 6. Ahora el indice se toma de CLASES.
 2. La decision de reemplazo se toma con el conjunto de VALIDACION (F1 macro y recall por clase),
    no con el de test; el test solo se informa despues, sin influir en la decision.
 3. Se descartan las imagenes nuevas que sean copias exactas (md5) de imagenes de validacion o test.
 4. El reentrenamiento usa muestreo balanceado por clase (igual que el entrenamiento original).
 5. Semilla fija y registro de cada ciclo en registro_reentrenamientos.csv.

Importante: este modulo es un PROTOTIPO. Con pocas imagenes nuevas, el efecto sobre clases raras es
muy variable; por eso la decision exige no empeorar ninguna clase mas de TOLERANCIA_RECALL.
"""

import csv
import hashlib
import os
import random
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, models, transforms

# ============ CONFIGURA ESTAS RUTAS ============
DATASET_DIR = r"C:\Users\USER\Descargas\dataset_final"            # SIN recorte
CARPETA_NUEVOS_DATOS = r"C:\Users\USER\Descargas\nuevos_datos_validacion"
MODELO_VIGENTE = "mejor_modelo_oct.pt"
CARPETA_VERSIONES = "versiones_modelo"
LOG_REENTRENAMIENTOS = "registro_reentrenamientos.csv"
MINIMO_IMAGENES_NUEVAS = 15
# ==============================================

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCAS_REENTRENAMIENTO = 5
CLASES = ["AMD", "CNV", "DME", "DRUSEN", "ERM", "NORMAL", "RVO"]
GAMMA_FOCAL = 2.0
TOLERANCIA_RECALL = 0.10      # ninguna clase puede bajar mas de 10 puntos de recall en validacion
SEMILLA = 42
EXT = {".jpg", ".jpeg", ".png"}

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()


class ConjuntoCorregido(Dataset):
    """Imagenes nuevas con el indice de clase tomado SIEMPRE de CLASES (no de las carpetas presentes)."""

    def __init__(self, muestras, transform):
        self.samples = muestras          # lista de (ruta, indice_clase)
        self.targets = [lab for _, lab in muestras]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ruta, lab = self.samples[i]
        return self.transform(Image.open(ruta).convert("RGB")), lab


def es_imagen(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in EXT and not p.name.startswith(".")


def md5(ruta) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def listar_nuevas():
    """Devuelve [(ruta, indice_clase)] y las carpetas que no corresponden a ninguna clase."""
    muestras, desconocidas = [], []
    raiz = Path(CARPETA_NUEVOS_DATOS)
    if not raiz.is_dir():
        return muestras, desconocidas
    for carpeta in sorted(p for p in raiz.iterdir() if p.is_dir()):
        if carpeta.name not in CLASES:
            desconocidas.append(carpeta.name)
            continue
        for img in sorted(carpeta.iterdir()):
            if es_imagen(img):
                muestras.append((img, CLASES.index(carpeta.name)))
    return muestras, desconocidas


def filtrar_duplicados(muestras):
    """Quita las imagenes nuevas que son copias exactas de imagenes de validacion o test."""
    protegidos = set()
    for split in ("val", "test"):
        for ruta in (Path(DATASET_DIR) / split).rglob("*"):
            if es_imagen(ruta):
                protegidos.add(md5(ruta))
    utiles, excluidas = [], 0
    for ruta, lab in muestras:
        if md5(ruta) in protegidos:
            excluidas += 1
        else:
            utiles.append((ruta, lab))
    return utiles, excluidas


def construir_modelo(device):
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 128), nn.ReLU(),
                             nn.Dropout(0.3), nn.Linear(128, len(CLASES)))
    return model.to(device)


def evaluar(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            y_pred.extend(model(imgs.to(device)).argmax(1).cpu().tolist())
            y_true.extend(labels.tolist())
    return np.array(y_true), np.array(y_pred)


def metricas(y_true, y_pred):
    etiquetas = list(range(len(CLASES)))
    return {
        "exactitud": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=etiquetas, average="macro", zero_division=0)),
        "recall": recall_score(y_true, y_pred, labels=etiquetas, average=None, zero_division=0),
    }


def main():
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Usando dispositivo:", device)

    muestras, desconocidas = listar_nuevas()
    if desconocidas:
        print(f"[AVISO] Carpetas ignoradas (no son una clase valida): {desconocidas}")
    print(f"Imagenes nuevas encontradas: {len(muestras)}")
    if len(muestras) < MINIMO_IMAGENES_NUEVAS:
        print(f"Menos de {MINIMO_IMAGENES_NUEVAS} imagenes nuevas: no se justifica reentrenar todavia.")
        return

    print("Revisando copias exactas de validacion/test (puede tardar un par de minutos)...")
    muestras, excluidas = filtrar_duplicados(muestras)
    print(f"Imagenes nuevas utilizables: {len(muestras)} (excluidas por ser copias de val/test: {excluidas})")
    if len(muestras) < MINIMO_IMAGENES_NUEVAS:
        print("Tras el filtro quedan muy pocas imagenes. Saliendo.")
        return
    print("Imagenes nuevas por clase:", dict(Counter(CLASES[lab] for _, lab in muestras)))

    transform_train = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.1)),
    ])
    transform_eval = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])

    train_original = datasets.ImageFolder(f"{DATASET_DIR}/train", transform=transform_train)
    if train_original.classes != CLASES:
        raise SystemExit(f"ERROR: las clases del dataset {train_original.classes} no coinciden con {CLASES}")
    nuevos = ConjuntoCorregido(muestras, transform_train)
    combinado = ConcatDataset([train_original, nuevos])

    # muestreo balanceado por clase sobre train original + nuevas
    etiquetas = list(train_original.targets) + list(nuevos.targets)
    conteo = Counter(etiquetas)
    sampler = WeightedRandomSampler([1.0 / conteo[lab] for lab in etiquetas], num_samples=len(etiquetas),
                                    replacement=True, generator=torch.Generator().manual_seed(SEMILLA))
    train_loader = DataLoader(combinado, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4)

    val_loader = DataLoader(datasets.ImageFolder(f"{DATASET_DIR}/val", transform=transform_eval),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(datasets.ImageFolder(f"{DATASET_DIR}/test", transform=transform_eval),
                             batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    modelo = construir_modelo(device)
    modelo.load_state_dict(torch.load(MODELO_VIGENTE, map_location=device))

    # referencia ANTES de reentrenar
    val_antes = metricas(*evaluar(modelo, val_loader, device))
    test_antes = metricas(*evaluar(modelo, test_loader, device))
    print(f"Modelo vigente | validacion: exactitud {val_antes['exactitud']:.4f}, F1 macro {val_antes['f1_macro']:.4f}"
          f" | test: exactitud {test_antes['exactitud']:.4f}, F1 macro {test_antes['f1_macro']:.4f}")

    for p in modelo.parameters():
        p.requires_grad = False
    for p in modelo.layer4.parameters():
        p.requires_grad = True
    criterion = FocalLoss(gamma=GAMMA_FOCAL)
    optimizer = torch.optim.Adam([
        {"params": modelo.layer4.parameters(), "lr": 1e-5},
        {"params": modelo.fc.parameters(), "lr": 1e-4},
    ])

    for epoca in range(EPOCAS_REENTRENAMIENTO):
        modelo.train()
        suma, vistos = 0.0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(modelo(imgs), labels)
            loss.backward()
            optimizer.step()
            suma += loss.item() * imgs.size(0)
            vistos += imgs.size(0)
        print(f"Epoca {epoca + 1}/{EPOCAS_REENTRENAMIENTO} | perdida train {suma / vistos:.4f}")

    # decision con VALIDACION
    val_despues = metricas(*evaluar(modelo, val_loader, device))
    caida_max = float(np.max(val_antes["recall"] - val_despues["recall"]))
    clase_peor = CLASES[int(np.argmax(val_antes["recall"] - val_despues["recall"]))]
    acepta = (val_despues["f1_macro"] >= val_antes["f1_macro"]) and (caida_max <= TOLERANCIA_RECALL)
    print(f"\nValidacion tras reentrenar: exactitud {val_despues['exactitud']:.4f}, "
          f"F1 macro {val_despues['f1_macro']:.4f} (antes {val_antes['f1_macro']:.4f})")
    print(f"Mayor caida de recall en una clase: {caida_max:.3f} ({clase_peor}); tolerancia {TOLERANCIA_RECALL}")

    # el test se informa DESPUES de decidir y no influye en la decision
    test_despues = metricas(*evaluar(modelo, test_loader, device))
    print(f"Test (informativo): exactitud {test_despues['exactitud']:.4f}, F1 macro {test_despues['f1_macro']:.4f}"
          f" (antes {test_antes['exactitud']:.4f} / {test_antes['f1_macro']:.4f})")

    os.makedirs(CARPETA_VERSIONES, exist_ok=True)
    marca = datetime.now().strftime("%Y%m%d_%H%M%S")
    if acepta:
        shutil.copy(MODELO_VIGENTE, os.path.join(CARPETA_VERSIONES, f"modelo_{marca}_reemplazado.pt"))
        torch.save(modelo.state_dict(), MODELO_VIGENTE)
        decision = "reemplazado"
        print(f"\nSE REEMPLAZO '{MODELO_VIGENTE}' (sin regresion en validacion). La version anterior quedo respaldada.")
    else:
        torch.save(modelo.state_dict(), os.path.join(CARPETA_VERSIONES, f"modelo_{marca}_descartado.pt"))
        decision = "descartado"
        print(f"\nSE CONSERVO el modelo vigente: el candidato mostro regresion en validacion. "
              f"Candidato guardado solo como referencia en '{CARPETA_VERSIONES}'.")

    nuevo_log = not os.path.isfile(LOG_REENTRENAMIENTOS)
    with open(LOG_REENTRENAMIENTOS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo_log:
            w.writerow(["fecha_hora", "imagenes_nuevas_usadas", "excluidas_por_duplicado", "val_f1_antes",
                        "val_f1_despues", "caida_max_recall", "test_acc_antes", "test_acc_despues", "decision"])
        w.writerow([marca, len(muestras), excluidas, f"{val_antes['f1_macro']:.4f}",
                    f"{val_despues['f1_macro']:.4f}", f"{caida_max:.4f}", f"{test_antes['exactitud']:.4f}",
                    f"{test_despues['exactitud']:.4f}", decision])


if __name__ == "__main__":
    main()
