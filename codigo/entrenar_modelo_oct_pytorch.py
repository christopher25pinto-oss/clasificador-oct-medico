"""
entrenar_modelo_oct_pytorch.py
Entrenamiento de un clasificador de OCT (7 clases) con transfer learning (ResNet50, PyTorch).

Presets de experimento (--exp):
  exp4: base congelada + CrossEntropy + sobremuestreo            (dataset_final)
  exp5: base congelada + Focal Loss + sobremuestreo              (dataset_final)
  exp6: + layer4 descongelada + scheduler                        (dataset_final)
  exp7: exp6 + RandomAffine/RandomErasing (regularizacion espacial)   (dataset_final)  <- modelo final
  exp7r: igual que exp7 pero sobre el dataset recortado          (dataset_final_recortado)
        (el recorte por recuadro modifico solo ~13% de las imagenes y 0% de AMD/ERM/RVO)

Cada corrida guarda TODO en  <resultados>\\<exp>_seed<semilla>\\ :
  config.json, log_epocas.csv, mejor_modelo.pt, resumen.json,
  reporte_por_clase.csv, matriz_confusion.csv, predicciones_test.csv, por_origen.csv

Ejemplos:
  py -3.12 entrenar_modelo_oct_pytorch.py --exp exp7 --seed 1 --prueba_rapida   (prueba de 1-2 minutos)
  py -3.12 entrenar_modelo_oct_pytorch.py --exp exp7 --seed 1
  py -3.12 entrenar_modelo_oct_pytorch.py --exp exp6 --seed 1
  py -3.12 entrenar_modelo_oct_pytorch.py --exp exp4 --seed 1
  py -3.12 entrenar_modelo_oct_pytorch.py --exp exp7r --seed 1   (opcional: dataset recortado)

Nota: los parametros del aumento "basico" (exp4-exp6) son aproximados (rotacion 5 grados,
brillo/contraste 0.1); ajustalos en construir_transforms() si tu version original usaba otros.
"""

import argparse
import csv
import json
import math
import platform
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

# ============ CONFIGURA ESTAS RUTAS ============
DIR_ORIGINAL = r"C:\Users\USER\Descargas\dataset_final"
DIR_RECORTADO = r"C:\Users\USER\Descargas\dataset_final_recortado"
DIR_RESULTADOS = r"C:\Users\USER\Descargas\resultados"
# ==============================================

IMG_SIZE = 224
GAMMA_FOCAL = 2.0  # valor estandar de Lin et al. (2017)
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

PRESETS = {
    "exp4": {"dataset": DIR_ORIGINAL, "aug": "basico", "perdida": "ce",
             "layer4": False, "scheduler": False, "paciencia": 4},
    "exp5": {"dataset": DIR_ORIGINAL, "aug": "basico", "perdida": "focal",
             "layer4": False, "scheduler": False, "paciencia": 4},
    "exp6": {"dataset": DIR_ORIGINAL, "aug": "basico", "perdida": "focal",
             "layer4": True, "scheduler": True, "paciencia": 6},
    "exp7": {"dataset": DIR_ORIGINAL, "aug": "completo", "perdida": "focal",
             "layer4": True, "scheduler": True, "paciencia": 6},
    "exp7r": {"dataset": DIR_RECORTADO, "aug": "completo", "perdida": "focal",
              "layer4": True, "scheduler": True, "paciencia": 6},
}


# ---------------------------------------------------------------- utilidades
def fijar_semillas(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init(worker_id: int):
    semilla = torch.initial_seed() % (2 ** 32)
    np.random.seed(semilla)
    random.seed(semilla)


def wilson(k: int, n: int, z: float = 1.96):
    """Intervalo de confianza de Wilson (95%) para una proporcion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    mitad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centro - mitad), min(1.0, centro + mitad)


def metricas_desde_matriz(cm, nombres):
    """Precision, recall (sensibilidad), especificidad y F1 por clase, mas exactitud y promedios macro."""
    cm = np.asarray(cm, dtype=np.int64)
    n = int(cm.sum())
    filas = []
    for i, nombre in enumerate(nombres):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum()) - tp
        fp = int(cm[:, i].sum()) - tp
        tn = n - tp - fn - fp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        especificidad = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        lo, hi = wilson(tp, tp + fn)
        filas.append({
            "clase": nombre, "soporte": tp + fn, "precision": precision, "recall": recall,
            "especificidad": especificidad, "f1": f1, "recall_ic_inf": lo, "recall_ic_sup": hi,
        })
    exactitud = int(np.trace(cm)) / n if n else 0.0
    macro = {k: float(np.mean([f[k] for f in filas])) for k in ("precision", "recall", "especificidad", "f1")}
    return filas, exactitud, macro


def origen_de(ruta) -> str:
    """Kermany: CLASE-ID-N (con guion). OCTDL: etiqueta_id_n (con guion bajo, sin guion)."""
    return "Kermany" if "-" in Path(ruta).stem else "OCTDL"


def tabla_por_origen(ys, ps, rutas, nombres):
    """Recall por clase y origen, y exactitud por origen."""
    origenes = np.array([origen_de(r) for r in rutas])
    filas = []
    for o in ("Kermany", "OCTDL"):
        m_o = origenes == o
        n_o = int(m_o.sum())
        if n_o:
            k_o = int(((ys == ps) & m_o).sum())
            lo, hi = wilson(k_o, n_o)
            filas.append({"origen": o, "clase": "TODAS (exactitud)", "n": n_o, "aciertos": k_o,
                          "recall": k_o / n_o, "ic_inf": lo, "ic_sup": hi})
        for c, nombre in enumerate(nombres):
            m = m_o & (ys == c)
            n = int(m.sum())
            if n == 0:
                continue
            k = int((m & (ps == c)).sum())
            lo, hi = wilson(k, n)
            filas.append({"origen": o, "clase": nombre, "n": n, "aciertos": k,
                          "recall": k / n, "ic_inf": lo, "ic_sup": hi})
    return filas


class FocalLoss(nn.Module):
    """Focal Loss (Lin et al., 2017): reduce el peso de los ejemplos ya bien clasificados."""

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()


def construir_transforms(aug: str):
    normalizar = transforms.Normalize(NORM_MEAN, NORM_STD)
    if aug == "completo":   # Exp. 7
        train = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            normalizar,
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.1)),
        ])
    else:                   # aumento moderado (Exp. 4-6)
        train = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            normalizar,
        ])
    evaluacion = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        normalizar,
    ])
    return train, evaluacion


def predecir(model, loader, device, criterion=None, max_batches=None):
    model.eval()
    ys, ps, confs = [], [], []
    perdida, vistos = 0.0, 0
    with torch.no_grad():
        for i, (imgs, labels) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            imgs = imgs.to(device, non_blocking=True)
            labels_d = labels.to(device, non_blocking=True)
            out = model(imgs)
            if criterion is not None:
                perdida += criterion(out, labels_d).item() * imgs.size(0)
            conf, pred = torch.softmax(out, dim=1).max(1)
            ys.extend(labels.tolist())
            ps.extend(pred.cpu().tolist())
            confs.extend(conf.cpu().tolist())
            vistos += imgs.size(0)
    return np.array(ys), np.array(ps), np.array(confs), (perdida / vistos if vistos else 0.0)


def escribir_csv(ruta, encabezado, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(encabezado)
        w.writerows(filas)


def parsear():
    ap = argparse.ArgumentParser(description="Entrenamiento OCT (ResNet50)")
    ap.add_argument("--exp", choices=list(PRESETS), default="exp7")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset", default=None, help="sobrescribe la carpeta del dataset del preset")
    ap.add_argument("--resultados", default=DIR_RESULTADOS)
    ap.add_argument("--epocas", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prueba_rapida", action="store_true",
                    help="2 epocas de 15 lotes: solo para verificar que todo funciona")
    return ap.parse_args()


# ---------------------------------------------------------------- principal
def main():
    args = parsear()
    cfg = dict(PRESETS[args.exp])
    if args.dataset:
        cfg["dataset"] = args.dataset
    epocas = 2 if args.prueba_rapida else args.epocas
    max_batches = 15 if args.prueba_rapida else None

    nombre_corrida = f"{args.exp}_seed{args.seed}" + ("_prueba" if args.prueba_rapida else "")
    run_dir = Path(args.resultados) / nombre_corrida
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"ERROR: {run_dir} ya existe y no esta vacia. Usa otra semilla o borrala.")
    run_dir.mkdir(parents=True, exist_ok=True)

    fijar_semillas(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Experimento: {args.exp} | semilla: {args.seed} | dispositivo: {device}")
    print(f"Dataset: {cfg['dataset']}")
    print(f"Resultados en: {run_dir}")

    # ---------- datos ----------
    transform_train, transform_eval = construir_transforms(cfg["aug"])
    train_ds = datasets.ImageFolder(f"{cfg['dataset']}/train", transform=transform_train)
    val_ds = datasets.ImageFolder(f"{cfg['dataset']}/val", transform=transform_eval)
    test_ds = datasets.ImageFolder(f"{cfg['dataset']}/test", transform=transform_eval)
    if not (train_ds.classes == val_ds.classes == test_ds.classes):
        raise SystemExit("ERROR: train, val y test no tienen las mismas clases.")
    nombres = train_ds.classes
    k = len(nombres)
    print("Clases:", nombres)
    print(f"Imagenes: train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)}")

    train_labels = [lab for _, lab in train_ds.samples]
    conteo = Counter(train_labels)
    print("Imagenes por clase (train):", {nombres[i]: conteo[i] for i in range(k)})

    g_sampler = torch.Generator()
    g_sampler.manual_seed(args.seed)
    g_loader = torch.Generator()
    g_loader.manual_seed(args.seed + 1)
    sampler = WeightedRandomSampler(
        weights=[1.0 / conteo[lab] for lab in train_labels],
        num_samples=len(train_labels), replacement=True, generator=g_sampler,
    )
    nw = args.workers
    comunes = dict(batch_size=args.batch, num_workers=nw, pin_memory=(device.type == "cuda"),
                   persistent_workers=(nw > 0), worker_init_fn=worker_init)
    train_loader = DataLoader(train_ds, sampler=sampler, generator=g_loader, **comunes)
    val_loader = DataLoader(val_ds, shuffle=False, **comunes)
    test_loader = DataLoader(test_ds, shuffle=False, **comunes)

    # ---------- modelo ----------
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    for p in model.parameters():
        p.requires_grad = False
    if cfg["layer4"]:
        for p in model.layer4.parameters():
            p.requires_grad = True
    model.fc = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(model.fc.in_features, 128), nn.ReLU(),
        nn.Dropout(0.3), nn.Linear(128, k),
    )
    model = model.to(device)

    criterion = FocalLoss(gamma=GAMMA_FOCAL) if cfg["perdida"] == "focal" else nn.CrossEntropyLoss()
    if cfg["layer4"]:
        optimizer = torch.optim.Adam([
            {"params": model.layer4.parameters(), "lr": 1e-5},
            {"params": model.fc.parameters(), "lr": 1e-4},
        ])
    else:
        optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-4)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
                 if cfg["scheduler"] else None)

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({
            "experimento": args.exp, "semilla": args.seed, "preset": cfg, "epocas_max": epocas,
            "batch": args.batch, "workers": nw, "prueba_rapida": args.prueba_rapida,
            "clases": nombres,
            "imagenes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
            "train_por_clase": {nombres[i]: conteo[i] for i in range(k)},
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "fecha": datetime.now().isoformat(timespec="seconds"),
        }, f, indent=2, ensure_ascii=False)

    # ---------- entrenamiento (early stopping por perdida de validacion) ----------
    ruta_modelo = run_dir / "mejor_modelo.pt"
    ruta_log = run_dir / "log_epocas.csv"
    escribir_csv(ruta_log, ["epoca", "perdida_train", "perdida_val", "exactitud_val",
                            "f1_macro_val", "lr_layer4_o_cabeza", "segundos"], [])
    mejor_val_loss, sin_mejora = float("inf"), 0
    mejor_epoca, val_f1_mejor, val_acc_mejor = 0, 0.0, 0.0
    tiempos, epocas_corridas = [], 0

    for epoca in range(1, epocas + 1):
        t0 = time.time()
        model.train()
        suma, vistos = 0.0, 0
        for i, (imgs, labels) in enumerate(train_loader):
            if max_batches and i >= max_batches:
                break
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            suma += loss.item() * imgs.size(0)
            vistos += imgs.size(0)
        train_loss = suma / vistos

        yv, pv, _, val_loss = predecir(model, val_loader, device, criterion, max_batches)
        val_acc = float((yv == pv).mean())
        _, _, macro_v = metricas_desde_matriz(confusion_matrix(yv, pv, labels=list(range(k))), nombres)
        if scheduler is not None:
            scheduler.step(val_loss)
        lr_actual = optimizer.param_groups[0]["lr"]
        seg = time.time() - t0
        tiempos.append(seg)
        epocas_corridas = epoca

        print(f"Epoca {epoca}/{epocas} | perdida train {train_loss:.4f} | perdida val {val_loss:.4f} | "
              f"exactitud val {val_acc:.4f} | F1 macro val {macro_v['f1']:.4f} | lr {lr_actual:.2e} | {seg:.0f} s")
        with open(ruta_log, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoca, f"{train_loss:.5f}", f"{val_loss:.5f}", f"{val_acc:.5f}",
                                    f"{macro_v['f1']:.5f}", f"{lr_actual:.3e}", f"{seg:.1f}"])

        if val_loss < mejor_val_loss:
            mejor_val_loss, sin_mejora = val_loss, 0
            mejor_epoca, val_f1_mejor, val_acc_mejor = epoca, macro_v["f1"], val_acc
            torch.save(model.state_dict(), ruta_modelo)
        else:
            sin_mejora += 1
            if sin_mejora >= cfg["paciencia"]:
                print("Sin mejora en varias epocas: early stopping.")
                break

    # ---------- evaluacion en test con el mejor checkpoint ----------
    model.load_state_dict(torch.load(ruta_modelo, map_location=device))
    yt, pt, conf, _ = predecir(model, test_loader, device, None, max_batches)
    rutas = [s[0] for s in test_ds.samples][:len(yt)]

    cm = confusion_matrix(yt, pt, labels=list(range(k)))
    filas, exactitud, macro = metricas_desde_matriz(cm, nombres)
    n_test = int(cm.sum())
    ic_acc = wilson(int(np.trace(cm)), n_test)

    print(f"\n--- TEST ({n_test} imagenes) ---")
    print(f"{'clase':<9}{'n':>6}{'prec':>7}{'recall':>8}{'espec':>7}{'F1':>6}   recall IC95%")
    for f_ in filas:
        print(f"{f_['clase']:<9}{f_['soporte']:>6}{f_['precision']:>7.2f}{f_['recall']:>8.2f}"
              f"{f_['especificidad']:>7.3f}{f_['f1']:>6.2f}   [{f_['recall_ic_inf']:.2f}-{f_['recall_ic_sup']:.2f}]")
    print(f"{'MACRO':<9}{n_test:>6}{macro['precision']:>7.2f}{macro['recall']:>8.2f}"
          f"{macro['especificidad']:>7.3f}{macro['f1']:>6.2f}")
    print(f"Exactitud: {exactitud:.4f}  (IC95% {ic_acc[0]:.4f}-{ic_acc[1]:.4f})")
    print("\nMatriz de confusion (filas = real, columnas = predicho):")
    print(cm)

    filas_o = tabla_por_origen(yt, pt, rutas, nombres)
    print("\n--- Recall por origen (Kermany vs OCTDL) ---")
    for r in filas_o:
        print(f"{r['origen']:<8}{r['clase']:<20}{r['aciertos']:>5}/{r['n']:<5} recall {r['recall']:.3f} "
              f"[{r['ic_inf']:.2f}-{r['ic_sup']:.2f}]")

    # ---------- guardar resultados ----------
    escribir_csv(run_dir / "reporte_por_clase.csv",
                 ["clase", "soporte", "precision", "recall", "especificidad", "f1",
                  "recall_ic_inf", "recall_ic_sup"],
                 [[f_["clase"], f_["soporte"], f"{f_['precision']:.4f}", f"{f_['recall']:.4f}",
                   f"{f_['especificidad']:.4f}", f"{f_['f1']:.4f}", f"{f_['recall_ic_inf']:.4f}",
                   f"{f_['recall_ic_sup']:.4f}"] for f_ in filas])
    escribir_csv(run_dir / "matriz_confusion.csv", ["real\\predicho"] + nombres,
                 [[nombres[i]] + [int(v) for v in cm[i]] for i in range(k)])
    escribir_csv(run_dir / "predicciones_test.csv", ["ruta", "origen", "clase_real", "clase_predicha", "confianza"],
                 [[rutas[i], origen_de(rutas[i]), nombres[yt[i]], nombres[pt[i]], f"{conf[i]:.4f}"]
                  for i in range(len(yt))])
    escribir_csv(run_dir / "por_origen.csv", ["origen", "clase", "n", "aciertos", "recall", "ic_inf", "ic_sup"],
                 [[r["origen"], r["clase"], r["n"], r["aciertos"], f"{r['recall']:.4f}",
                   f"{r['ic_inf']:.4f}", f"{r['ic_sup']:.4f}"] for r in filas_o])

    resumen = {
        "experimento": args.exp, "semilla": args.seed, "prueba_rapida": args.prueba_rapida,
        "epocas_corridas": epocas_corridas, "mejor_epoca": mejor_epoca,
        "mejor_perdida_val": mejor_val_loss, "exactitud_val_mejor_epoca": val_acc_mejor,
        "f1_macro_val_mejor_epoca": val_f1_mejor,
        "segundos_totales": float(sum(tiempos)), "segundos_por_epoca_media": float(np.mean(tiempos)),
        "test": {
            "n": n_test, "exactitud": exactitud, "exactitud_ic95": list(ic_acc),
            "macro_precision": macro["precision"], "macro_recall": macro["recall"],
            "macro_especificidad": macro["especificidad"], "macro_f1": macro["f1"],
            "por_clase": filas,
        },
    }
    with open(run_dir / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print(f"\nTiempo total de entrenamiento: {sum(tiempos) / 60:.1f} min "
          f"({np.mean(tiempos):.0f} s por epoca) | mejor epoca: {mejor_epoca}")
    print(f"Resultados guardados en: {run_dir}")


if __name__ == "__main__":
    main()
