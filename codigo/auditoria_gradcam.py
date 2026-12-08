"""
auditoria_gradcam.py  (version 2: modelo nuevo, sin recorte, imagenes de TEST)

Genera mapas Grad-CAM (Selvaraju et al., 2017) sobre imagenes de TEST de las clases a auditar
(por defecto ERM y RVO) para revisar si la atencion del modelo cae sobre la retina y no sobre bordes.

Para evitar elegir solo ejemplos favorables:
  - la seleccion de imagenes es aleatoria con semilla fija (SEMILLA);
  - se genera una HOJA DE CONTACTO con todas las imagenes de la clase (hasta MAX_HOJA);
  - cada panel indica la prediccion, la confianza y si fue correcta o un ERROR;
  - se calcula la fraccion de la atencion que cae en el borde de la imagen (comparable entre clases).

El mapa se calcula sobre la clase REAL de la imagen (layer4[-1]).

Uso:  py -3.12 auditoria_gradcam.py                (usa exp7_seed1)
      py -3.12 auditoria_gradcam.py exp7_seed2
Salida: resultados\\<corrida>\\gradcam\\
"""

import csv
import json
import random
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# ============ CONFIGURA ESTAS RUTAS ============
DATASET_DIR = r"C:\Users\USER\Descargas\dataset_final"          # SIN recorte
RESULTADOS = Path(r"C:\Users\USER\Descargas\resultados")
# ==============================================

CORRIDA = sys.argv[1] if len(sys.argv) > 1 else "exp7_seed1"
SPLIT = "test"
CLASES_A_AUDITAR = ["ERM", "RVO"]
FIGURAS_INDIVIDUALES = 4
MAX_HOJA = 24
COLUMNAS_HOJA = 4
SEMILLA = 42
IMG_SIZE = 224
MARGEN_BORDE = 0.10
EXT = {".jpg", ".jpeg", ".png"}

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

transform_eval = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


class GradCAM:
    """Grad-CAM sobre la ultima capa convolucional de ResNet50."""

    def __init__(self, model, capa_objetivo):
        self.model = model
        self.gradientes = None
        self.activaciones = None
        capa_objetivo.register_forward_hook(self._guardar_activacion)
        capa_objetivo.register_full_backward_hook(self._guardar_gradiente)

    def _guardar_activacion(self, module, entrada, salida):
        self.activaciones = salida.detach()

    def _guardar_gradiente(self, module, grad_entrada, grad_salida):
        self.gradientes = grad_salida[0].detach()

    def generar_mapa(self, input_tensor, clase_idx):
        self.model.zero_grad()
        salida = self.model(input_tensor)
        salida[0, clase_idx].backward()
        pesos = self.gradientes.mean(dim=(2, 3), keepdim=True)
        mapa = torch.relu((pesos * self.activaciones).sum(dim=1, keepdim=True))
        mapa = mapa.squeeze().cpu().numpy()
        mapa = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)
        return mapa, torch.softmax(salida, dim=1).detach().cpu().numpy()[0]


def superponer(img_pil, mapa):
    mapa_img = Image.fromarray(np.uint8(mapa * 255)).resize(img_pil.size, Image.BILINEAR)
    heatmap = plt.get_cmap("jet")(np.array(mapa_img) / 255.0)[:, :, :3]
    return np.clip(0.5 * np.array(img_pil) / 255.0 + 0.5 * heatmap, 0, 1)


def fraccion_borde(mapa, margen=MARGEN_BORDE):
    """Fraccion de la atencion total que cae en el marco exterior de la imagen (margen = 10% por lado)."""
    m = np.array(Image.fromarray(np.uint8(mapa * 255)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=float)
    total = m.sum()
    if total == 0:
        return float("nan")
    d = int(IMG_SIZE * margen)
    return float(1 - m[d:IMG_SIZE - d, d:IMG_SIZE - d].sum() / total)


def main():
    run = RESULTADOS / CORRIDA
    with open(run / "config.json", encoding="utf-8") as f:
        clases = json.load(f)["clases"]
    salida = run / "gradcam"
    salida.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 128), nn.ReLU(),
                             nn.Dropout(0.3), nn.Linear(128, len(clases)))
    model.load_state_dict(torch.load(run / "mejor_modelo.pt", map_location=device))
    model = model.to(device).eval()
    gradcam = GradCAM(model, model.layer4[-1])

    rng = random.Random(SEMILLA)
    filas_csv = []
    area_borde = 1 - (1 - 2 * MARGEN_BORDE) ** 2

    for clase in CLASES_A_AUDITAR:
        carpeta = Path(DATASET_DIR) / SPLIT / clase
        if not carpeta.is_dir():
            print(f"[AVISO] No existe {carpeta}; se omite.")
            continue
        archivos = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXT and not p.name.startswith("."))
        idx_real = clases.index(clase)

        resultados = []   # (ruta, img, mapa, pred, conf, correcta, frac_borde)
        for ruta in archivos:
            img = Image.open(ruta).convert("RGB")
            x = transform_eval(img).unsqueeze(0).to(device)
            mapa, probs = gradcam.generar_mapa(x, idx_real)
            pred = int(np.argmax(probs))
            resultados.append((ruta, img, mapa, clases[pred], float(probs[pred]), pred == idx_real,
                               fraccion_borde(mapa)))
            filas_csv.append([clase, ruta.name, clases[pred], f"{probs[pred]:.4f}", int(pred == idx_real),
                              f"{fraccion_borde(mapa):.4f}"])

        # figuras individuales (muestra aleatoria con semilla fija)
        for k, (ruta, img, mapa, pred, conf, ok, fb) in enumerate(
                rng.sample(resultados, min(FIGURAS_INDIVIDUALES, len(resultados))), 1):
            fig, ejes = plt.subplots(1, 2, figsize=(8, 4))
            ejes[0].imshow(img)
            ejes[0].set_title(f"{clase} - original")
            ejes[1].imshow(superponer(img, mapa))
            ejes[1].set_title(f"Grad-CAM | pred. {pred} ({conf:.0%}) {'correct' if ok else 'ERROR'}")
            for e in ejes:
                e.axis("off")
            plt.tight_layout()
            plt.savefig(salida / f"{clase}_{k}_{ruta.stem}.png", dpi=120)
            plt.close(fig)

        # hoja de contacto con (hasta MAX_HOJA) imagenes de la clase
        hoja = resultados if len(resultados) <= MAX_HOJA else rng.sample(resultados, MAX_HOJA)
        filas_h = int(np.ceil(len(hoja) / COLUMNAS_HOJA))
        fig, ejes = plt.subplots(filas_h, COLUMNAS_HOJA, figsize=(4 * COLUMNAS_HOJA, 2.6 * filas_h))
        ejes = np.atleast_1d(ejes).ravel()
        for e in ejes:
            e.axis("off")
        for e, (ruta, img, mapa, pred, conf, ok, fb) in zip(ejes, hoja):
            e.imshow(superponer(img, mapa))
            e.set_title(f"pred. {pred} {conf:.0%} ({'correct' if ok else 'ERROR'})", fontsize=8,
                        color="black" if ok else "red")
        plt.suptitle(f"Grad-CAM of {clase} ({SPLIT} subset, {len(hoja)} of {len(resultados)} images)", fontsize=11)
        plt.tight_layout()
        plt.savefig(salida / f"hoja_{clase}.png", dpi=200)
        plt.close(fig)

        aciertos = sum(r[5] for r in resultados)
        bordes = [r[6] for r in resultados if r[6] == r[6]]
        print(f"{clase}: {len(resultados)} imagenes de {SPLIT} | acertadas {aciertos} | "
              f"atencion en el borde: mediana {100 * statistics.median(bordes):.0f}% "
              f"(un mapa uniforme tendria {100 * area_borde:.0f}%)")

    with open(salida / "gradcam_resumen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clase_real", "archivo", "clase_predicha", "confianza", "correcta", "fraccion_borde"])
        w.writerows(filas_csv)
    print(f"\nListo. Figuras, hojas de contacto y resumen en: {salida}")
    print("Revisa las hojas de contacto COMPLETAS (incluidos los ERROR), no solo las figuras individuales.")


if __name__ == "__main__":
    main()
