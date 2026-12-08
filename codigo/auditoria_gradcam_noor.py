"""
auditoria_gradcam_noor.py
Grad-CAM sobre imagenes de Noor de los pacientes RESERVADOS (los mismos que usa
entrenar_multifuente.py con --noor mixto), para clases DRUSEN y CNV.

Guardalo en la misma carpeta que entrenar_multifuente.py (Descargas).

PROTOCOLO (fijado antes de mirar resultados)
  - Muestra aleatoria con semilla fija (SEMILLA) de N_MUESTRA imagenes por clase. Como la semilla y
    la division de pacientes son fijas, dos modelos distintos se auditan con LAS MISMAS imagenes.
  - Mapa sobre la clase REAL de cada imagen (layer4[-1]).
  - Metricas cuantitativas por imagen:
      * fraccion_borde: parte de la atencion que cae en el marco exterior (10% por lado).
      * enriquecimiento_tejido: atencion dentro del tejido retiniano (mascara aproximada por brillo)
        dividida por el area que ocupa el tejido. 1.0 = atencion repartida igual que el area;
        mayor que 1 = se concentra en el tejido. (No mide si cae sobre la LESION: eso lo debe
        valorar un especialista con las hojas ciegas.)
  - Hojas de contacto: una CIEGA (solo numero de imagen) para el especialista, una con la
    prediccion, y una solo con ERRORES.
  - revision_especialista.csv: plantilla para que un oftalmologo marque si la atencion cae
    sobre la lesion (si / parcial / no / no valorable).

Uso:
  py -3.12 auditoria_gradcam_noor.py multi_mixto_sin_fda_seed1
  py -3.12 auditoria_gradcam_noor.py exp7_seed2            (modelo anterior, mismas imagenes)
Salida: resultados\\<corrida>\\gradcam_noor\\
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
from PIL import Image, ImageFilter
from torchvision import models, transforms

import entrenar_multifuente as mf

# ============ CONFIGURA ============
RESULTADOS = Path(r"C:\Users\USER\Descargas\resultados")
CLASES_A_AUDITAR = ["DRUSEN", "CNV"]
N_MUESTRA = 150
HOJA_N = 24
COLUMNAS_HOJA = 4
N_ERRORES = 12
FIGURAS_INDIVIDUALES = 4
SEMILLA = 42
# ===================================

CORRIDA = sys.argv[1] if len(sys.argv) > 1 else "multi_mixto_sin_fda_seed1"
IMG_SIZE = 224
MARGEN_BORDE = 0.10
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
transform_eval = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
                                     transforms.Normalize(NORM_MEAN, NORM_STD)])


class GradCAM:
    def __init__(self, model, capa):
        self.model, self.grad, self.act = model, None, None
        capa.register_forward_hook(lambda m, i, o: setattr(self, "act", o.detach()))
        capa.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0].detach()))

    def generar(self, x, clase_idx):
        self.model.zero_grad()
        salida = self.model(x)
        salida[0, clase_idx].backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        mapa = torch.relu((w * self.act).sum(dim=1, keepdim=True)).squeeze().cpu().numpy()
        mapa = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)
        return mapa, torch.softmax(salida, dim=1).detach().cpu().numpy()[0]


def mapa_224(mapa):
    return np.array(Image.fromarray(np.uint8(mapa * 255)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
                    dtype=float)


def fraccion_borde(mapa, margen=MARGEN_BORDE):
    m = mapa_224(mapa)
    total = m.sum()
    if total == 0:
        return float("nan")
    d = int(IMG_SIZE * margen)
    return float(1 - m[d:IMG_SIZE - d, d:IMG_SIZE - d].sum() / total)


def otsu(a):
    p = np.bincount(a.ravel(), minlength=256).astype(float)
    p /= p.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    sigma = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega) + 1e-12)
    return int(np.argmax(sigma))


def mascara_tejido(gris):
    """Mascara aproximada del tejido retiniano (brillo + Otsu + cierre morfologico)."""
    g = np.array(Image.fromarray(gris.astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)))
    m = Image.fromarray(((g > otsu(g)) * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(9))
    return np.array(m) > 127


def enriquecimiento_tejido(mapa, img_pil):
    gris = np.array(img_pil.convert("L").resize((IMG_SIZE, IMG_SIZE)))
    mask = mascara_tejido(gris)
    area = mask.mean()
    m = mapa_224(mapa)
    if area < 0.02 or m.sum() == 0:
        return float("nan")
    return float((m[mask].sum() / m.sum()) / area)


def superponer(img_pil, mapa):
    mi = Image.fromarray(np.uint8(mapa * 255)).resize(img_pil.size, Image.BILINEAR)
    heat = plt.get_cmap("jet")(np.array(mi) / 255.0)[:, :, :3]
    return np.clip(0.5 * np.array(img_pil) / 255.0 + 0.5 * heat, 0, 1)


def hoja(lista, ruta_png, titulo_fn, titulo_general):
    if not lista:
        return
    filas = int(np.ceil(len(lista) / COLUMNAS_HOJA))
    fig, ejes = plt.subplots(filas, COLUMNAS_HOJA, figsize=(4 * COLUMNAS_HOJA, 2.7 * filas))
    ejes = np.atleast_1d(ejes).ravel()
    for e in ejes:
        e.axis("off")
    for e, r in zip(ejes, lista):
        e.imshow(superponer(r["img"], r["mapa"]))
        txt, color = titulo_fn(r)
        e.set_title(txt, fontsize=8, color=color)
    plt.suptitle(titulo_general, fontsize=11)
    plt.tight_layout()
    plt.savefig(ruta_png, dpi=170)
    plt.close(fig)


def mediana(v):
    v = [x for x in v if x == x]
    return statistics.median(v) if v else float("nan")


def main():
    run = RESULTADOS / CORRIDA
    clases = json.load(open(run / "config.json", encoding="utf-8"))["clases"]
    idx = {n: i for i, n in enumerate(clases)}
    salida = run / "gradcam_noor"
    salida.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 128), nn.ReLU(),
                             nn.Dropout(0.3), nn.Linear(128, len(clases)))
    model.load_state_dict(torch.load(run / "mejor_modelo.pt", map_location=device))
    model = model.to(device).eval()
    cam = GradCAM(model, model.layer4[-1])

    items, pac, car = mf.items_noor(idx)
    reservados = mf.dividir_noor(items, pac, car)["test"]
    print(f"Imagenes de Noor en pacientes reservados: {len(reservados)}")

    rng = random.Random(SEMILLA)
    area_borde = 1 - (1 - 2 * MARGEN_BORDE) ** 2
    filas_csv, plantilla = [], []

    for clase in CLASES_A_AUDITAR:
        y = idx[clase]
        pool = sorted(r for r, yy, _ in reservados if yy == y)
        muestra = rng.sample(pool, min(N_MUESTRA, len(pool)))
        res = []
        for ruta in muestra:
            img = mf.cargar(ruta)
            x = transform_eval(img).unsqueeze(0).to(device)
            mapa, probs = cam.generar(x, y)
            pred = int(np.argmax(probs))
            res.append({"ruta": Path(ruta), "img": img, "mapa": mapa, "pred": clases[pred],
                        "conf": float(probs[pred]), "ok": pred == y,
                        "borde": fraccion_borde(mapa), "tejido": enriquecimiento_tejido(mapa, img)})
        for k, r in enumerate(res, 1):
            r["id"] = f"{clase}_{k:03d}"
            filas_csv.append([r["id"], clase, r["ruta"].name, r["pred"], f"{r['conf']:.4f}", int(r["ok"]),
                              f"{r['borde']:.4f}", f"{r['tejido']:.4f}"])

        for r in res[:FIGURAS_INDIVIDUALES]:
            fig, ejes = plt.subplots(1, 2, figsize=(8, 4))
            ejes[0].imshow(r["img"]); ejes[0].set_title(f"{r['id']} - original")
            ejes[1].imshow(superponer(r["img"], r["mapa"]))
            ejes[1].set_title(f"Grad-CAM | pred. {r['pred']} ({r['conf']:.0%}) "
                              f"{'correct' if r['ok'] else 'ERROR'}")
            for e in ejes:
                e.axis("off")
            plt.tight_layout(); plt.savefig(salida / f"{r['id']}.png", dpi=120); plt.close(fig)

        primeras = res[:HOJA_N]
        errores = [r for r in res if not r["ok"]][:N_ERRORES]
        hoja(primeras, salida / f"hoja_CIEGA_{clase}.png", lambda r: (r["id"], "black"),
             f"{clase}: hoja ciega ({len(primeras)} imagenes)")
        hoja(primeras, salida / f"hoja_{clase}.png",
             lambda r: (f"{r['id']} pred. {r['pred']} {r['conf']:.0%}", "black" if r["ok"] else "red"),
             f"{clase}: Grad-CAM ({len(primeras)} de {len(res)} imagenes)")
        hoja(errores, salida / f"hoja_ERRORES_{clase}.png",
             lambda r: (f"{r['id']} pred. {r['pred']} {r['conf']:.0%}", "red"),
             f"{clase}: errores ({len(errores)} de {sum(not r['ok'] for r in res)})")
        for r in primeras + [e for e in errores if e not in primeras]:
            plantilla.append([r["id"], clase, r["ruta"].name, "", ""])

        ok = [r for r in res if r["ok"]]
        mal = [r for r in res if not r["ok"]]
        print(f"\n{clase}: {len(res)} imagenes | acertadas {len(ok)} ({len(ok) / len(res):.0%})")
        print(f"  atencion en el borde: mediana {100 * mediana([r['borde'] for r in res]):.0f}% "
              f"(uniforme: {100 * area_borde:.0f}%)")
        print(f"  enriquecimiento en tejido: mediana {mediana([r['tejido'] for r in res]):.2f} "
              f"(aciertos {mediana([r['tejido'] for r in ok]):.2f} | errores {mediana([r['tejido'] for r in mal]):.2f})")

    with open(salida / "gradcam_noor_resumen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "clase_real", "archivo", "clase_predicha", "confianza", "correcta",
                    "fraccion_borde", "enriquecimiento_tejido"])
        w.writerows(filas_csv)
    with open(salida / "revision_especialista.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "clase_real", "archivo", "atencion_sobre_lesion (si/parcial/no/no valorable)",
                    "comentario"])
        w.writerows(plantilla)
    print(f"\nListo. Todo en: {salida}")
    print("Para el especialista: usa las hojas CIEGAS y llena revision_especialista.csv.")


if __name__ == "__main__":
    main()
