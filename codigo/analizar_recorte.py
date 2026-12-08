"""
analizar_recorte.py
Mide cuanto recorto realmente recortar_dataset.py (usa recorte_log.csv) y genera una imagen
de comparacion (comparacion_recorte.png) con pares original | recortada.

Uso:  py -3.12 analizar_recorte.py
"""

import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ORIGINAL = Path(r"C:\Users\USER\Descargas\dataset_final")
RECORTADO = Path(r"C:\Users\USER\Descargas\dataset_final_recortado")
SALIDA_PNG = Path.cwd() / "comparacion_recorte.png"
SEMILLA = 0


def origen_de(nombre: str) -> str:
    return "Kermany" if "-" in Path(nombre).stem else "OCTDL"


def percentil(valores, q):
    v = sorted(valores)
    return v[min(len(v) - 1, int(q * len(v)))]


filas = []
with open(RECORTADO / "recorte_log.csv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        if r["estado"] == "error_lectura":
            continue
        wa, ha, wr, hr = (int(r[k]) for k in ("ancho_orig", "alto_orig", "ancho_rec", "alto_rec"))
        r.update(frac=(wr * hr) / (wa * ha), frac_alto=hr / ha, frac_ancho=wr / wa,
                 sin_cambio=(wr == wa and hr == ha), origen=origen_de(r["archivo"]))
        filas.append(r)


def resumen(nombre, grupo):
    if not grupo:
        return
    fr = [g["frac"] for g in grupo]
    n = len(grupo)
    sin = sum(g["sin_cambio"] for g in grupo)
    menos90 = sum(1 for x in fr if x < 0.90)
    print(f"{nombre:<14} n={n:<6} sin cambio: {100 * sin / n:5.1f}% | recortada a <90% del area: "
          f"{100 * menos90 / n:5.1f}% | area conservada: mediana {100 * statistics.median(fr):5.1f}%  "
          f"p5 {100 * percentil(fr, 0.05):5.1f}%  p25 {100 * percentil(fr, 0.25):5.1f}%  "
          f"p75 {100 * percentil(fr, 0.75):5.1f}%")


print(f"Imagenes analizadas: {len(filas)}")
print("\n--- Global ---")
resumen("TODAS", filas)
print(f"Altura conservada (mediana): {100 * statistics.median(g['frac_alto'] for g in filas):.1f}% | "
      f"ancho conservado (mediana): {100 * statistics.median(g['frac_ancho'] for g in filas):.1f}%")

print("\n--- Por origen ---")
for o in ("Kermany", "OCTDL"):
    resumen(o, [g for g in filas if g["origen"] == o])

print("\n--- Por clase ---")
por_clase = defaultdict(list)
for g in filas:
    por_clase[g["clase"]].append(g)
for c in sorted(por_clase):
    resumen(c, por_clase[c])

print("\n--- Por split ---")
for s in ("train", "val", "test"):
    resumen(s, [g for g in filas if g["split"] == s])

# ---------- imagen de comparacion ----------
rng = random.Random(SEMILLA)
sin = [g for g in filas if g["sin_cambio"]]
con = [g for g in filas if g["frac"] < 0.95]
muestra = []
for pool in (sin, con):
    for o in ("Kermany", "OCTDL"):
        cand = [g for g in pool if g["origen"] == o]
        muestra += rng.sample(cand, min(3, len(cand)))

ALTO = 150
bloques = []
for g in muestra:
    orig = cv2.imread(str(ORIGINAL / g["split"] / g["clase"] / g["archivo"]), cv2.IMREAD_GRAYSCALE)
    rec = cv2.imread(str(RECORTADO / g["split"] / g["clase"] / g["archivo"]), cv2.IMREAD_GRAYSCALE)
    if orig is None or rec is None:
        continue

    def ajustar(im):
        return cv2.resize(im, (max(1, int(im.shape[1] * ALTO / im.shape[0])), ALTO))

    par = np.hstack([ajustar(orig), np.full((ALTO, 6), 255, np.uint8), ajustar(rec)])
    cabecera = np.zeros((18, par.shape[1]), np.uint8)
    texto = f"{g['origen']} {g['clase']} | area conservada {100 * g['frac']:.0f}%"
    cv2.putText(cabecera, texto, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1)
    bloques.append(np.vstack([cabecera, par]))

if bloques:
    ancho = max(b.shape[1] for b in bloques)
    bloques = [np.pad(b, ((0, 8), (0, ancho - b.shape[1])), constant_values=40) for b in bloques]
    cv2.imwrite(str(SALIDA_PNG), np.vstack(bloques))
    print(f"\nImagen de comparacion guardada en: {SALIDA_PNG}")
    print("Cada fila: original (izquierda) | recortada (derecha). Primero imagenes SIN cambio, luego recortadas.")
