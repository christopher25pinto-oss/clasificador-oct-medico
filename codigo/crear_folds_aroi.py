"""
crear_folds_aroi.py
Divide los pacientes de AROI (train + val + test oficiales) en K grupos (folds)
para validacion cruzada POR PACIENTE. No entrena nada.

Uso (cmd, Windows):
  cd C:\\Users\\USER\\Descargas
  py -3.12 crear_folds_aroi.py --listar
  py -3.12 crear_folds_aroi.py --regex "TU_REGEX" --k 5 --semilla 1

Salida en datasets_raw\\aroi_cv\\ :
  cortes.csv        un renglon por corte (ruta bscan, ruta mascara, paciente, fold, split original, lesion si/no)
  folds.csv         un renglon por paciente (fold, numero de cortes, cortes con lesion)
  val_por_fold.csv  2 pacientes de entrenamiento por fold, para parar el entrenamiento (val de la etapa 1)
"""
import argparse
import csv
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
LESION_IDX = {5, 6, 7}  # quiste, PED, SRF


def listar_archivos(carpeta):
    return sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXT)


def fraccion_lesion(ruta_mascara):
    arr = np.array(Image.open(ruta_mascara))
    if arr.ndim == 3:
        arr = arr[..., 0]
    idx = np.rint(arr / 23.0) if arr.max() > 7 else arr
    return float(np.isin(idx, list(LESION_IDX)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default=r"datasets_raw\aroi\AROI")
    ap.add_argument("--salida", default=r"datasets_raw\aroi_cv")
    ap.add_argument("--regex", default=None,
                    help="expresion regular con UN grupo que captura el id del paciente en el nombre del archivo")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--umbral", type=float, default=0.002, help="fraccion minima de lesion para contar un corte (0.2 por ciento)")
    ap.add_argument("--n_val", type=int, default=2, help="pacientes de val por fold")
    ap.add_argument("--listar", action="store_true", help="solo muestra nombres de archivo de ejemplo y sale")
    a = ap.parse_args()

    raiz = Path(a.raiz)
    splits = ["train", "val", "test"]

    if a.listar:
        for s in splits:
            carpeta = raiz / s / "bscan"
            if not carpeta.exists():
                print(f"No existe {carpeta}")
                continue
            arch = listar_archivos(carpeta)
            print(f"\n{s}: {len(arch)} archivos en bscan. Primeros nombres:")
            for p in arch[:5]:
                print("  ", p.name)
        print("\nCopia estos nombres para ajustar --regex.")
        return

    if not a.regex:
        sys.exit("Falta --regex. Corre primero con --listar para ver los nombres.")
    rx = re.compile(a.regex)

    filas = []
    for s in splits:
        cb = raiz / s / "bscan"
        cm = raiz / s / "semseg"
        masc = {p.stem: p for p in listar_archivos(cm)} if cm.exists() else {}
        for p in listar_archivos(cb):
            m = rx.search(p.name)
            if not m:
                sys.exit(f"La regex no encontro paciente en: {p.name}")
            if p.stem not in masc:
                sys.exit(f"No hay mascara con el mismo nombre para: {p.name}")
            fr = fraccion_lesion(masc[p.stem])
            filas.append({
                "bscan": str(p), "mascara": str(masc[p.stem]), "paciente": m.group(1),
                "split_original": s, "frac_lesion": round(fr, 6), "con_lesion": int(fr >= a.umbral),
            })

    # --- comprobaciones contra el documento de traspaso
    pac = defaultdict(list)
    for f in filas:
        pac[f["paciente"]].append(f)
    por_split = defaultdict(set)
    for f in filas:
        por_split[f["split_original"]].add(f["paciente"])
    print(f"Cortes totales: {len(filas)} (esperado 1105)")
    print(f"Pacientes totales: {len(pac)} (esperado 23)")
    print("Pacientes por split original:", {s: len(v) for s, v in por_split.items()}, "(esperado train 14, val 2, test 7)")
    cruzados = [p for p, fs in pac.items() if len({x['split_original'] for x in fs}) > 1]
    if cruzados:
        sys.exit(f"Pacientes en mas de un split (la regex esta mal): {cruzados}")
    if len(pac) < a.k:
        sys.exit("Hay menos pacientes que folds.")

    # --- asignar folds por paciente, balanceando cortes con lesion
    rnd = random.Random(a.semilla)
    ids = list(pac.keys())
    rnd.shuffle(ids)
    ids.sort(key=lambda p: -sum(x["con_lesion"] for x in pac[p]))
    carga = [0] * a.k
    npac = [0] * a.k
    fold_de = {}
    for p in ids:
        k = min(range(a.k), key=lambda i: (carga[i], npac[i]))
        fold_de[p] = k
        carga[k] += sum(x["con_lesion"] for x in pac[p])
        npac[k] += 1

    for f in filas:
        f["fold"] = fold_de[f["paciente"]]

    # --- 2 pacientes de val por fold (de los que NO estan en ese fold)
    val_filas = []
    for k in range(a.k):
        candidatos = [p for p in pac if fold_de[p] != k]
        rv = random.Random(a.semilla * 1000 + k)
        elegidos = rv.sample(candidatos, a.n_val)
        for p in elegidos:
            val_filas.append({"fold": k, "paciente_val": p})

    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "cortes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    with open(out / "folds.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["paciente", "fold", "n_cortes", "n_cortes_lesion", "split_original"])
        for p in sorted(pac, key=lambda x: (fold_de[x], x)):
            fs = pac[p]
            w.writerow([p, fold_de[p], len(fs), sum(x["con_lesion"] for x in fs), fs[0]["split_original"]])
    with open(out / "val_por_fold.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["fold", "paciente_val"])
        w.writeheader()
        w.writerows(val_filas)

    print("\nResumen por fold:")
    print("fold  pacientes  cortes  cortes_con_lesion")
    for k in range(a.k):
        ps = [p for p in pac if fold_de[p] == k]
        nc = sum(len(pac[p]) for p in ps)
        nl = sum(x["con_lesion"] for p in ps for x in pac[p])
        print(f"{k:>4}  {len(ps):>9}  {nc:>6}  {nl:>17}")
    print(f"\nEscrito en {out}. Revisa que los numeros coincidan con el documento antes de seguir.")


if __name__ == "__main__":
    main()
