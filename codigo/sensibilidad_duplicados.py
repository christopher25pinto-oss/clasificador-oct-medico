"""
sensibilidad_duplicados.py
Analisis de SENSIBILIDAD (no entrena nada): recalcula el recall balanceado de la curva de adaptacion
quitando las imagenes de prueba de Noor que tienen un casi-duplicado en el entrenamiento de ESA corrida.

Una imagen de prueba esta "expuesta" en la corrida (k, subconjunto) solo si su casi-duplicado pertenece a uno de
los k pacientes de Noor que entraron a entrenar en esa corrida. Para k = 0 nunca hay exposicion.

Uso (cmd, carpeta Descargas, con curva_sitio.py y auditoria_casi_duplicados.csv):
  py -3.12 sensibilidad_duplicados.py --ks 0 5 10 20 40 80 --subs 1 2 3 --seed 1 --referencia v2_todo_seed1
La referencia (v2_todo_seed1, con los 264 pacientes de train de Noor) se trata como expuesta a todos los casi-duplicados.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path("resultados")
INFO = Path("curva_sitio")
CLASES3 = ("CNV", "DRUSEN", "NORMAL")


def leer_marcadas(ruta_csv, particion="test"):
    marc = defaultdict(set)                      # ruta de Noor (prueba o validacion) -> pacientes de entrenamiento que la duplican
    with open(ruta_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["fuente_eval"] == "Noor" and r["particion_eval"] == particion and r["fuente_train"] == "Noor":
                marc[r["ruta_eval"]].add(r["paciente_train"])
    return marc


def recall(csv_pred, mapa, excluir):
    tabla = defaultdict(lambda: {c: [0, 0] for c in CLASES3})
    with open(csv_pred, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["real"] not in CLASES3 or r["ruta"] in excluir:
                continue
            p = mapa[r["ruta"]]
            tabla[p][r["real"]][1] += 1
            tabla[p][r["real"]][0] += int(r["predicha"] == r["real"])
    rs = []
    for c in CLASES3:
        a = sum(t[c][0] for t in tabla.values())
        n = sum(t[c][1] for t in tabla.values())
        if n:
            rs.append(a / n)
    return float(np.mean(rs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 5, 10, 20, 40, 80])
    ap.add_argument("--subs", type=int, nargs="+", default=[1])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--csv", default="auditoria_casi_duplicados.csv")
    ap.add_argument("--referencia", default=None)
    args = ap.parse_args()

    marc = leer_marcadas(args.csv)
    mapa = json.load(open(INFO / f"k0_s{args.subs[0]}.json", encoding="utf-8"))["test_paciente_de_ruta"]
    print(f"Imagenes de prueba de Noor con casi-duplicado en el entrenamiento de Noor: {len(marc)} de {len(mapa)}\n")
    print("   k sub | expuestas | recall con todas | recall sin expuestas | diferencia")
    difs = []
    for k in args.ks:
        for sub in args.subs:
            if k == 0 and sub != args.subs[0]:
                continue
            ruta_pred = RES / f"v2_curva_k{k}_s{sub}_seed{args.seed}" / "predicciones_noor.csv"
            ruta_json = INFO / f"k{k}_s{sub}.json"
            if not ruta_pred.exists() or not ruta_json.exists():
                continue
            entrenan = set(json.load(open(ruta_json, encoding="utf-8"))["pacientes_train"])
            expuestas = {r for r, socios in marc.items() if socios & entrenan}
            a, b = recall(ruta_pred, mapa, set()), recall(ruta_pred, mapa, expuestas)
            difs.append(b - a)
            print(f"{k:>4} {sub:>3} | {len(expuestas):>9} | {a:>15.1%} | {b:>19.1%} | {b - a:>+9.2%}")
    marc_val = leer_marcadas(args.csv, "val")
    print(f"\nValidacion de Noor (usada para fijar el umbral de abstencion): {len(marc_val)} imagenes con casi-duplicado en el entrenamiento de Noor.")
    print("Imagenes de validacion EXPUESTAS en cada corrida (su duplicado esta entre los pacientes que entrenaron):")
    for k in args.ks:
        for sub in args.subs:
            if k == 0 and sub != args.subs[0]:
                continue
            ruta_json = INFO / f"k{k}_s{sub}.json"
            if ruta_json.exists():
                entrenan = set(json.load(open(ruta_json, encoding="utf-8"))["pacientes_train"])
                n_exp = sum(1 for socios in marc_val.values() if socios & entrenan)
                print(f"   k={k:<3} sub={sub}: {n_exp}")
    if args.referencia:
        ruta_pred = RES / args.referencia / "predicciones_noor.csv"
        if ruta_pred.exists():
            a, b = recall(ruta_pred, mapa, set()), recall(ruta_pred, mapa, set(marc))
            print(f" ref {args.referencia} | {len(marc):>9} | {a:>15.1%} | {b:>19.1%} | {b - a:>+9.2%}")
    if difs:
        print(f"\nMayor cambio absoluto en la curva: {max(abs(d) for d in difs):.2%} puntos.")
    print("Lectura: si los cambios son de unas decimas de punto, los casi-duplicados no cambian las conclusiones.")
    print("Anota el resultado en la bitacora y en Limitaciones; se reporta tal como salga.")


if __name__ == "__main__":
    main()
