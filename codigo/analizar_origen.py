"""
analizar_origen.py
Con predicciones_test.csv de una corrida, muestra:
1) La matriz de confusion por separado para imagenes de Kermany y de OCTDL.
2) Para las clases que existen en AMBAS fuentes (NORMAL y DME): a que clases van a parar los
   errores segun el origen de la imagen. Si el modelo reconociera solo la lesion, los errores de
   una misma clase deberian repartirse parecido en ambas fuentes.

Clases solo de OCTDL: AMD, ERM, RVO | solo de Kermany: CNV, DRUSEN | en ambas: NORMAL, DME

Uso:  py -3.12 analizar_origen.py                 (usa exp7_seed1)
      py -3.12 analizar_origen.py exp7_seed2
"""

import csv
import sys
from collections import Counter
from pathlib import Path

RESULTADOS = Path(r"C:\Users\USER\Descargas\resultados")
corrida = sys.argv[1] if len(sys.argv) > 1 else "exp7_seed1"

SOLO_OCTDL = {"AMD", "ERM", "RVO"}
SOLO_KERMANY = {"CNV", "DRUSEN"}
COMPARTIDAS = {"NORMAL", "DME"}

with open(RESULTADOS / corrida / "predicciones_test.csv", encoding="utf-8", newline="") as f:
    filas = list(csv.DictReader(f))

clases = sorted({r["clase_real"] for r in filas} | {r["clase_predicha"] for r in filas})
print(f"Corrida: {corrida} | imagenes de test: {len(filas)}")

for origen in ("Kermany", "OCTDL"):
    sub = [r for r in filas if r["origen"] == origen]
    cuenta = Counter((r["clase_real"], r["clase_predicha"]) for r in sub)
    print(f"\n--- Matriz de confusion: imagenes de {origen} (n={len(sub)}) | filas = real, columnas = predicho ---")
    print(f"{'':<9}" + "".join(f"{c:>8}" for c in clases))
    for real in clases:
        if sum(cuenta[(real, p)] for p in clases) == 0:
            continue
        print(f"{real:<9}" + "".join(f"{cuenta[(real, p)]:>8}" for p in clases))

print("\n--- Errores en las clases compartidas (NORMAL y DME): ¿a donde van segun el origen? ---")
print(f"{'origen':<9}{'clase real':<12}{'imagenes':>9}{'errores':>9}"
      f"{'-> solo OCTDL':>15}{'-> solo Kermany':>17}{'-> compartida':>15}")
for origen in ("Kermany", "OCTDL"):
    for real in sorted(COMPARTIDAS):
        sub = [r for r in filas if r["origen"] == origen and r["clase_real"] == real]
        err = [r for r in sub if r["clase_predicha"] != real]
        a_oct = sum(r["clase_predicha"] in SOLO_OCTDL for r in err)
        a_ker = sum(r["clase_predicha"] in SOLO_KERMANY for r in err)
        a_com = sum(r["clase_predicha"] in COMPARTIDAS for r in err)
        print(f"{origen:<9}{real:<12}{len(sub):>9}{len(err):>9}{a_oct:>15}{a_ker:>17}{a_com:>15}")

tot = {}
for origen in ("Kermany", "OCTDL"):
    err = [r for r in filas if r["origen"] == origen and r["clase_real"] in COMPARTIDAS
           and r["clase_predicha"] != r["clase_real"]]
    tot[origen] = (len(err),
                   sum(r["clase_predicha"] in SOLO_OCTDL for r in err),
                   sum(r["clase_predicha"] in SOLO_KERMANY for r in err))
print("\nResumen (solo imagenes NORMAL/DME mal clasificadas):")
n, a_oct, a_ker = tot["Kermany"]
print(f"  Kermany: {n} errores | {a_oct} caen en clases exclusivas de OCTDL | {a_ker} en clases exclusivas de Kermany")
n, a_oct, a_ker = tot["OCTDL"]
print(f"  OCTDL:   {n} errores | {a_oct} caen en clases exclusivas de OCTDL | {a_ker} en clases exclusivas de Kermany")
