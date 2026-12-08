"""
auditoria_duplicados.py
Lee dataset_final (y su manifiesto) y mide:
1) Copias exactas (mismo md5) dentro de un mismo split, por split / clase / origen.
2) Imagenes identicas con etiquetas DISTINTAS (contradiccion de clase).
3) Cuantas imagenes quedarian por clase y split si se limpiara:
   - se quitan TODAS las copias de una imagen con etiquetas contradictorias;
   - de las copias exactas dentro de un split se conserva una sola.
No modifica ningun archivo.

Uso:  py -3.12 auditoria_duplicados.py
"""

import collections
import csv
import hashlib
from pathlib import Path

SALIDA = Path(r"C:\Users\USER\Descargas\dataset_final")
SPLITS = ("train", "val", "test")


def md5(ruta: Path) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


with open(SALIDA / "manifiesto_dataset.csv", encoding="utf-8", newline="") as f:
    filas = list(csv.DictReader(f))

print(f"Calculando md5 de {len(filas)} imagenes (unos minutos)...")
por_hash = collections.defaultdict(list)
for i, r in enumerate(filas, 1):
    por_hash[md5(SALIDA / r["split"] / r["clase"] / r["archivo"])].append(r)
    if i % 20000 == 0:
        print(f"  {i} imagenes procesadas")

print(f"\nImagenes: {len(filas)} | contenidos distintos: {len(por_hash)}")

# ---------- 1) copias sobrantes dentro de un mismo split ----------
sobrantes = collections.Counter()   # (split, clase, origen) -> copias sobrantes
for grupo in por_hash.values():
    if len({r["clase"] for r in grupo}) > 1:   # las contradictorias se cuentan aparte (seccion 2)
        continue
    vistos = set()
    for r in grupo:
        clave = r["split"]
        if clave in vistos:
            sobrantes[(r["split"], r["clase"], r["origen"])] += 1
        vistos.add(clave)

print("\n--- 1) Copias exactas sobrantes dentro de un mismo split ---")
print(f"{'split':<7}{'clase':<9}{'origen':<9}{'copias sobrantes':>17}")
for (s, c, o), n in sorted(sobrantes.items()):
    print(f"{s:<7}{c:<9}{o:<9}{n:>17}")
print(f"TOTAL copias sobrantes: {sum(sobrantes.values())}")

# ---------- 2) etiquetas contradictorias ----------
conflictos = {h: g for h, g in por_hash.items() if len({r['clase'] for r in g}) > 1}
pares = collections.Counter()
archivos_conf = 0
splits_conf = collections.Counter()
for g in conflictos.values():
    pares[" vs ".join(sorted({r["clase"] for r in g}))] += 1
    archivos_conf += len(g)
    for r in g:
        splits_conf[r["split"]] += 1

print("\n--- 2) Imagenes identicas con etiquetas distintas ---")
print(f"Contenidos con etiquetas contradictorias: {len(conflictos)} ({archivos_conf} archivos)")
for par, n in pares.most_common():
    print(f"  {par}: {n}")
print("Archivos afectados por split: " + " | ".join(f"{s} {splits_conf[s]}" for s in SPLITS))
origenes = collections.Counter(r["origen"] for g in conflictos.values() for r in g)
print("Archivos afectados por origen: " + " | ".join(f"{o} {n}" for o, n in origenes.items()))

# ---------- 3) conteos si se limpiara ----------
actual = collections.Counter((r["split"], r["clase"]) for r in filas)
limpio = collections.Counter()
for h, g in por_hash.items():
    if h in conflictos:
        continue
    vistos = set()
    for r in g:
        if r["split"] not in vistos:
            limpio[(r["split"], r["clase"])] += 1
            vistos.add(r["split"])

clases = sorted({c for _, c in actual})
print("\n--- 3) Conteos actuales -> conteos tras limpiar (copias exactas + contradictorias) ---")
print(f"{'clase':<9}" + "".join(f"{s:>20}" for s in SPLITS))
for c in clases:
    print(f"{c:<9}" + "".join(f"{str(actual[(s, c)]) + ' -> ' + str(limpio[(s, c)]):>20}" for s in SPLITS))
print(f"{'TOTAL':<9}" + "".join(
    f"{str(sum(actual[(s, c)] for c in clases)) + ' -> ' + str(sum(limpio[(s, c)] for c in clases)):>20}"
    for s in SPLITS))
