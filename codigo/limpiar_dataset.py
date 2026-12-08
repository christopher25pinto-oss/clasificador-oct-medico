"""
limpiar_dataset.py
Limpia dataset_final SIN BORRAR NADA: mueve a una carpeta aparte (dataset_final_excluidos)
 - todas las copias de una imagen que aparece con etiquetas contradictorias (motivo: etiqueta_contradictoria)
 - las copias exactas sobrantes dentro de un mismo split; se conserva una sola (motivo: copia_exacta)

Genera:
  dataset_final\\manifiesto_limpio.csv      (lo que queda)
  dataset_final_excluidos\\excluidos.csv    (lo que se saco y por que)

Uso:  py -3.12 limpiar_dataset.py
"""

import collections
import csv
import hashlib
import shutil
from pathlib import Path

SALIDA = Path(r"C:\Users\USER\Descargas\dataset_final")
EXCLUIDOS = Path(r"C:\Users\USER\Descargas\dataset_final_excluidos")
SPLITS = ("train", "val", "test")


def md5(ruta: Path) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


if (SALIDA / "manifiesto_limpio.csv").exists():
    raise SystemExit("ERROR: ya existe manifiesto_limpio.csv; el dataset ya fue limpiado.")
if EXCLUIDOS.exists() and any(EXCLUIDOS.iterdir()):
    raise SystemExit(f"ERROR: {EXCLUIDOS} ya existe y no esta vacia.")

with open(SALIDA / "manifiesto_dataset.csv", encoding="utf-8", newline="") as f:
    filas = list(csv.DictReader(f))

print(f"Calculando md5 de {len(filas)} imagenes (unos minutos)...")
por_hash = collections.defaultdict(list)
for i, r in enumerate(filas, 1):
    r["md5"] = md5(SALIDA / r["split"] / r["clase"] / r["archivo"])
    por_hash[r["md5"]].append(r)
    if i % 20000 == 0:
        print(f"  {i} imagenes procesadas")

excluir = {}   # (split, clase, archivo) -> motivo
for g in por_hash.values():
    if len({r["clase"] for r in g}) > 1:
        for r in g:
            excluir[(r["split"], r["clase"], r["archivo"])] = "etiqueta_contradictoria"
        continue
    por_split = collections.defaultdict(list)
    for r in g:
        por_split[r["split"]].append(r)
    for lista in por_split.values():
        for r in sorted(lista, key=lambda x: x["archivo"])[1:]:
            excluir[(r["split"], r["clase"], r["archivo"])] = "copia_exacta"

EXCLUIDOS.mkdir(parents=True, exist_ok=True)
quedan, salen = [], []
for r in filas:
    clave = (r["split"], r["clase"], r["archivo"])
    if clave in excluir:
        destino = EXCLUIDOS / r["split"] / r["clase"] / r["archivo"]
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(SALIDA / r["split"] / r["clase"] / r["archivo"]), str(destino))
        salen.append({**r, "motivo": excluir[clave]})
    else:
        quedan.append(r)

campos = ["split", "clase", "origen", "paciente", "archivo"]
with open(SALIDA / "manifiesto_limpio.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
    w.writeheader()
    w.writerows(quedan)
with open(EXCLUIDOS / "excluidos.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=campos + ["motivo", "md5"], extrasaction="ignore")
    w.writeheader()
    w.writerows(salen)

motivos = collections.Counter(r["motivo"] for r in salen)
print(f"\nExcluidas: {len(salen)} ({dict(motivos)}) | Quedan: {len(quedan)}")

cuenta = collections.Counter((r["split"], r["clase"]) for r in quedan)
clases = sorted({c for _, c in cuenta})
print("\n--- Dataset limpio (imagenes por split / clase) ---")
print(f"{'clase':<9}" + "".join(f"{s:>9}" for s in SPLITS) + f"{'total':>9}")
tot = {s: 0 for s in SPLITS}
for c in clases:
    fila = {s: cuenta[(s, c)] for s in SPLITS}
    for s in SPLITS:
        tot[s] += fila[s]
    print(f"{c:<9}" + "".join(f"{fila[s]:>9}" for s in SPLITS) + f"{sum(fila.values()):>9}")
print(f"{'TOTAL':<9}" + "".join(f"{tot[s]:>9}" for s in SPLITS) + f"{sum(tot.values()):>9}")

# comprobacion: no deben quedar copias exactas dentro de un split ni etiquetas contradictorias
vistos, problemas = collections.defaultdict(set), 0
claves_quedan = {(r["split"], r["clase"], r["archivo"]) for r in quedan}
for h, g in por_hash.items():
    k = [r for r in g if (r["split"], r["clase"], r["archivo"]) in claves_quedan]
    if len({r["clase"] for r in k}) > 1 or len(k) != len({r["split"] for r in k}):
        problemas += 1
print(f"\nComprobacion: contenidos que aun tienen problema = {problemas} (debe ser 0)")
print(f"Archivos excluidos guardados en: {EXCLUIDOS}")
