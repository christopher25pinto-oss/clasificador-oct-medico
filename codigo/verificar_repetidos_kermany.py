"""
verificar_repetidos_kermany.py
Revisa los splits ORIGINALES de Kermany (no dataset_final) y responde:
1) Cuantos nombres de archivo aparecen en mas de un split (train/val/test).
2) De esos, cuantos tienen contenido IDENTICO (mismo md5), es decir, son la misma imagen.

Uso:  py -3.12 verificar_repetidos_kermany.py
"""

import collections
import hashlib
from pathlib import Path

KERMANY = {
    "train": Path(r"C:\Users\USER\Descargas\oct2017\OCT2017_\train"),
    "val": Path(r"C:\Users\USER\Descargas\oct2017\OCT2017_\val"),
    "test": Path(r"C:\Users\USER\Descargas\oct2017\OCT2017_\test"),
}
CLASES = {"NORMAL", "DRUSEN", "DME", "CNV"}
EXT = {".jpg", ".jpeg", ".png"}


def md5(ruta: Path) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


# (clase, nombre) -> lista de (split, ruta)
por_nombre = collections.defaultdict(list)
for split, carpeta in KERMANY.items():
    if not carpeta.exists():
        print(f"AVISO: no existe {carpeta}")
        continue
    for carpeta_clase in sorted(carpeta.iterdir()):
        if not carpeta_clase.is_dir() or carpeta_clase.name.upper() not in CLASES:
            continue
        for img in carpeta_clase.iterdir():
            if img.is_file() and img.suffix.lower() in EXT and not img.name.startswith("."):
                por_nombre[(carpeta_clase.name.upper(), img.name)].append((split, img))

repetidos = {k: v for k, v in por_nombre.items() if len({s for s, _ in v}) > 1}
print(f"Nombres de archivo distintos: {len(por_nombre)}")
print(f"Nombres presentes en mas de un split: {len(repetidos)}")

pares = collections.Counter()
por_clase = collections.Counter()
for (clase, _), v in repetidos.items():
    pares[" + ".join(sorted({s for s, _ in v}))] += 1
    por_clase[clase] += 1

print("\n--- Por combinacion de splits ---")
for k, n in sorted(pares.items()):
    print(f"{k}: {n}")
print("\n--- Por clase ---")
for k, n in sorted(por_clase.items()):
    print(f"{k}: {n}")

print("\nCalculando md5 de los archivos repetidos (puede tardar un momento)...")
identicos, distintos = 0, 0
ejemplos = []
for (clase, nombre), v in repetidos.items():
    hashes = {md5(ruta) for _, ruta in v}
    if len(hashes) == 1:
        identicos += 1
    else:
        distintos += 1
        if len(ejemplos) < 5:
            ejemplos.append((clase, nombre, [s for s, _ in v]))

print("\n--- Resultado ---")
print(f"Mismo nombre y MISMO contenido (imagen duplicada): {identicos}")
print(f"Mismo nombre pero contenido DISTINTO (imagenes diferentes): {distintos}")
for e in ejemplos:
    print(f"  ejemplo con contenido distinto: {e}")
