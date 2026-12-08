"""
Revisor de Noor, versión corregida.

El error de la versión 1: algunos pacientes tienen una subcarpeta por ojo (OD / OS),
y el script cortaba mal la ruta. Aquí la ruta se toma desde la carpeta de clase
(CNV, DRUSEN o NORMAL) en adelante, así que empareja con el csv aunque haya OD/OS.

Uso (cmd):
    cd C:\\Users\\USER\\Descargas
    py -3.12 revisar_noor_v2.py
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(r"C:\Users\USER\Descargas\datasets_raw\noor")
CLASES = {"CNV", "DRUSEN", "NORMAL"}
csv_path = next(RAIZ.rglob("data_information.csv"))


def clave_csv(texto):
    """'CNV/10/OD/000_Normal.jpg' -> 'CNV/10/OD/000_NORMAL'."""
    return texto.replace("\\", "/").rsplit(".", 1)[0].upper()


def clave_real(p):
    """Ruta real desde la carpeta de clase en adelante, sin extensión."""
    partes = p.relative_to(RAIZ).parts
    for i, parte in enumerate(partes):
        if parte.upper() in CLASES:
            return "/".join(partes[i:]).rsplit(".", 1)[0].upper()
    return None


filas = list(csv.DictReader(open(csv_path, encoding="utf-8")))
del_csv = {clave_csv(f["Directory"]): f for f in filas}

reales = defaultdict(list)       # clave -> lista de extensiones
sin_clase = 0
for p in RAIZ.rglob("*"):
    if p.suffix.lower() in (".tif", ".jpg"):
        k = clave_real(p)
        if k is None:
            sin_clase += 1
        else:
            reales[k].append(p.suffix.lower())

faltan = [k for k in del_csv if k not in reales]
sobran = [k for k in reales if k not in del_csv]
repetidos = [k for k, v in reales.items() if len(v) > 1]

print(f"Filas en el csv: {len(filas)} | claves de archivos reales: {len(reales)}")
print(f"En el csv pero sin archivo: {len(faltan)} | archivos que el csv no menciona: {len(sobran)}")
print(f"Claves con más de un archivo (tif y jpg a la vez): {len(repetidos)} | archivos sin carpeta de clase: {sin_clase}")
if faltan:
    print("  ejemplos que faltan:", faltan[:5])
if sobran:
    print("  ejemplos que sobran:", sobran[:5])

print("\nImágenes por etiqueta del B-scan (columna Label):")
print(Counter(f["Label"].upper() for f in filas))

cruce = Counter()
for k, exts in reales.items():
    if k in del_csv:
        cruce[(del_csv[k]["Label"].upper(), exts[0])] += 1
print("\nEtiqueta x formato:")
for par, n in sorted(cruce.items()):
    print(" ", par, n)

pacientes = defaultdict(set)
for f in filas:
    pacientes[(f["Class"].upper(), f["Patient ID"])].add(f["Label"].upper())
mixtos = sum(1 for v in pacientes.values() if len(v) > 1)
print(f"\nPacientes: {len(pacientes)} | con etiquetas mezcladas: {mixtos}")
