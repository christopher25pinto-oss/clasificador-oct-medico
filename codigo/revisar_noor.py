"""
Revisa el dataset Noor ya descomprimido.

Uso (cmd):
    cd C:\\Users\\USER\\Descargas
    py -3.12 revisar_noor.py

Qué muestra:
1. Cuántos archivos hay frente a las filas del csv, y cuáles faltan o sobran.
2. Cuántas imágenes hay por ETIQUETA de cada B-scan (columna Label), que es la que
   hay que usar. La carpeta (CNV / DRUSEN / NORMAL) es el diagnóstico del paciente,
   no el de cada imagen.
3. El cruce etiqueta x formato (tif / jpg), para ver si el formato delata la clase.
4. Cuántos pacientes tienen B-scans con etiquetas mezcladas.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(r"C:\Users\USER\Descargas\datasets_raw\noor")
csv_path = next(RAIZ.rglob("data_information.csv"))


def clave(texto):
    """'CNV/1/000_Drusen.jpg' -> 'CNV/1/000_DRUSEN' (sin extensión, en mayúsculas)."""
    return texto.replace("\\", "/").rsplit(".", 1)[0].upper()


filas = list(csv.DictReader(open(csv_path, encoding="utf-8")))

# archivos reales: clave = clase/paciente/nombre (las últimas 3 partes de la ruta)
reales = {}
for p in RAIZ.rglob("*"):
    if p.suffix.lower() in (".tif", ".jpg"):
        k = clave("/".join(p.parts[-3:]))
        reales[k] = p.suffix.lower()

del_csv = {clave(f["Directory"]): f for f in filas}
faltan = [k for k in del_csv if k not in reales]
sobran = [k for k in reales if k not in del_csv]

print(f"Filas en el csv: {len(filas)} | archivos reales: {len(reales)}")
print(f"En el csv pero sin archivo: {len(faltan)} | archivos que el csv no menciona: {len(sobran)}")
if faltan:
    print("  ejemplos que faltan:", faltan[:5])
if sobran:
    print("  ejemplos que sobran:", sobran[:5])

print("\nImágenes por etiqueta del B-scan (columna Label):")
print(Counter(f["Label"].upper() for f in filas))

cruce = Counter()
for k, ext in reales.items():
    if k in del_csv:
        cruce[(del_csv[k]["Label"].upper(), ext)] += 1
print("\nEtiqueta x formato:")
for par, n in sorted(cruce.items()):
    print(" ", par, n)

pacientes = defaultdict(set)
carpeta = {}
for f in filas:
    pid = (f["Class"].upper(), f["Patient ID"])
    pacientes[pid].add(f["Label"].upper())
    carpeta[pid] = f["Class"].upper()

mixtos = sum(1 for v in pacientes.values() if len(v) > 1)
print(f"\nPacientes: {len(pacientes)} | con etiquetas mezcladas entre sus B-scans: {mixtos}")
print("Pacientes por carpeta:", Counter(carpeta.values()))
