"""
auditoria_kermany.py
Mide cuanto se solapan los pacientes de Kermany entre train / val / test,
usando el manifiesto que genera organizar_dataset_oct.py.

Uso:  py -3.12 auditoria_kermany.py
"""

import collections
import csv
from pathlib import Path

MANIFIESTO = Path(r"C:\Users\USER\Descargas\dataset_final\manifiesto_dataset.csv")

with open(MANIFIESTO, encoding="utf-8", newline="") as f:
    filas = [r for r in csv.DictReader(f) if r["origen"] == "Kermany" and r["paciente"]]

splits_de = collections.defaultdict(set)   # paciente -> splits donde aparece
clases_de = collections.defaultdict(set)   # paciente -> clases con las que aparece
for r in filas:
    splits_de[r["paciente"]].add(r["split"])
    clases_de[r["paciente"]].add(r["clase"])

print(f"Imagenes de Kermany analizadas: {len(filas)} | pacientes distintos: {len(splits_de)}")

print("\n--- Pacientes por split ---")
for s in ("train", "val", "test"):
    print(f"{s}: {sum(1 for v in splits_de.values() if s in v)} pacientes")

print("\n--- Pacientes que aparecen en mas de un split ---")
pares = {
    "train y test": {"train", "test"},
    "train y val": {"train", "val"},
    "val y test": {"val", "test"},
    "los tres": {"train", "val", "test"},
}
for nombre, req in pares.items():
    n = sum(1 for v in splits_de.values() if req <= v)
    print(f"{nombre}: {n}")

print("\n--- Imagenes de val/test cuyo paciente tambien esta en train ---")
print(f"{'split':<6}{'clase':<9}{'imagenes':>9}{'con paciente en train':>24}{'%':>8}")
tot = collections.Counter()
afect = collections.Counter()
for r in filas:
    if r["split"] == "train":
        continue
    clave = (r["split"], r["clase"])
    tot[clave] += 1
    if "train" in splits_de[r["paciente"]]:
        afect[clave] += 1
for clave in sorted(tot):
    pct = 100 * afect[clave] / tot[clave]
    print(f"{clave[0]:<6}{clave[1]:<9}{tot[clave]:>9}{afect[clave]:>24}{pct:>7.1f}%")
for s in ("val", "test"):
    t = sum(v for (sp, _), v in tot.items() if sp == s)
    a = sum(v for (sp, _), v in afect.items() if sp == s)
    print(f"TOTAL {s}: {a} de {t} imagenes ({100 * a / t:.1f}%) tienen un paciente que tambien esta en train")

print("\n--- Consistencia del ID ---")
multi = sum(1 for c in clases_de.values() if len(c) > 1)
print(f"Pacientes con imagenes en mas de una clase: {multi}")
print("(Si es mayor que 0, el numero del nombre de archivo puede no ser un ID unico de paciente.)")
