"""
comparar_gradcam_v2.py
Compara dos auditorías de auditoria_gradcam_noor.py imagen por imagen.

CORRECCIÓN respecto a la v1: en Noor los nombres de archivo se repiten entre pacientes
(000_Drusen.jpg existe en muchas carpetas), así que la v1 solo emparejó 85 de 300 imágenes.
Aquí se empareja por 'id' (DRUSEN_001, ...), que es el mismo en las dos auditorías porque la
semilla y la división de pacientes son fijas, y se comprueba que el archivo coincida.

También separa:
  - TODAS las imágenes emparejadas, y
  - solo las que AMBOS modelos aciertan. Es la comparación justa de dónde mira cada modelo:
    cuando un modelo se equivoca, el mapa sobre la clase real suele ser peor, y eso mezclaría
    "mira peor" con "acierta menos".

Uso (cmd):
    cd C:\\Users\\USER\\Descargas
    py -3.12 comparar_gradcam_v2.py multi_mixto_sin_fda_seed1 exp7_seed2
"""
import csv
import sys
from pathlib import Path

import numpy as np

RESULTADOS = Path(r"C:\Users\USER\Descargas\resultados")


def leer(corrida):
    ruta = RESULTADOS / corrida / "gradcam_noor" / "gradcam_noor_resumen.csv"
    with open(ruta, encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def intervalo(d, n_boot=10000, semilla=0):
    rng = np.random.default_rng(semilla)
    medias = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return np.percentile(medias, [2.5, 97.5])


def comparar(A, B, ids, titulo):
    print(f"  [{titulo}] n={len(ids)}")
    for col, nota in (("enriquecimiento_tejido", "mayor = más en la retina"),
                      ("fraccion_borde", "menor = menos en el borde")):
        va = np.array([float(A[i][col]) for i in ids])
        vb = np.array([float(B[i][col]) for i in ids])
        ok = ~(np.isnan(va) | np.isnan(vb))
        if ok.sum() < 5:
            print(f"    {col}: muy pocas imágenes")
            continue
        d = (va - vb)[ok]
        lo, hi = intervalo(d)
        print(f"    {col} ({nota}): A {np.median(va[ok]):.2f} | B {np.median(vb[ok]):.2f} | "
              f"dif. media {d.mean():+.3f} IC95% [{lo:+.3f}, {hi:+.3f}] | A mayor en {np.mean(d > 0):.0%}")


a_nombre, b_nombre = sys.argv[1], sys.argv[2]
A, B = leer(a_nombre), leer(b_nombre)
ids = sorted(set(A) & set(B))
distintas = [i for i in ids if A[i]["archivo"] != B[i]["archivo"]]
print(f"A = {a_nombre} | B = {b_nombre} | ids en común: {len(ids)} de {len(A)} y {len(B)}")
if distintas:
    raise SystemExit(f"ERROR: {len(distintas)} ids apuntan a archivos distintos en A y B; "
                     "las auditorías no usaron las mismas imágenes.")

for clase in sorted({A[i]["clase_real"] for i in ids}):
    de_clase = [i for i in ids if A[i]["clase_real"] == clase]
    ambos = [i for i in de_clase if int(A[i]["correcta"]) and int(B[i]["correcta"])]
    acc_a = np.mean([int(A[i]["correcta"]) for i in de_clase])
    acc_b = np.mean([int(B[i]["correcta"]) for i in de_clase])
    print(f"\n{clase}: aciertos A {acc_a:.0%} | B {acc_b:.0%}")
    comparar(A, B, de_clase, "todas las imágenes")
    comparar(A, B, ambos, "solo las que ambos modelos aciertan")
