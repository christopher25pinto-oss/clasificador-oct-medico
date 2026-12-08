"""
comparar_gradcam.py
Compara dos auditorías de auditoria_gradcam_noor.py IMAGEN POR IMAGEN (son las mismas imágenes
porque la semilla y la división de pacientes son fijas).

Uso (cmd):
    cd C:\\Users\\USER\\Descargas
    py -3.12 comparar_gradcam.py multi_mixto_sin_fda_seed1 exp7_seed2

Muestra, por clase, la diferencia (primer modelo menos segundo) en:
  - enriquecimiento_tejido (mayor = atención más concentrada en la retina)
  - fraccion_borde (menor = menos atención en el marco de la imagen)
con un intervalo de confianza del 95% por bootstrap. Si el intervalo incluye el 0, la
diferencia no se distingue de cero con estas imágenes.
"""
import csv
import sys
from pathlib import Path

import numpy as np

RESULTADOS = Path(r"C:\Users\USER\Descargas\resultados")


def leer(corrida):
    ruta = RESULTADOS / corrida / "gradcam_noor" / "gradcam_noor_resumen.csv"
    filas = {}
    with open(ruta, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            filas[(r["clase_real"], r["archivo"])] = r
    return filas


def intervalo(d, n_boot=10000, semilla=0):
    rng = np.random.default_rng(semilla)
    medias = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return np.percentile(medias, [2.5, 97.5])


a_nombre, b_nombre = sys.argv[1], sys.argv[2]
A, B = leer(a_nombre), leer(b_nombre)
comunes = sorted(set(A) & set(B))
print(f"A = {a_nombre} | B = {b_nombre} | imágenes en común: {len(comunes)} de {len(A)} y {len(B)}")
if len(comunes) < 0.9 * min(len(A), len(B)):
    print("AVISO: pocas imágenes en común. ¿Las dos auditorías usaron la misma semilla y división?")

for clase in sorted({c for c, _ in comunes}):
    claves = [k for k in comunes if k[0] == clase]
    print(f"\n{clase} (n={len(claves)})")
    ok_a = np.mean([int(A[k]["correcta"]) for k in claves])
    ok_b = np.mean([int(B[k]["correcta"]) for k in claves])
    print(f"  aciertos: A {ok_a:.0%} | B {ok_b:.0%}")
    for col, mejor in (("enriquecimiento_tejido", "mayor = más en la retina"),
                       ("fraccion_borde", "menor = menos en el borde")):
        va = np.array([float(A[k][col]) for k in claves])
        vb = np.array([float(B[k][col]) for k in claves])
        ok = ~(np.isnan(va) | np.isnan(vb))
        d = (va - vb)[ok]
        lo, hi = intervalo(d)
        print(f"  {col} ({mejor}): A {np.median(va[ok]):.2f} | B {np.median(vb[ok]):.2f} | "
              f"diferencia media {d.mean():+.3f} IC95% [{lo:+.3f}, {hi:+.3f}] | "
              f"A mayor que B en {np.mean(d > 0):.0%} de las imágenes")
