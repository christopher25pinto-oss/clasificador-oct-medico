"""
tabla1_dataset.py
Cuenta imagenes y pacientes por fuente, particion y clase (Tabla 1 del manuscrito). No usa GPU.
Uso (cmd, carpeta Descargas, con inventario_datos.py copiado ahi):
  py -3.12 tabla1_dataset.py
Salida: pantalla + tabla1_dataset.csv (fuente, particion, clase, imagenes, pacientes).
Revisa: el total debe coincidir con tus 78,642 imagenes (dependiendo de si cuentas Noor, OCTID y AROI en ese total);
los pacientes de Kermany/OCTDL salen del nombre del archivo, y de OCTID no hay pacientes ("n/d").
"""
import argparse
import csv
from collections import defaultdict

from inventario_datos import AROI_DEF, inventario


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aroi", default=AROI_DEF)
    ap.add_argument("--salida", default="tabla1_dataset.csv")
    args = ap.parse_args()

    filas = inventario(args.aroi)
    n = defaultdict(int)
    pac = defaultdict(set)
    for f in filas:
        k = (f["fuente"], f["particion"], f["clase"])
        n[k] += 1
        pac[k].add(f["paciente"])

    print(f"{'fuente':<8} {'particion':<9} {'clase':<18} {'imagenes':>9} {'pacientes':>10}")
    salida = []
    for k in sorted(n):
        p = "n/d" if "n/d" in pac[k] else len(pac[k])
        print(f"{k[0]:<8} {k[1]:<9} {k[2]:<18} {n[k]:>9} {p!s:>10}")
        salida.append([k[0], k[1], k[2], n[k], p])

    print("\nTotales por fuente y particion (imagenes / pacientes):")
    tot, tpac = defaultdict(int), defaultdict(set)
    for f in filas:
        tot[(f["fuente"], f["particion"])] += 1
        tpac[(f["fuente"], f["particion"])].add(f["paciente"])
    for k in sorted(tot):
        p = "n/d" if "n/d" in tpac[k] else len(tpac[k])
        print(f"  {k[0]:<8} {k[1]:<9} {tot[k]:>8} / {p}")
    print(f"\nTOTAL de imagenes en el inventario: {len(filas)}")
    for fuente in sorted({f['fuente'] for f in filas}):
        print(f"  {fuente}: {sum(1 for f in filas if f['fuente'] == fuente)}")

    with open(args.salida, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fuente", "particion", "clase", "imagenes", "pacientes"])
        w.writerows(salida)
    print(f"\nGuardado {args.salida}. Compara el total con 78,642 y anota la diferencia (por ejemplo, Noor/OCTID/AROI).")


if __name__ == "__main__":
    main()
