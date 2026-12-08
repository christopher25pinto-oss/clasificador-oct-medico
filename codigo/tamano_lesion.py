"""
tamano_lesion.py   (EXPLORATORIO; no esta en el protocolo)
Usa los CSV que ya genero prueba_aroi.py (no vuelve a correr ningun modelo ni necesita GPU).
Responde: ¿el Grad-CAM localiza igual de bien las lesiones CHICAS que las GRANDES?
Divide los B-scans con lesion en tres grupos de igual tamano segun la fraccion de la imagen ocupada por lesion
(pequena, mediana, grande) y, en cada grupo, calcula:
  - punto maximo del Grad-CAM dentro de la lesion (dilatada) y cuanto se esperaria por azar
  - enriquecimiento mediano
con IC95% remuestreando pacientes.

Uso (carpeta Descargas):
  py -3.12 tamano_lesion.py v2_todo_seed1 v2_todo_seed2 v2_todo_seed3 v2_control_seed1 v2_control_seed2 v2_control_seed3
Lee resultados\\<modelo>\\aroi\\aroi_por_imagen.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ETIQUETAS = ["pequena", "mediana", "grande"]


def leer(ruta):
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = [r for r in csv.DictReader(f)]
    return [r for r in filas if r["con_lesion"] == "1" and r.get("punto_en_lesion", "") != ""]


def ic(pacientes, valores, est, n_boot=1000, semilla=1):
    pacientes = np.asarray(pacientes)
    valores = np.asarray(valores, dtype=float)
    ids = np.unique(pacientes)
    por = {p: valores[pacientes == p] for p in ids}
    rng = np.random.default_rng(semilla)
    res = []
    for _ in range(n_boot):
        v = np.concatenate([por[p] for p in rng.choice(ids, size=len(ids), replace=True)])
        res.append(est(v) if len(v) else np.nan)
    return np.nanpercentile(res, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelos", nargs="+")
    ap.add_argument("--resultados", default=r"C:\Users\USER\Descargas\resultados")
    ap.add_argument("--carpeta", default="aroi", help="subcarpeta con el CSV (aroi, aroi_sens_0005, ...)")
    args = ap.parse_args()

    for modelo in args.modelos:
        ruta = Path(args.resultados) / modelo / args.carpeta / "aroi_por_imagen.csv"
        if not ruta.exists():
            print(f"\n{modelo}: no existe {ruta}")
            continue
        filas = leer(ruta)
        frac = np.array([float(r["frac_lesion"]) for r in filas])
        pun = np.array([float(r["punto_en_lesion"]) for r in filas])
        azar = np.array([float(r["azar_punto"]) for r in filas])
        enr = np.array([float(r["enriquecimiento"]) for r in filas])
        pac = np.array([r["paciente"] for r in filas])
        cortes = np.quantile(frac, [1 / 3, 2 / 3])
        grupo = np.digitize(frac, cortes)
        print(f"\n{modelo}  ({len(filas)} B-scans con lesion; cortes de tamano: {cortes[0]:.2%} y {cortes[1]:.2%} de la imagen)")
        print(f"  {'tamano':<9} {'n':>4}  {'punto en lesion':>26}  {'azar':>6}  {'enriquecimiento (mediana)':>27}")
        for g, nombre in enumerate(ETIQUETAS):
            m = grupo == g
            lo, hi = ic(pac[m], pun[m], np.mean)
            elo, ehi = ic(pac[m], enr[m], np.nanmedian)
            print(f"  {nombre:<9} {int(m.sum()):>4}  {pun[m].mean():6.1%} [{lo:5.1%} - {hi:5.1%}]   "
                  f"{azar[m].mean():5.1%}  {np.nanmedian(enr[m]):6.2f} [{elo:4.2f} - {ehi:4.2f}]")
    print("\nExploratorio: anotalo como tal. 'azar' = punto al azar dentro de la retina, con la lesion dilatada.")


if __name__ == "__main__":
    main()
