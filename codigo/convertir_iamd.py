"""
convertir_iamd.py
Convierte los volumenes de Duke iAMD (.mat) a PNG de escala de grises, con el ID del paciente en el nombre.
No usa GPU. Solo se leen las imagenes ('images'); NO se copian la edad ni las capas ('Age', 'layerMaps').

Regla de muestreo (fijala por escrito ANTES de ver resultados): por paciente se guardan --por_paciente cortes
(40 por defecto), equiespaciados a lo largo de los 100 cortes del volumen. Asi iAMD tiene una densidad parecida
a la de Noor (unas 38 imagenes por paciente) y ningun paciente pesa mas que otro.

Uso (cmd, carpeta Descargas):
  py -3.12 convertir_iamd.py
  py -3.12 convertir_iamd.py --por_paciente 40
Salida: datasets_raw\\duke_iamd_png\\{amd,control}\\<GRUPO>_<ID>_<corte>.png y iamd_manifiesto.csv
Se puede interrumpir y repetir: los pacientes ya convertidos se saltan.
Condiciones de Duke: solo investigacion/educacion; no comercializar ni redistribuir las imagenes; citar Farsiu et al., Ophthalmology 2014.
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat


def a_uint8(corte, aviso):
    a = np.nan_to_num(np.asarray(corte, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mx = float(a.max()) if a.size else 0.0
    if mx <= 1.5:
        a = a * 255.0
    elif mx > 255.0:
        if not aviso.get("grande"):
            print(f"AVISO: valores hasta {mx:.1f}; se reescala a 0-255 (revisa que sea lo esperado).")
            aviso["grande"] = True
        a = a * (255.0 / mx)
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default=str(Path("datasets_raw") / "duke_iamd"))
    ap.add_argument("--salida", default=str(Path("datasets_raw") / "duke_iamd_png"))
    ap.add_argument("--por_paciente", type=int, default=40)
    args = ap.parse_args()

    entrada, salida = Path(args.entrada), Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    manifiesto = salida / "iamd_manifiesto.csv"
    filas = []
    if manifiesto.exists():
        with open(manifiesto, newline="", encoding="utf-8") as f:
            filas = list(csv.DictReader(f))
    hechos = {f["paciente"] for f in filas}

    aviso = {}
    primero = True
    total = 0
    for grupo, etiqueta in (("amd", "AMD"), ("control", "CONTROL")):
        archivos = sorted((entrada / grupo).rglob("*.mat"))
        (salida / grupo).mkdir(parents=True, exist_ok=True)
        print(f"\n{grupo}: {len(archivos)} volumenes")
        for n, mat in enumerate(archivos, 1):
            m = re.search(r"Subject_(\d+)", mat.stem)
            if not m:
                print(f"AVISO: no pude sacar el ID de {mat.name}; se salta.")
                continue
            paciente = f"{etiqueta}_{m.group(1)}"
            if paciente in hechos:
                continue
            vol = loadmat(str(mat), variable_names=["images"])["images"]
            if vol.ndim != 3:
                print(f"AVISO: {mat.name} tiene forma {vol.shape}; se salta.")
                continue
            if primero:
                print(f"Primer volumen {mat.name}: forma {vol.shape}, minimo {np.nanmin(vol):.3f}, "
                      f"maximo {np.nanmax(vol):.3f}, NaN {int(np.isnan(vol).sum())}")
                primero = False
            nc = vol.shape[2]
            idx = np.unique(np.linspace(0, nc - 1, args.por_paciente).round().astype(int))
            for i in idx:
                nombre = f"{paciente}_{i:03d}.png"
                Image.fromarray(a_uint8(vol[:, :, i], aviso)).save(salida / grupo / nombre)
                filas.append({"ruta": str(salida / grupo / nombre), "grupo": etiqueta, "paciente": paciente,
                              "corte": int(i)})
                total += 1
            hechos.add(paciente)
            if n % 20 == 0:
                print(f"  {n}/{len(archivos)} volumenes; {total} imagenes nuevas")
                _guardar(manifiesto, filas)
    _guardar(manifiesto, filas)
    por_grupo = {g: sum(1 for f in filas if f["grupo"] == g) for g in ("AMD", "CONTROL")}
    pac_grupo = {g: len({f["paciente"] for f in filas if f["grupo"] == g}) for g in ("AMD", "CONTROL")}
    print(f"\nListo. Imagenes: {por_grupo}; pacientes: {pac_grupo}. Manifiesto: {manifiesto}")


def _guardar(ruta, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ruta", "grupo", "paciente", "corte"])
        w.writeheader()
        w.writerows(filas)


if __name__ == "__main__":
    main()
