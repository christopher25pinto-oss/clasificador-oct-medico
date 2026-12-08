"""
preparar_aroi_etapa1.py
Prepara SOLO los splits train y val de AROI para la etapa 1 (segmentacion de capas y lesiones).
El split TEST no se lee ni se copia: queda reservado para evaluar.

Convierte las mascaras de AROI (valores 0, 23, 46, ... 161) a indices 0..7:
  0 sobre ILM | 1 ILM-IPL/INL | 2 IPL/INL-RPE | 3 RPE-BM | 4 bajo BM | 5 quiste | 6 PED | 7 SRF

Uso (carpeta Descargas):
  py -3.12 preparar_aroi_etapa1.py
Crea:  datasets_raw\\aroi_etapa1\\train\\{imagenes,mascaras}  y  datasets_raw\\aroi_etapa1\\val\\{imagenes,mascaras}
Luego:
  py -3.12 etapa1_segmentacion.py --datos datasets_raw\\aroi_etapa1\\train --datos_val datasets_raw\\aroi_etapa1\\val --clases 8 --nombre aroi
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

PASO = 23
NOMBRES = ["sobre ILM", "ILM-IPL/INL", "IPL/INL-RPE", "RPE-BM", "bajo BM", "quiste", "PED", "SRF"]
SPLITS = ("train", "val")          # test NO se incluye a proposito


def decodificar(m):
    v = np.asarray(m)
    if v.ndim == 3:
        v = v[..., 0]
    idx = v.astype(np.int64) if v.max() <= 7 else np.rint(v / PASO).astype(np.int64)
    return np.clip(idx, 0, 7).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aroi", default=r"C:\Users\USER\Descargas\datasets_raw\aroi\AROI")
    ap.add_argument("--salida", default=r"C:\Users\USER\Descargas\datasets_raw\aroi_etapa1")
    args = ap.parse_args()
    aroi, salida = Path(args.aroi), Path(args.salida)

    for sp in SPLITS:
        (salida / sp / "imagenes").mkdir(parents=True, exist_ok=True)
        (salida / sp / "mascaras").mkdir(parents=True, exist_ok=True)
        conteo = np.zeros(8, dtype=np.int64)
        pacientes, n = set(), 0
        for p in sorted((aroi / sp / "bscan").glob("*.png")):
            m = aroi / sp / "semseg" / p.name
            if not m.exists():
                print(f"AVISO: {p.name} sin mascara; se omite")
                continue
            idx = decodificar(np.array(Image.open(m)))
            Image.fromarray(idx, mode="L").save(salida / sp / "mascaras" / p.name)
            shutil.copy2(p, salida / sp / "imagenes" / p.name)
            conteo += np.bincount(idx.ravel(), minlength=8)
            pacientes.add(p.stem.split("_")[0])
            n += 1
        tot = conteo.sum()
        print(f"\n{sp}: {n} cortes de {len(pacientes)} pacientes")
        for i, nom in enumerate(NOMBRES):
            print(f"   clase {i} {nom:<12} {conteo[i] / tot:7.3%} de los pixeles")
    print(f"\nListo en {salida}. El split test NO se toco.")
    print("Siguiente:")
    print(r"  py -3.12 etapa1_segmentacion.py --datos datasets_raw\aroi_etapa1\train "
          r"--datos_val datasets_raw\aroi_etapa1\val --clases 8 --nombre aroi --prueba_rapida")


if __name__ == "__main__":
    main()
