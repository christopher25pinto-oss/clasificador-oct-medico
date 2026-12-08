"""
inspeccion_iamd.py
Mira por dentro los archivos .mat de Duke iAMD (carpetas amd y control) SIN convertir nada.
Muestra: cuantos archivos hay, tamano total, y para los primeros archivos de cada grupo las variables
que contienen (nombre, forma, tipo). Si el .mat es del formato nuevo (v7.3) usa h5py.

Uso (cmd, carpeta Descargas):
  py -3.12 inspeccion_iamd.py
  py -3.12 inspeccion_iamd.py --n 3
Si falta h5py:  py -3.12 -m pip install h5py
"""
import argparse
from pathlib import Path


def mirar(ruta):
    try:
        import scipy.io as sio
        info = sio.whosmat(str(ruta))
        print("   formato: MATLAB clasico (scipy)")
        for nombre, forma, tipo in info:
            print(f"   - {nombre}: forma {forma}, tipo {tipo}")
        return
    except NotImplementedError:
        pass
    except Exception as e:
        print(f"   scipy no pudo leerlo: {type(e).__name__}: {e}")
    try:
        import h5py
    except ImportError:
        print("   Es formato v7.3 (HDF5) y falta h5py: py -3.12 -m pip install h5py")
        return
    print("   formato: MATLAB v7.3 (HDF5, h5py)")
    with h5py.File(str(ruta), "r") as f:
        def visitar(nombre, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"   - {nombre}: forma {obj.shape}, tipo {obj.dtype}")
        f.visititems(visitar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default=str(Path("datasets_raw") / "duke_iamd"))
    ap.add_argument("--n", type=int, default=2, help="cuantos archivos mirar por grupo")
    args = ap.parse_args()
    for grupo in ("amd", "control"):
        archivos = sorted(Path(args.raiz, grupo).rglob("*.mat"))
        gb = sum(p.stat().st_size for p in archivos) / 1e9
        print(f"\n=== {grupo}: {len(archivos)} archivos .mat, {gb:.2f} GB ===")
        for p in archivos[:args.n]:
            print(f"\n{p.name}  ({p.stat().st_size / 1e6:.1f} MB)")
            mirar(p)
        if archivos:
            tam = [p.stat().st_size for p in archivos]
            print(f"\nTamano de archivo: minimo {min(tam) / 1e6:.1f} MB, maximo {max(tam) / 1e6:.1f} MB")
    print("\nCopia esta salida completa para preparar la conversion.")


if __name__ == "__main__":
    main()
