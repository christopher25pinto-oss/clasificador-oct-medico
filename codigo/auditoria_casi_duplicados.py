"""
auditoria_casi_duplicados.py
Busca imagenes CASI IGUALES entre lo que se usa para ENTRENAR y lo que se usa para EVALUAR
(val/test de dataset_final, val/test de Noor y AROI). El MD5 solo detecta copias exactas; esto detecta
tambien copias reescaladas, recomprimidas o con pequenos cambios, usando un hash de diferencias (dHash de 256 bits).
No usa GPU ni multiproceso (para no volver a tener el error 1455).

Uso (cmd, carpeta Descargas, con inventario_datos.py copiado ahi):
  py -3.12 auditoria_casi_duplicados.py --umbral 6 --pares 30
Opciones: --umbral N (maximo de bits distintos de 256; hasta 31), --pares N (guarda N pares como imagen para revisarlos a ojo),
          --recalcular (ignora hashes_casi_cache.npz).
Salida: auditoria_casi_duplicados.csv, auditoria_casi_pares\\*.png y un resumen en pantalla.
Importante: imagenes muy parecidas de PACIENTES DISTINTOS no son 'duplicados' reales; por eso hay que mirar los pares.
Y cortes vecinos del MISMO paciente en la misma particion no cuentan (solo se comparan train contra evaluacion).
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from inventario_datos import AROI_DEF, inventario

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hash_imagen(ruta):
    im = Image.open(ruta)
    try:
        im.draft("L", (96, 96))
    except Exception:
        pass
    if im.mode in ("I;16", "I", "F"):
        a = np.array(im, dtype=np.float64)
        a = (a - a.min()) / max(1.0, a.max() - a.min()) * 255
        im = Image.fromarray(a.astype(np.uint8))
    g = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).astype(np.uint8).ravel())      # 256 bits = 32 bytes


def calcular_hashes(rutas, cache, recalcular):
    previo = {}
    if Path(cache).exists() and not recalcular:
        z = np.load(cache, allow_pickle=False)
        previo = dict(zip(z["rutas"].tolist(), z["h"]))
    H = np.zeros((len(rutas), 32), dtype=np.uint8)
    nuevos = 0
    for i, r in enumerate(rutas):
        if r in previo:
            H[i] = previo[r]
        else:
            try:
                H[i] = hash_imagen(r)
            except Exception as e:
                print(f"AVISO: no pude leer {r}: {e}")
            nuevos += 1
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(rutas)} imagenes procesadas")
    if nuevos:
        np.savez_compressed(cache, rutas=np.array(rutas), h=H)
    return H


def guardar_par(a, b, d, destino, n):
    ia = Image.open(a).convert("L").resize((256, 256))
    ib = Image.open(b).convert("L").resize((256, 256))
    lienzo = Image.new("L", (520, 256), 128)
    lienzo.paste(ia, (0, 0))
    lienzo.paste(ib, (264, 0))
    lienzo.save(Path(destino) / f"par_{n:03d}_dist{d}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aroi", default=AROI_DEF)
    ap.add_argument("--umbral", type=int, default=6)
    ap.add_argument("--pares", type=int, default=30)
    ap.add_argument("--max_cand", type=int, default=5000)
    ap.add_argument("--recalcular", action="store_true")
    args = ap.parse_args()
    if args.umbral > 31:
        raise SystemExit("ERROR: --umbral maximo 31.")
    bandas = 8 if args.umbral <= 7 else 16 if args.umbral <= 15 else 32     # principio del casillero: siempre queda una banda igual
    tam = 32 // bandas

    filas = inventario(args.aroi)
    print(f"Inventario: {len(filas)} imagenes. Calculando hashes (la primera vez tarda; se guarda hashes_casi_cache.npz)...")
    rutas = [f["ruta"] for f in filas]
    H = calcular_hashes(rutas, "hashes_casi_cache.npz", args.recalcular)

    es_train = np.array([f["particion"] == "train" for f in filas])
    es_eval = np.array([f["particion"] in ("val", "test", "externa") for f in filas])
    idx_tr, idx_ev = np.where(es_train)[0], np.where(es_eval)[0]
    print(f"Lado entrenamiento: {len(idx_tr)} imagenes | lado evaluacion: {len(idx_ev)} imagenes | umbral {args.umbral}/256 bits")

    indices = [defaultdict(list) for _ in range(bandas)]
    for j in idx_tr:
        fila = H[j]
        for b in range(bandas):
            indices[b][fila[b * tam:(b + 1) * tam].tobytes()].append(j)

    pares = []
    for i in idx_ev:
        cand = set()
        for b in range(bandas):
            cand.update(indices[b].get(H[i][b * tam:(b + 1) * tam].tobytes(), ()))
        if not cand:
            continue
        cand = np.fromiter(cand, dtype=np.int64)
        if len(cand) > args.max_cand:
            cand = cand[:args.max_cand]
        d = POP[np.bitwise_xor(H[cand], H[i])].sum(axis=1)
        for j, dist in zip(cand[d <= args.umbral], d[d <= args.umbral]):
            pares.append((i, int(j), int(dist)))

    with open("auditoria_casi_duplicados.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["distancia", "fuente_eval", "particion_eval", "paciente_eval", "ruta_eval",
                    "fuente_train", "paciente_train", "ruta_train"])
        for i, j, d in sorted(pares, key=lambda x: x[2]):
            a, b = filas[i], filas[j]
            w.writerow([d, a["fuente"], a["particion"], a["paciente"], a["ruta"], b["fuente"], b["paciente"], b["ruta"]])

    print("\n=== RESUMEN ===")
    tot = Counter((filas[i]["fuente"], filas[i]["particion"]) for i in idx_ev)
    con = Counter()
    for i in {p[0] for p in pares}:
        con[(filas[i]["fuente"], filas[i]["particion"])] += 1
    print("Imagenes de evaluacion con al menos un casi-duplicado en entrenamiento:")
    for k in sorted(tot):
        print(f"  {k[0]:<8} {k[1]:<8} {con[k]:>6} de {tot[k]:>6}  ({con[k] / tot[k]:.2%})")
    cruces = Counter((filas[i]["fuente"], filas[j]["fuente"]) for i, j, _ in pares)
    if cruces:
        print("\nPares por fuente (evaluacion -> entrenamiento):")
        for (a, b), n in cruces.most_common():
            print(f"  {a:<8} -> {b:<8} {n}")
    exactos = sum(1 for _, _, d in pares if d == 0)
    print(f"\nPares con distancia 0 (practicamente identicos): {exactos}")
    print(f"Pares totales con distancia <= {args.umbral}: {len(pares)}")

    if args.pares and pares:
        Path("auditoria_casi_pares").mkdir(exist_ok=True)
        for n, (i, j, d) in enumerate(sorted(pares, key=lambda x: x[2])[:args.pares], 1):
            try:
                guardar_par(filas[i]["ruta"], filas[j]["ruta"], d, "auditoria_casi_pares", n)
            except Exception as e:
                print(f"AVISO: no pude guardar el par {n}: {e}")
        print(f"Guardados hasta {args.pares} pares en auditoria_casi_pares\\ (los mas parecidos primero). MIRALOS: izquierda evaluacion, derecha entrenamiento.")
    print("\nGuardado auditoria_casi_duplicados.csv. Si hay pares reales entre entrenamiento y evaluacion, avisame ANTES de tocar nada.")


if __name__ == "__main__":
    main()
