"""
cv_aroi.py
Validacion cruzada POR PACIENTE en AROI para el experimento de dos etapas.
Usa tus scripts SIN modificarlos (etapa1_segmentacion.py, entrenar_v2.py, prueba_aroi.py)
y los 3 CSV que ya creaste con crear_folds_aroi.py (datasets_raw\\aroi_cv\\).

Para cada fold k:
  1) Etapa 1: segmentador entrenado SOLO con los pacientes que NO estan en el fold k
     (2 de ellos como validacion, segun val_por_fold.csv).
  2) Etapa 2: clasificador con el encoder de esa etapa 1 (el clasificador nunca usa AROI).
  3) prueba_aroi.py SOLO en los pacientes del fold k.

Uso (cmd, carpeta Descargas):
  py -3.12 cv_aroi.py preparar
  py -3.12 cv_aroi.py correr --folds 0 --rapida                 (prueba de humo; NO es la corrida oficial)
  py -3.12 cv_aroi.py correr --folds 0 1 2 3 4 --semillas 1 --ramas todo
Se puede interrumpir y volver a correr el mismo comando: lo ya terminado se salta.
Registro: cv_consola.txt
"""
import argparse
import csv
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path("datasets_raw") / "aroi_cv"
RES = Path("resultados")
LOG = Path("cv_consola.txt")
PASO = 23
RAMAS = {
    "todo": ["--descongelar", "todo"],
    "layer4": ["--descongelar", "layer4", "--lr_backbone", "1e-5"],
}


def decodificar(m):
    v = np.asarray(m)
    if v.ndim == 3:
        v = v[..., 0]
    idx = v.astype(np.int64) if v.max() <= 7 else np.rint(v / PASO).astype(np.int64)
    return np.clip(idx, 0, 7).astype(np.uint8)


def leer_csv(ruta):
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def preparar(args):
    cortes = leer_csv(RAIZ / "cortes.csv")
    val_pac = defaultdict(set)
    for r in leer_csv(RAIZ / "val_por_fold.csv"):
        val_pac[int(r["fold"])].add(r["paciente_val"].strip())
    folds = sorted({int(r["fold"]) for r in cortes})
    for k in folds:
        raiz_k = RAIZ / f"fold{k}"
        if raiz_k.exists() and any(raiz_k.iterdir()):
            print(f"fold {k}: ya existe {raiz_k}; no se toca.")
            continue
        reservados = {r["paciente"] for r in cortes if int(r["fold"]) == k}
        if val_pac[k] & reservados:
            sys.exit(f"ERROR: un paciente de validacion del fold {k} esta en el propio fold.")
        n = defaultdict(int)
        pac = defaultdict(set)
        for r in cortes:
            p = r["paciente"]
            src_b, src_m = Path(r["bscan"]), Path(r["mascara"])
            nombre = src_b.name
            if int(r["fold"]) == k:
                grupo = "reservado"
                for sub, src in (("bscan", src_b), ("semseg", src_m)):
                    d = raiz_k / "aroi" / "test" / sub
                    d.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, d / nombre)          # mascara ORIGINAL: prueba_aroi.py la decodifica
            else:
                grupo = "val" if p in val_pac[k] else "train"
                di = raiz_k / "etapa1" / grupo / "imagenes"
                dm = raiz_k / "etapa1" / grupo / "mascaras"
                di.mkdir(parents=True, exist_ok=True)
                dm.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_b, di / nombre)
                Image.fromarray(decodificar(np.array(Image.open(src_m)))).save(dm / nombre)
            n[grupo] += 1
            pac[grupo].add(p)
        print(f"fold {k}: etapa 1 train {n['train']} cortes / {len(pac['train'])} pacientes | "
              f"val {n['val']} / {len(pac['val'])} | reservado {n['reservado']} / {len(pac['reservado'])}")
    print(f"\nListo en {RAIZ}. Siguiente: py -3.12 cv_aroi.py correr --folds 0 --rapida")


def ejecutar(cmd):
    marca = f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} | {' '.join(cmd)}\n"
    print(marca.strip())
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(marca)
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"ERROR: el comando fallo (codigo {r.returncode}). Mira el final de {LOG}. Nada se borro.")


def correr(args):
    py = sys.executable
    for s in ("etapa1_segmentacion.py", "entrenar_v2.py", "prueba_aroi.py"):
        if not Path(s).exists():
            sys.exit(f"ERROR: falta {s} en esta carpeta.")
    pref = "rap" if args.rapida else "cv"
    for k in args.folds:
        raiz_k = RAIZ / f"fold{k}"
        if not (raiz_k / "etapa1" / "train").exists():
            sys.exit(f"ERROR: falta {raiz_k}. Corre primero: py -3.12 cv_aroi.py preparar")
        nombre1 = f"{pref}{k}"
        enc = RES / f"etapa1_{nombre1}_seed1" / "encoder_etapa1.pt"
        if enc.exists():
            print(f"[fold {k}] etapa 1 ya hecha, se salta.")
        else:
            d1 = enc.parent
            if d1.exists() and any(d1.iterdir()):
                sys.exit(f"ERROR: {d1} existe pero esta incompleta. Renombrala (no la borres) y repite.")
            cmd = [py, "etapa1_segmentacion.py", "--datos", str(raiz_k / "etapa1" / "train"),
                   "--datos_val", str(raiz_k / "etapa1" / "val"), "--clases", "8",
                   "--nombre", nombre1, "--seed", "1"]
            if args.rapida:
                cmd.append("--prueba_rapida")
            ejecutar(cmd)
            if not enc.exists():
                sys.exit("ERROR: la etapa 1 no dejo el encoder.")
        for rama in args.ramas:
            for s in args.semillas:
                nombre2 = f"{nombre1}_etapa2_{rama}"
                modelo = f"v2_{nombre2}_seed{s}"
                d2 = RES / modelo
                if (d2 / "resumen.json").exists():
                    print(f"[fold {k}] {modelo} ya entrenado, se salta.")
                else:
                    if d2.exists() and any(d2.iterdir()):
                        sys.exit(f"ERROR: {d2} existe pero esta incompleta. Renombrala (no la borres) y repite.")
                    cmd = [py, "entrenar_v2.py", "--nombre", nombre2, "--encoder_pt", str(enc),
                          "--noor", "mixto", "--seed", str(s)] + RAMAS[rama]
                    if args.rapida:
                        cmd.append("--prueba_rapida")
                    ejecutar(cmd)
                if (d2 / "aroi_cv" / "aroi_resumen.json").exists():
                    print(f"[fold {k}] prueba AROI de {modelo} ya hecha, se salta.")
                else:
                    ejecutar([py, "prueba_aroi.py", modelo, "--aroi", str(raiz_k / "aroi"),
                              "--splits", "test", "--etiqueta", "cv"])
    print("\nLISTO lo pedido. Cuando esten los 5 folds: py -3.12 analizar_cv_aroi.py --ramas todo --semillas 1")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preparar")
    c = sub.add_parser("correr")
    c.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    c.add_argument("--semillas", type=int, nargs="+", default=[1])
    c.add_argument("--ramas", nargs="+", choices=list(RAMAS), default=["todo"])
    c.add_argument("--rapida", action="store_true", help="prueba de humo (2 epocas, nombres rap*); NO oficial")
    args = ap.parse_args()
    (preparar if args.cmd == "preparar" else correr)(args)


if __name__ == "__main__":
    main()
