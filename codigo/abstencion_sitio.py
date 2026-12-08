"""
abstencion_sitio.py
ABSTENCION ("no estoy seguro, revisar") y CALIBRACION con los resultados que YA tienes de la curva.
NO entrena nada: lee resultados\\v2_curva_k*_s*_seed*\\predicciones_noor.csv (columna 'confianza' =
probabilidad maxima del clasificador) y curva_sitio\\k0_s1.json (que paciente es cada imagen).

Pregunta: si el software se abstiene en las imagenes menos seguras, cuanto sube el recall balanceado
en las que si responde, y a que costo (cobertura = % de imagenes que contesta)?

Uso (cmd, carpeta Descargas):
  py -3.12 abstencion_sitio.py --ks 0 5 10 20 40 80 --subs 1 2 3 --seed 1 --objetivo 0.90

Limites importantes (ya anotados para el manuscrito):
  * Es un analisis de ranking sobre los pacientes de prueba: mide si "confianza" ordena bien aciertos y errores.
    Para un software real, el umbral se debe fijar con datos de VALIDACION, nunca con estos pacientes.
  * Solo hay la probabilidad maxima (no los logits), asi que la calibracion se mide (ECE) pero no se corrige
    con escalado de temperatura.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

RES = Path("resultados")
INFO = Path("curva_sitio")
CLASES3 = ("CNV", "DRUSEN", "NORMAL")
COBERTURAS = [1.00, 0.90, 0.80, 0.70, 0.60, 0.50]


def cargar(ruta_csv, mapa):
    pacs, cls, ok, conf = [], [], [], []
    with open(ruta_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["real"] not in CLASES3:
                continue
            pacs.append(mapa[r["ruta"]])
            cls.append(CLASES3.index(r["real"]))
            ok.append(int(r["predicha"] == r["real"]))
            conf.append(float(r["confianza"]))
    ids = {p: i for i, p in enumerate(sorted(set(pacs)))}
    pac = np.array([ids[p] for p in pacs])
    return pac, np.array(cls), np.array(ok), np.array(conf)


def recall_aceptadas(cls, ok, orden, m):
    sel = orden[:m]
    rs = []
    for c in range(3):
        mc = cls[sel] == c
        if mc.sum() > 0:
            rs.append(ok[sel][mc].mean())
    return float(np.mean(rs)) if rs else float("nan")


def ece(ok, conf, bins=10):
    n = len(conf)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            e += abs(ok[m].mean() - conf[m].mean()) * m.sum() / n
    return float(e)


def metricas(cls, ok, conf, idx):
    c, o, f = cls[idx], ok[idx], conf[idx]
    orden = np.argsort(-f, kind="stable")
    out = [recall_aceptadas(c, o, orden, max(1, int(round(cob * len(f))))) for cob in COBERTURAS]
    return out, ece(o, f), float(f.mean() - o.mean())


def correr_una(ruta, mapa, n_boot, rng):
    pac, cls, ok, conf = cargar(ruta, mapa)
    n_p = pac.max() + 1
    por_pac = [np.where(pac == i)[0] for i in range(n_p)]
    est, e, gap = metricas(cls, ok, conf, np.arange(len(conf)))
    bs = []
    for _ in range(n_boot):
        j = rng.integers(0, n_p, n_p)
        bs.append(metricas(cls, ok, conf, np.concatenate([por_pac[i] for i in j]))[0])
    bs = np.array(bs)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return est, lo, hi, e, gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 5, 10, 20, 40, 80])
    ap.add_argument("--subs", type=int, nargs="+", default=[1])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--objetivo", type=float, default=0.90)
    ap.add_argument("--n_boot", type=int, default=500)
    args = ap.parse_args()
    rng = np.random.default_rng(1)

    ruta0 = INFO / f"k0_s{args.subs[0]}.json"
    if not ruta0.exists():
        raise SystemExit(f"ERROR: falta {ruta0}")
    mapa = json.load(open(ruta0, encoding="utf-8"))["test_paciente_de_ruta"]

    cab = "  ".join(f"{int(c * 100):>3}%" for c in COBERTURAS)
    print("Recall balanceado entre las imagenes que el software SI contesta, segun cobertura")
    print(f"   k  sub | {cab} |  ECE | confianza media - acierto\n")
    por_k = {}
    resumen = {}
    for k in args.ks:
        for sub in args.subs:
            if k == 0 and sub != args.subs[0]:
                continue
            ruta = RES / f"v2_curva_k{k}_s{sub}_seed{args.seed}" / "predicciones_noor.csv"
            if not ruta.exists():
                continue
            est, lo, hi, e, gap = correr_una(ruta, mapa, args.n_boot, rng)
            por_k.setdefault(k, []).append((est, e, gap))
            print(f"{k:>4} {sub:>4} | " + "  ".join(f"{v:>4.0%}" for v in est) + f" | {e:.3f} | {gap:+.3f}")
            resumen[f"k{k}_s{sub}"] = {"cobertura": COBERTURAS, "recall": est, "ic_bajo": lo.tolist(),
                                       "ic_alto": hi.tolist(), "ece": e, "sobreconfianza": gap}
    print(f"\nResumen por k (media entre subconjuntos). Objetivo: recall >= {args.objetivo:.0%}")
    for k, v in sorted(por_k.items()):
        m = np.mean([x[0] for x in v], axis=0)
        ok_cob = [c for c, r in zip(COBERTURAS, m) if r >= args.objetivo]
        txt = f"cobertura maxima con el objetivo: {max(ok_cob):.0%}" if ok_cob else "no lo alcanza ni con 50% de cobertura"
        print(f"  k={k:<3} sin abstencion {m[0]:.1%} -> con 80% de cobertura {m[2]:.1%} | {txt}")
    with open("abstencion_sitio_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print("\nGuardado abstencion_sitio_resumen.json. Analisis EXPLORATORIO: el umbral real se fija con validacion.")
    print("Interpretacion: ECE alto o sobreconfianza positiva = el modelo se cree mas seguro de lo que acierta.")


if __name__ == "__main__":
    main()
