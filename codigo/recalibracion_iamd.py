"""
recalibracion_iamd.py   (EXPLORATORIO, sin GPU)
Pregunta: la mejora al agregar pacientes de iAMD al entrenamiento, se parece a la que se logra SOLO ajustando el
punto de corte con esos mismos pacientes, sin reentrenar nada?

Compara, en los 96 pacientes de prueba de iAMD y para cada k (5, 10, 20, 40):
  (a) regla por defecto de los modelos k = 0 (prediccion AMD o DRUSEN contra NORMAL; lo de curva_iamd.py)
  (b) recalibracion: con los k pacientes de entrenamiento de cada subconjunto (los mismos de curva_iamd.py), se elige el
      umbral t sobre p(AMD o DRUSEN) que maximiza el recall balanceado por imagen en ESOS k pacientes; luego una imagen
      se clasifica AMD si p >= t. Los modelos son los k = 0 (no se reentrena nada).
  (c) reentrenado con los k pacientes (los modelos de curva_iamd.py)
IMPORTANTE (regla BINARIA): para que (a), (b) y (c) sean comparables, aqui las tres usan la misma regla: una imagen de AMD acierta si
se clasifica como AMD (AMD o DRUSEN); una imagen de CONTROL acierta si NO se clasifica como AMD. La regla oficial de la curva
(CONTROL acierta solo si predice NORMAL) es mas estricta; sus numeros se muestran aparte como (c oficial).
Regla de eleccion del umbral (fijala antes de correr): malla de 0.01 a 0.99; si hay empate, promedio de los empatados.
Diferencias con intervalos por paciente (remuestreo pareado de los 96 pacientes de prueba).

Uso (cmd, carpeta Descargas, con curva_iamd.py en la misma carpeta):
  py -3.12 recalibracion_iamd.py
  py -3.12 recalibracion_iamd.py --base v2_curva_k0_s1_seed1 v2_curva_k0_s1_seed2 --ks 5 10 20 40
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

import curva_iamd as ci

RES = ci.RES
AMD_OK = ci.AMD_OK
MALLA = np.round(np.linspace(0.01, 0.99, 99), 2)


def leer_todo(ruta):
    pac, es_amd, p, argmax_amd = [], [], [], []
    with open(ruta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pac.append(r["paciente"])
            es_amd.append(r["real"] == "AMD")
            p.append(float(r["p_amd_o_drusen"]))
            argmax_amd.append(r["predicha"] in AMD_OK)
    return dict(pac=np.array(pac), es_amd=np.array(es_amd), p=np.array(p), argmax=np.array(argmax_amd))


def elegir_umbral(p, es_amd):
    mejor, ts = -1.0, []
    for t in MALLA:
        pos = p >= t
        sens = pos[es_amd].mean() if es_amd.any() else 0.0
        espec = (~pos[~es_amd]).mean() if (~es_amd).any() else 0.0
        b = (sens + espec) / 2
        if b > mejor + 1e-12:
            mejor, ts = b, [t]
        elif abs(b - mejor) <= 1e-12:
            ts.append(t)
    return float(np.mean(ts))


def ok_por_paciente(d, ids, t=None):
    ok = np.zeros(len(ids))
    n = np.zeros(len(ids))
    pos_idx = {p: i for i, p in enumerate(ids)}
    for pac, a, p, am in zip(d["pac"], d["es_amd"], d["p"], d["argmax"]):
        i = pos_idx.get(pac)
        if i is None:
            continue
        pos = am if t is None else (p >= t)
        ok[i] += int(pos if a else (not pos))
        n[i] += 1
    return ok, n


def leer_run_binario(ruta, ids):
    ok, n = defaultdict(int), defaultdict(int)
    with open(ruta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pac = r["paciente"]
            amd_pred = r["predicha"] in AMD_OK
            ok[pac] += int(amd_pred if r["real"] == "AMD" else (not amd_pred))
            n[pac] += 1
    return np.array([ok[p] for p in ids], float)


def bal(es_amd, ok, n, idx):
    a = es_amd[idx]
    sens = ok[idx][a].sum() / max(1.0, n[idx][a].sum())
    espec = ok[idx][~a].sum() / max(1.0, n[idx][~a].sum())
    return (sens + espec) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", default=ci.BASE0)
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--subs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n_boot", type=int, default=3000)
    args = ap.parse_args()
    rng = np.random.default_rng(1)

    por_pac, grupo = ci.datos()
    test = set(json.load(open(ci.INFO / "split.json", encoding="utf-8"))["test"])
    ids = sorted(test)
    es_amd = np.array([grupo[p] == "AMD" for p in ids])
    todos = np.arange(len(ids))
    bases = {m: leer_todo(RES / m / "predicciones_iamd.csv") for m in args.base if (RES / m / "predicciones_iamd.csv").exists()}
    if not bases:
        raise SystemExit("ERROR: faltan las predicciones de los modelos base (evaluar_iamd.py predecir).")

    oks = [ok_por_paciente(d, ids, None) for d in bases.values()]
    ok_a, n_a = np.mean([o[0] for o in oks], axis=0), oks[0][1]
    b_a = bal(es_amd, ok_a, n_a, todos)
    print(f"Prueba: {len(ids)} pacientes ({int(es_amd.sum())} AMD, {int((~es_amd).sum())} CONTROL). Modelos base (sin iAMD): {list(bases)}")
    ok_of = np.mean([ci.leer_run(RES / m / "predicciones_iamd.csv", test)[0] for m in bases], axis=0)
    print(f"(a) Regla por defecto, k = 0: recall balanceado {b_a:.1%} con la regla binaria "
          f"({bal(es_amd, ok_of, n_a, todos):.1%} con la regla oficial, que exige NORMAL en los controles)\n")
    print("   k | (b) umbral recalibrado [min-max de t] | (c) reentrenado (regla binaria) | (c) regla oficial | b - a [IC95%] | c - b [IC95%]")
    resumen = {}
    for k in args.ks:
        oks_b, ts = [], []
        for d in bases.values():
            for sub in args.subs:
                sel = set(ci.elegidos(k, sub))
                m = np.isin(d["pac"], list(sel))
                t = elegir_umbral(d["p"][m], d["es_amd"][m])
                ts.append(t)
                oks_b.append(ok_por_paciente(d, ids, t)[0])
        ok_b = np.mean(oks_b, axis=0)
        runs, runs_of = [], []
        for sub in args.subs:
            ruta = RES / f"v2_iamd_k{k}_s{sub}_seed{args.seed}" / "predicciones_iamd_test.csv"
            if ruta.exists():
                runs.append(leer_run_binario(ruta, ids))
                runs_of.append(ci.leer_run(ruta, test)[0])
        ok_c = np.mean(runs, axis=0) if runs else None
        b_c_of = bal(es_amd, np.mean(runs_of, axis=0), n_a, todos) if runs_of else float("nan")
        b_b = bal(es_amd, ok_b, n_a, todos)
        b_c = bal(es_amd, ok_c, n_a, todos) if ok_c is not None else float("nan")
        d_ba, d_cb = [], []
        for _ in range(args.n_boot):
            j = rng.integers(0, len(ids), len(ids))
            d_ba.append(bal(es_amd, ok_b, n_a, j) - bal(es_amd, ok_a, n_a, j))
            if ok_c is not None:
                d_cb.append(bal(es_amd, ok_c, n_a, j) - bal(es_amd, ok_b, n_a, j))
        lo1, hi1 = np.percentile(d_ba, [2.5, 97.5])
        txt_c = f"{b_c:>13.1%} | {b_c_of:>14.1%}"
        if d_cb:
            lo2, hi2 = np.percentile(d_cb, [2.5, 97.5])
            txt2 = f"{(b_c - b_b) * 100:+.1f} [{lo2 * 100:+.1f} ; {hi2 * 100:+.1f}]"
        else:
            txt2 = "(sin corridas)"
        print(f"{k:>4} | {b_b:>9.1%}  [{min(ts):.2f}-{max(ts):.2f}, media {np.mean(ts):.2f}]   | {txt_c} | "
              f"{(b_b - b_a) * 100:+.1f} [{lo1 * 100:+.1f} ; {hi1 * 100:+.1f}] | {txt2}")
        resumen[f"k{k}"] = dict(recalibrado=b_b, reentrenado=b_c, base=b_a, t_media=float(np.mean(ts)),
                                t_min=float(min(ts)), t_max=float(max(ts)))
    with open("recalibracion_iamd_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print("\nEXPLORATORIO. Lectura: si (b) ya recupera buena parte de la mejora de (c), una parte de la adaptacion es ajustar")
    print("el punto de corte. Si t cambia mucho entre subconjuntos con k pequeno, ese ajuste es inestable con pocos pacientes.")
    print("Guardado recalibracion_iamd_resumen.json.")


if __name__ == "__main__":
    main()
