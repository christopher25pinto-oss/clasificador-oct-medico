"""
umbral_validacion.py
Fija el umbral de abstencion ("no estoy seguro, revisar") con DATOS DE VALIDACION y lo prueba en los
pacientes de PRUEBA. Los 44 pacientes de validacion de Noor NO se usaron en la curva (ni para entrenar ni
para parar el entrenamiento), asi que son datos limpios para elegir el umbral.

Paso 1 (usa la GPU, unos minutos por modelo): predice en los pacientes de validacion de Noor con cada
modelo de la curva y guarda resultados\\<modelo>\\predicciones_noor_val.csv
  py -3.12 umbral_validacion.py predecir --ks 0 5 10 20 40 80 --subs 1 2 3 --seed 1

Paso 2 (sin GPU): elige el umbral en validacion y lo aplica en prueba
  py -3.12 umbral_validacion.py analizar --ks 0 5 10 20 40 80 --subs 1 2 3 --seed 1 --objetivo 0.90

Regla para elegir el umbral (se fija en validacion, nunca en prueba):
  el umbral MAS BAJO (maxima cobertura) con el que el recall balanceado de las imagenes contestadas en
  validacion sea >= objetivo, exigiendo al menos --min_clase imagenes contestadas por clase.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

RES = Path("resultados")
INFO = Path("curva_sitio")
CLASES3 = ("CNV", "DRUSEN", "NORMAL")


# ---------------------------------------------------------------- paso 1
def predecir(args):
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets

    import entrenar_modelo_oct_pytorch as base
    import entrenar_multifuente as mf
    from entrenar_v2 import construir_modelo

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nombres = datasets.ImageFolder(f"{base.DIR_ORIGINAL}/train").classes
    idx = {n: i for i, n in enumerate(nombres)}
    n_items, n_pac, n_car = mf.items_noor(idx)
    partes = mf.dividir_noor(n_items, n_pac, n_car)          # division original (semilla 42), sin parche
    items_val = partes["val"]
    pac_de = {it[0]: p for it, p in zip(n_items, n_pac)}
    pac_val = {pac_de[it[0]] for it in items_val}
    print(f"Validacion de Noor: {len(items_val)} imagenes, {len(pac_val)} pacientes")
    dl = DataLoader(mf.MultiDS(items_val, False), batch_size=64, num_workers=0)

    for k in args.ks:
        for sub in args.subs:
            if k == 0 and sub != args.subs[0]:
                continue
            run = RES / f"v2_curva_k{k}_s{sub}_seed{args.seed}"
            salida = run / "predicciones_noor_val.csv"
            if salida.exists():
                print(f"{run.name}: ya hecho, se salta.")
                continue
            if not (run / "mejor_modelo.pt").exists():
                print(f"{run.name}: falta mejor_modelo.pt, se salta.")
                continue
            model = construir_modelo(len(nombres), device, "aleatorio", "todo", None)
            model.load_state_dict(torch.load(run / "mejor_modelo.pt", map_location=device))
            ys, ps, conf, _ = base.predecir(model, dl, device, None, None)
            with open(salida, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["ruta", "real", "predicha", "confianza"])
                for (r, y, _), p, c in zip(items_val, ps, conf):
                    w.writerow([r, nombres[y], nombres[p], f"{c:.4f}"])
            print(f"{run.name}: guardado {salida.name} ({len(ys)} imagenes)")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


# ---------------------------------------------------------------- paso 2
def leer(ruta_csv, mapa=None):
    pac, cls, ok, conf = [], [], [], []
    with open(ruta_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["real"] not in CLASES3:
                continue
            pac.append(mapa[r["ruta"]] if mapa else "")
            cls.append(CLASES3.index(r["real"]))
            ok.append(int(r["predicha"] == r["real"]))
            conf.append(float(r["confianza"]))
    return np.array(pac), np.array(cls), np.array(ok), np.array(conf)


def exposicion_val(ruta_csv, entrenan):
    """Rutas de validacion de Noor cuyo casi-duplicado esta entre los pacientes que entrenaron en esa corrida."""
    expuestas = set()
    with open(ruta_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["fuente_eval"] == "Noor" and r["particion_eval"] == "val" and r["fuente_train"] == "Noor"
                    and r["paciente_train"] in entrenan):
                expuestas.add(r["ruta_eval"])
    return expuestas


def leer_sin(ruta_csv, excluir):
    cls, ok, conf = [], [], []
    with open(ruta_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["real"] not in CLASES3 or r["ruta"] in excluir:
                continue
            cls.append(CLASES3.index(r["real"]))
            ok.append(int(r["predicha"] == r["real"]))
            conf.append(float(r["confianza"]))
    return np.array(cls), np.array(ok), np.array(conf)


def recall_acept(cls, ok, conf, t, min_clase=1):
    sel = conf >= t
    rs = []
    for c in range(3):
        m = sel & (cls == c)
        if m.sum() < min_clase:
            return np.nan
        rs.append(ok[m].mean())
    return float(np.mean(rs))


def elegir_umbral(cls, ok, conf, objetivo, min_clase):
    for t in np.unique(conf):                              # de menor a mayor: primero la mayor cobertura
        r = recall_acept(cls, ok, conf, t, min_clase)
        if not np.isnan(r) and r >= objetivo:
            return float(t)
    return None


def analizar(args):
    rng = np.random.default_rng(1)
    mapa = json.load(open(INFO / f"k0_s{args.subs[0]}.json", encoding="utf-8"))["test_paciente_de_ruta"]
    print(f"Objetivo (fijado en validacion): recall balanceado >= {args.objetivo:.0%}, "
          f"min {args.min_clase} imagenes contestadas por clase\n")
    print("   k sub | umbral | VALIDACION cobertura recall | PRUEBA cobertura  recall  [IC95% recall]  | sin abstencion")
    resumen = {}
    for k in args.ks:
        for sub in args.subs:
            if k == 0 and sub != args.subs[0]:
                continue
            run = RES / f"v2_curva_k{k}_s{sub}_seed{args.seed}"
            pv, pt = run / "predicciones_noor_val.csv", run / "predicciones_noor.csv"
            if not pv.exists() or not pt.exists():
                continue
            if args.excluir_csv:
                entrenan = set(json.load(open(INFO / f"k{k}_s{sub}.json", encoding="utf-8"))["pacientes_train"])
                excluir = exposicion_val(args.excluir_csv, entrenan)
                cv, okv, fv = leer_sin(pv, excluir)
                nota = f" [val sin {len(excluir)} expuestas]" if excluir else ""
            else:
                _, cv, okv, fv = leer(pv)
                nota = ""
            pac, ct, okt, ft = leer(pt, mapa)
            sin = recall_acept(ct, okt, ft, -1.0)
            t = elegir_umbral(cv, okv, fv, args.objetivo, args.min_clase)
            if t is None:
                print(f"{k:>4} {sub:>3} |   --   | no hay umbral que alcance el objetivo en validacion"
                      f"{'':<30}| {sin:.1%}")
                resumen[f"k{k}_s{sub}"] = {"umbral": None, "sin_abstencion": sin}
                continue
            cov_v, rec_v = float((fv >= t).mean()), recall_acept(cv, okv, fv, t)
            cov_t, rec_t = float((ft >= t).mean()), recall_acept(ct, okt, ft, t)
            ids = sorted(set(pac))
            por = {p: np.where(pac == p)[0] for p in ids}
            bs = []
            for _ in range(args.n_boot):
                j = rng.integers(0, len(ids), len(ids))
                ix = np.concatenate([por[ids[i]] for i in j])
                bs.append(recall_acept(ct[ix], okt[ix], ft[ix], t))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            print(f"{k:>4} {sub:>3} | {t:.3f}  |        {cov_v:>8.0%} {rec_v:>7.1%} |       {cov_t:>8.0%} {rec_t:>7.1%} "
                  f"[{lo:.1%} ; {hi:.1%}] | {sin:.1%}{nota}")
            resumen[f"k{k}_s{sub}"] = {"umbral": t, "cobertura_val": cov_v, "recall_val": rec_v,
                                       "cobertura_prueba": cov_t, "recall_prueba": rec_t,
                                       "ic95_prueba": [lo, hi], "sin_abstencion": sin}
    nombre_json = "umbral_validacion_sensibilidad.json" if args.excluir_csv else "umbral_validacion_resumen.json"
    with open(nombre_json, "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado {nombre_json}" + (" (analisis de SENSIBILIDAD; el resultado pre-especificado queda en umbral_validacion_resumen.json)." if args.excluir_csv else "."))
    print("Lectura: lo que importa es la columna PRUEBA (pacientes que no se usaron para elegir el umbral).")
    print("Si recall en PRUEBA queda por debajo del objetivo, el umbral elegido en validacion no se sostuvo.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nombre in ("predecir", "analizar"):
        p = sub.add_parser(nombre)
        p.add_argument("--ks", type=int, nargs="+", default=[0, 5, 10, 20, 40, 80])
        p.add_argument("--subs", type=int, nargs="+", default=[1])
        p.add_argument("--seed", type=int, default=1)
        if nombre == "analizar":
            p.add_argument("--objetivo", type=float, default=0.90)
            p.add_argument("--min_clase", type=int, default=30)
            p.add_argument("--n_boot", type=int, default=1000)
            p.add_argument("--excluir_csv", default=None,
                           help="auditoria_casi_duplicados.csv: SENSIBILIDAD, quita de la validacion las imagenes expuestas a duplicados")
    args = ap.parse_args()
    (predecir if args.cmd == "predecir" else analizar)(args)


if __name__ == "__main__":
    main()
