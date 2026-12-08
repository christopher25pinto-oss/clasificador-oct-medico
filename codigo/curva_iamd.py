"""
curva_iamd.py
CURVA DE ADAPTACION POR SITIO EN DUKE iAMD (segundo sitio y otro equipo: Bioptigen).
Pregunta: cuantos pacientes de iAMD hacen falta en el entrenamiento para mejorar en OTROS pacientes de iAMD?

Usa entrenar_v2.py y entrenar_multifuente.py SIN modificarlos (solo cambia, en memoria, que se agregan al
entrenamiento las imagenes de k pacientes de iAMD, como una fuente mas). No usa Noor en estas corridas (--noor no).
Reglas fijadas antes de ver resultados:
  * Prueba fija: 25% de los pacientes de iAMD (estratificado por clase, semilla 42); siempre los mismos.
  * Entrenamiento: k = 5, 10, 20, 40 pacientes del resto; subconjuntos anidados y alternando AMD y CONTROL;
    3 subconjuntos por k; semilla de entrenamiento 1. k = 0 son tus modelos ya entrenados (curva de Noor con k=0).
  * Etiqueta de entrenamiento: pacientes AMD de iAMD entran como clase AMD; CONTROL como NORMAL.
  * Acierto: AMD si predice AMD o DRUSEN; CONTROL si predice NORMAL. Medida: recall balanceado, IC95% por paciente.
  * Criterio de exito: mejora de al menos 5 puntos porcentuales sobre k = 0 con k <= 40.
Uso (cmd, carpeta Descargas):
  py -3.12 curva_iamd.py contar
  py -3.12 curva_iamd.py correr --ks 5 10 20 40 --subs 1 2 3 --seed 1
  py -3.12 curva_iamd.py analizar --ks 5 10 20 40 --subs 1 2 3 --seed 1
  py -3.12 curva_iamd.py paciente            (EXPLORATORIO: analisis por paciente de los modelos cero-shot, sin GPU)
Se puede interrumpir y repetir: lo terminado se salta. Registro: curva_iamd_consola.txt
Condiciones de Duke: solo investigacion; no comercializar ni redistribuir las imagenes.
"""
import argparse
import csv
import json
import random
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

RES = Path("resultados")
INFO = Path("curva_iamd")
LOG = Path("curva_iamd_consola.txt")
MANIF = Path("datasets_raw") / "duke_iamd_png" / "iamd_manifiesto.csv"
AMD_OK = ("AMD", "DRUSEN")
BASE0 = ["v2_curva_k0_s1_seed1", "v2_curva_k0_s1_seed2"]


# ------------------------------------------------------------------ datos y division
def datos():
    por_pac, grupo = defaultdict(list), {}
    with open(MANIF, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            por_pac[r["paciente"]].append(r["ruta"])
            grupo[r["paciente"]] = r["grupo"]
    return por_pac, grupo


def dividir(grupo, frac=0.25, semilla=42):
    amd = sorted(p for p, g in grupo.items() if g == "AMD")
    ctl = sorted(p for p, g in grupo.items() if g == "CONTROL")
    rnd = random.Random(semilla)
    rnd.shuffle(amd)
    rnd.shuffle(ctl)
    ta, tc = round(frac * len(amd)), round(frac * len(ctl))
    return sorted(amd[:ta] + ctl[:tc]), sorted(amd[ta:]), sorted(ctl[tc:])


def orden(pool_amd, pool_ctl, sub):
    ra, rc = list(pool_amd), list(pool_ctl)
    random.Random(1000 * sub + 1).shuffle(ra)
    random.Random(1000 * sub + 2).shuffle(rc)
    out = []
    for i in range(max(len(ra), len(rc))):
        if i < len(ra):
            out.append(ra[i])
        if i < len(rc):
            out.append(rc[i])
    return out


def elegidos(k, sub):
    por_pac, grupo = datos()
    test, pa, pc = dividir(grupo)
    return orden(pa, pc, sub)[:k]


def guardar_split():
    por_pac, grupo = datos()
    test, pa, pc = dividir(grupo)
    INFO.mkdir(exist_ok=True)
    with open(INFO / "split.json", "w", encoding="utf-8") as f:
        json.dump({"test": test, "pool_amd": pa, "pool_control": pc}, f, ensure_ascii=False)
    return test


def contar(args):
    por_pac, grupo = datos()
    test, pa, pc = dividir(grupo)
    guardar_split()
    nt_a = sum(1 for p in test if grupo[p] == "AMD")
    print(f"iAMD: {len(grupo)} pacientes ({sum(g == 'AMD' for g in grupo.values())} AMD, "
          f"{sum(g == 'CONTROL' for g in grupo.values())} CONTROL), {sum(len(v) for v in por_pac.values())} imagenes")
    print(f"Prueba fija: {len(test)} pacientes ({nt_a} AMD, {len(test) - nt_a} CONTROL), "
          f"{sum(len(por_pac[p]) for p in test)} imagenes")
    print(f"Reserva para entrenar: {len(pa)} AMD + {len(pc)} CONTROL\n")
    for sub in args.subs:
        o = orden(pa, pc, sub)
        for k in args.ks:
            el = o[:k]
            print(f"sub {sub} k={k:<3}: {sum(grupo[p] == 'AMD' for p in el)} AMD + "
                  f"{sum(grupo[p] == 'CONTROL' for p in el)} CONTROL = {sum(len(por_pac[p]) for p in el)} imagenes")


# ------------------------------------------------------------------ entrenamiento (parche) y prediccion
def instalar_parche(k, sub):
    import entrenar_multifuente as mf
    por_pac, grupo = datos()
    sel = elegidos(k, sub)
    guardar_split()
    with open(INFO / f"k{k}_s{sub}.json", "w", encoding="utf-8") as f:
        json.dump({"k": k, "sub": sub, "pacientes_train": sel}, f, ensure_ascii=False)
    original = mf.items_octid

    def nuevo(idx):
        base_items = original(idx)
        extra = [(r, idx["AMD"] if grupo[p] == "AMD" else idx["NORMAL"], "iAMD") for p in sel for r in por_pac[p]]
        print(f"[curva_iamd] k={k} sub={sub}: +{len(extra)} imagenes de {len(sel)} pacientes de iAMD "
              f"({sum(grupo[p] == 'AMD' for p in sel)} AMD, {sum(grupo[p] == 'CONTROL' for p in sel)} CONTROL)")
        return base_items + extra

    mf.items_octid = nuevo


def predecir_run(nombre_run):
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets

    import entrenar_modelo_oct_pytorch as base
    import entrenar_multifuente as mf
    from entrenar_v2 import construir_modelo

    por_pac, grupo = datos()
    test = json.load(open(INFO / "split.json", encoding="utf-8"))["test"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nombres = datasets.ImageFolder(f"{base.DIR_ORIGINAL}/train").classes
    idx = {n: i for i, n in enumerate(nombres)}
    filas = [(r, p) for p in test for r in por_pac[p]]
    items = [(r, idx["AMD"] if grupo[p] == "AMD" else idx["NORMAL"], "iAMD") for r, p in filas]
    net = construir_modelo(len(nombres), device, "aleatorio", "todo", None)
    net.load_state_dict(torch.load(RES / nombre_run / "mejor_modelo.pt", map_location=device))
    net.eval()
    dl = DataLoader(mf.MultiDS(items, False), batch_size=64, num_workers=0, shuffle=False)
    pred, conf, pad, pnor = [], [], [], []
    with torch.no_grad():
        for x, _ in dl:
            p = torch.softmax(net(x.to(device)), dim=1)
            c, pr = p.max(1)
            pred += pr.cpu().tolist()
            conf += c.cpu().tolist()
            pad += (p[:, idx["AMD"]] + p[:, idx["DRUSEN"]]).cpu().tolist()
            pnor += p[:, idx["NORMAL"]].cpu().tolist()
    with open(RES / nombre_run / "predicciones_iamd_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ruta", "paciente", "real", "predicha", "confianza", "p_amd_o_drusen", "p_normal"])
        for (r, p), pr, c, a, n in zip(filas, pred, conf, pad, pnor):
            w.writerow([r, p, grupo[p], nombres[pr], f"{c:.4f}", f"{a:.4f}", f"{n:.4f}"])
    print(f"{nombre_run}: guardado predicciones_iamd_test.csv ({len(filas)} imagenes)")


def una(args):
    instalar_parche(args.k, args.sub)
    import entrenar_v2
    sys.argv = ["entrenar_v2.py", "--nombre", f"iamd_k{args.k}_s{args.sub}", "--descongelar", "todo",
                "--noor", "no", "--seed", str(args.seed)]
    if args.workers is not None:
        sys.argv += ["--workers", str(args.workers)]
    entrenar_v2.main()
    predecir_run(f"v2_iamd_k{args.k}_s{args.sub}_seed{args.seed}")


def pred(args):
    predecir_run(args.run)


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
    for s in ("entrenar_v2.py", "entrenar_multifuente.py"):
        if not Path(s).exists():
            sys.exit(f"ERROR: falta {s} en esta carpeta.")
    if not MANIF.exists():
        sys.exit(f"ERROR: falta {MANIF}. Corre antes convertir_iamd.py")
    guardar_split()
    for sub in args.subs:
        for k in args.ks:
            nombre = f"v2_iamd_k{k}_s{sub}_seed{args.seed}"
            run = RES / nombre
            tiene_pred = (run / "predicciones_iamd_test.csv").exists()
            if (run / "resumen.json").exists() and tiene_pred:
                print(f"{nombre}: ya hecho, se salta.")
                continue
            if (run / "resumen.json").exists() and not tiene_pred:
                ejecutar([sys.executable, __file__, "_pred", "--run", nombre])
                continue
            if run.exists() and any(run.iterdir()):
                sys.exit(f"ERROR: {run} existe pero esta incompleta. Renombrala (no la borres) y repite.")
            cmd = [sys.executable, __file__, "_una", "--k", str(k), "--sub", str(sub), "--seed", str(args.seed)]
            if args.workers is not None:
                cmd += ["--workers", str(args.workers)]
            ejecutar(cmd)
    print("\nLISTO lo pedido. Siguiente: py -3.12 curva_iamd.py analizar ...")


# ------------------------------------------------------------------ analisis (sin GPU)
def leer_run(ruta, pacientes):
    """-> arrays alineados a 'pacientes': ok (aciertos), n (imagenes), score (media de p_amd_o_drusen)."""
    ok, n, sc = defaultdict(int), defaultdict(int), defaultdict(float)
    with open(ruta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = r["paciente"]
            if p not in pacientes:
                continue
            acierto = (r["predicha"] in AMD_OK) if r["real"] == "AMD" else (r["predicha"] == "NORMAL")
            ok[p] += int(acierto)
            n[p] += 1
            sc[p] += float(r["p_amd_o_drusen"])
    ids = sorted(pacientes)
    return (np.array([ok[p] for p in ids], float), np.array([n[p] for p in ids], float),
            np.array([sc[p] / max(1, n[p]) for p in ids]))


def metricas(es_amd, ok, n, idx):
    a = es_amd[idx]
    sens = ok[idx][a].sum() / max(1.0, n[idx][a].sum())
    espec = ok[idx][~a].sum() / max(1.0, n[idx][~a].sum())
    return sens, espec, (sens + espec) / 2


def auc(es_amd, score, idx):
    from scipy.stats import rankdata
    y, s = es_amd[idx], score[idx]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def analizar(args):
    rng = np.random.default_rng(1)
    por_pac, grupo = datos()
    sp = json.load(open(INFO / "split.json", encoding="utf-8"))
    test = set(sp["test"])
    ids = sorted(test)
    es_amd = np.array([grupo[p] == "AMD" for p in ids])
    print(f"Prueba: {len(ids)} pacientes ({int(es_amd.sum())} AMD, {int((~es_amd).sum())} CONTROL)\n")

    grupos = {}
    base_runs = []
    for m in args.base:
        ruta = RES / m / "predicciones_iamd.csv"
        if ruta.exists():
            base_runs.append(leer_run(ruta, test))
    if not base_runs:
        sys.exit("ERROR: faltan las predicciones de los modelos k=0 (evaluar_iamd.py predecir).")
    grupos[0] = base_runs
    por_run = []
    for k in args.ks:
        runs = []
        for sub in args.subs:
            ruta = RES / f"v2_iamd_k{k}_s{sub}_seed{args.seed}" / "predicciones_iamd_test.csv"
            if ruta.exists():
                runs.append(leer_run(ruta, test))
                o, nn, sc = runs[-1]
                s_, e_, b_ = metricas(es_amd, o, nn, np.arange(len(ids)))
                por_run.append((k, sub, s_, e_, b_, auc(es_amd, sc, np.arange(len(ids)))))
        if runs:
            grupos[k] = runs

    print("Por modelo (prueba fija): k | sub | sensibilidad AMD | especificidad CONTROL | recall balanceado | AUROC por paciente (exploratorio)")
    for k, sub, s_, e_, b_, a_ in por_run:
        print(f"  {k:>3} | {sub} | {s_:>14.1%} | {e_:>20.1%} | {b_:>16.1%} | {a_:.3f}")

    def agrupar(runs):
        ok = np.mean([r[0] for r in runs], axis=0)
        nn = runs[0][1]
        sc = np.mean([r[2] for r in runs], axis=0)
        return ok, nn, sc

    ok0, n0, sc0 = agrupar(grupos[0])
    todos = np.arange(len(ids))
    print(f"\nk=0 (modelos sin iAMD, {len(grupos[0])} semillas): recall balanceado {metricas(es_amd, ok0, n0, todos)[2]:.1%}, "
          f"AUROC por paciente {auc(es_amd, sc0, todos):.3f}")
    print(f"\nPor k (media de los subconjuntos) frente a k=0. Criterio: diferencia >= {args.criterio:.0f} puntos con k <= 40")
    print("   k | subconj. | recall balanceado | diferencia contra k=0 [IC95% por paciente] | criterio | AUROC paciente")
    resumen = {}
    for k in sorted(grupos):
        if k == 0:
            continue
        okk, nk, sck = agrupar(grupos[k])
        b = metricas(es_amd, okk, nk, todos)[2]
        d = []
        for _ in range(args.n_boot):
            j = rng.integers(0, len(ids), len(ids))
            d.append(metricas(es_amd, okk, nk, j)[2] - metricas(es_amd, ok0, n0, j)[2])
        lo, hi = np.percentile(d, [2.5, 97.5])
        dif = (b - metricas(es_amd, ok0, n0, todos)[2]) * 100
        cumple = "SI" if (dif >= args.criterio and k <= 40) else "no"
        print(f"{k:>4} | {len(grupos[k]):>8} | {b:>16.1%} | {dif:>+8.1f} puntos [{lo * 100:+.1f} ; {hi * 100:+.1f}] | {cumple:>8} | {auc(es_amd, sck, todos):.3f}")
        resumen[f"k{k}"] = {"recall_balanceado": b, "dif_vs_k0_puntos": dif, "ic95_dif_puntos": [lo * 100, hi * 100],
                            "criterio_cumplido": cumple == "SI"}
    with open("curva_iamd_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print("\nGuardado curva_iamd_resumen.json. El AUROC por paciente es EXPLORATORIO. Todo analisis extra se anota como tal.")


def paciente(args):
    """EXPLORATORIO: discriminacion por paciente de los modelos cero-shot (sin iAMD en entrenamiento), los 384 pacientes."""
    rng = np.random.default_rng(1)
    por_pac, grupo = datos()
    todos_p = set(grupo)
    ids = sorted(todos_p)
    es_amd = np.array([grupo[p] == "AMD" for p in ids])
    modelos = args.modelos or sorted(p.parent.name for p in RES.glob("v2_curva_k*_s*_seed*/predicciones_iamd.csv"))
    print("EXPLORATORIO: AUROC por paciente (promedio de p(AMD o DRUSEN) de los 40 cortes), 384 pacientes, sin iAMD en entrenamiento")
    print("modelo                          | AUROC [IC95% por paciente]")
    por_k = defaultdict(list)
    todos = np.arange(len(ids))
    for m in modelos:
        ruta = RES / m / "predicciones_iamd.csv"
        if not ruta.exists():
            continue
        _, _, sc = leer_run(ruta, todos_p)
        a = auc(es_amd, sc, todos)
        bs = [auc(es_amd, sc, rng.integers(0, len(ids), len(ids))) for _ in range(args.n_boot)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        print(f"{m:<31} | {a:.3f} [{lo:.3f} ; {hi:.3f}]")
        mk = re.match(r"v2_curva_k(\d+)_", m)
        if mk:
            por_k[int(mk.group(1))].append(a)
    if por_k:
        print("\nMedia por k de Noor:", {k: round(float(np.mean(v)), 3) for k, v in sorted(por_k.items())})
    print("Lectura: un AUROC alto por paciente con un recall por imagen bajo indica que el modelo ordena bien a los pacientes "
          "pero su punto de corte no esta calibrado para este equipo.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("contar")
    c.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 40])
    c.add_argument("--subs", type=int, nargs="+", default=[1, 2, 3])
    r = sub.add_parser("correr")
    r.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 40])
    r.add_argument("--subs", type=int, nargs="+", default=[1, 2, 3])
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--workers", type=int, default=None)
    a = sub.add_parser("analizar")
    a.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 40])
    a.add_argument("--subs", type=int, nargs="+", default=[1, 2, 3])
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--base", nargs="+", default=BASE0)
    a.add_argument("--criterio", type=float, default=5.0)
    a.add_argument("--n_boot", type=int, default=3000)
    p = sub.add_parser("paciente")
    p.add_argument("--modelos", nargs="+", default=None)
    p.add_argument("--n_boot", type=int, default=1000)
    u = sub.add_parser("_una")
    u.add_argument("--k", type=int, required=True)
    u.add_argument("--sub", type=int, required=True)
    u.add_argument("--seed", type=int, default=1)
    u.add_argument("--workers", type=int, default=None)
    q = sub.add_parser("_pred")
    q.add_argument("--run", required=True)
    args = ap.parse_args()
    {"contar": contar, "correr": correr, "analizar": analizar, "paciente": paciente, "_una": una, "_pred": pred}[args.cmd](args)


if __name__ == "__main__":
    main()
