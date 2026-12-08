"""
evaluar_iamd.py
Evalua en Duke iAMD (AMD intermedia contra control) los modelos que YA entrenaste (curva de Noor y referencia).
Ninguno de esos modelos vio imagenes de iAMD. Reglas fijadas antes de ver resultados:
  * Acierto en AMD intermedia: prediccion AMD o DRUSEN. Acierto en CONTROL: prediccion NORMAL. Todo lo demas es error.
  * Medida principal: recall balanceado (promedio de sensibilidad AMD y especificidad CONTROL), IC95% remuestreando pacientes.

Paso 1 (GPU; las imagenes se leen una sola vez por tanda de modelos; unos 10 a 20 min en total):
  py -3.12 evaluar_iamd.py predecir
Paso 2 (sin GPU):
  py -3.12 evaluar_iamd.py analizar
Opciones: --modelos NOMBRE1 NOMBRE2 ... (por defecto: todos los v2_curva_k*_s*_seed* con mejor_modelo.pt y v2_todo_seed1),
          --tanda N (modelos por pasada, por defecto 8).
Las imagenes de iAMD no se redistribuyen y solo se usan para investigacion (condiciones de Duke).
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path("resultados")
MANIFIESTO = Path("datasets_raw") / "duke_iamd_png" / "iamd_manifiesto.csv"
AMD_OK = ("AMD", "DRUSEN")


def descubrir():
    nombres = sorted(p.parent.name for p in RES.glob("v2_curva_k*_s*_seed*/mejor_modelo.pt"))
    if (RES / "v2_todo_seed1" / "mejor_modelo.pt").exists():
        nombres.append("v2_todo_seed1")
    return nombres


def predecir(args):
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets

    import entrenar_modelo_oct_pytorch as base
    import entrenar_multifuente as mf
    from entrenar_v2 import construir_modelo

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nombres_cl = datasets.ImageFolder(f"{base.DIR_ORIGINAL}/train").classes
    idx = {n: i for i, n in enumerate(nombres_cl)}
    filas = list(csv.DictReader(open(MANIFIESTO, newline="", encoding="utf-8")))
    items = [(f["ruta"], idx["AMD"] if f["grupo"] == "AMD" else idx["NORMAL"], "iAMD") for f in filas]
    print(f"iAMD: {len(items)} imagenes, {len({f['paciente'] for f in filas})} pacientes")
    i_amd, i_dru, i_nor = idx["AMD"], idx["DRUSEN"], idx["NORMAL"]

    modelos = args.modelos or descubrir()
    pendientes = [m for m in modelos if args.rehacer or not (RES / m / "predicciones_iamd.csv").exists()]
    print(f"Modelos: {len(modelos)} ({len(pendientes)} pendientes)")
    for ini in range(0, len(pendientes), args.tanda):
        grupo = pendientes[ini:ini + args.tanda]
        redes = []
        for m in grupo:
            net = construir_modelo(len(nombres_cl), device, "aleatorio", "todo", None)
            net.load_state_dict(torch.load(RES / m / "mejor_modelo.pt", map_location=device))
            net.eval()
            redes.append(net)
        dl = DataLoader(mf.MultiDS(items, False), batch_size=64, num_workers=0, shuffle=False)
        acum = [dict(pred=[], conf=[], pad=[], pnor=[]) for _ in grupo]
        with torch.no_grad():
            for n, (x, _) in enumerate(dl):
                x = x.to(device, non_blocking=True)
                for net, a in zip(redes, acum):
                    p = torch.softmax(net(x), dim=1)
                    conf, pred = p.max(1)
                    a["pred"] += pred.cpu().tolist()
                    a["conf"] += conf.cpu().tolist()
                    a["pad"] += (p[:, i_amd] + p[:, i_dru]).cpu().tolist()
                    a["pnor"] += p[:, i_nor].cpu().tolist()
                if (n + 1) % 40 == 0:
                    print(f"  tanda {ini // args.tanda + 1}: {(n + 1) * 64}/{len(items)} imagenes")
        for m, a in zip(grupo, acum):
            with open(RES / m / "predicciones_iamd.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["ruta", "paciente", "real", "predicha", "confianza", "p_amd_o_drusen", "p_normal"])
                for fila, pr, c, pa, pn in zip(filas, a["pred"], a["conf"], a["pad"], a["pnor"]):
                    w.writerow([fila["ruta"], fila["paciente"], fila["grupo"], nombres_cl[pr],
                                f"{c:.4f}", f"{pa:.4f}", f"{pn:.4f}"])
            print(f"{m}: guardado predicciones_iamd.csv")
        del redes
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("\nSiguiente: py -3.12 evaluar_iamd.py analizar")


def contar_por_paciente(ruta_csv):
    pac = {}
    with open(ruta_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ok = (r["predicha"] in AMD_OK) if r["real"] == "AMD" else (r["predicha"] == "NORMAL")
            d = pac.setdefault(r["paciente"], [r["real"], 0, 0])
            d[1] += int(ok)
            d[2] += 1
    ids = sorted(pac)
    return (np.array([pac[i][0] == "AMD" for i in ids]), np.array([pac[i][1] for i in ids]),
            np.array([pac[i][2] for i in ids]))


def metricas(es_amd, ok, n, idx):
    a, o, t = es_amd[idx], ok[idx], n[idx]
    sens = o[a].sum() / max(1, t[a].sum())
    espec = o[~a].sum() / max(1, t[~a].sum())
    return sens, espec, (sens + espec) / 2


def analizar(args):
    rng = np.random.default_rng(1)
    modelos = args.modelos or descubrir()
    print("modelo                          | sensibilidad AMD | especificidad CONTROL | recall balanceado [IC95% por paciente]")
    filas_k = defaultdict(list)
    resumen = {}
    for m in modelos:
        ruta = RES / m / "predicciones_iamd.csv"
        if not ruta.exists():
            continue
        es_amd, ok, n = contar_por_paciente(ruta)
        todos = np.arange(len(n))
        s, e, b = metricas(es_amd, ok, n, todos)
        bs = []
        for _ in range(args.n_boot):
            j = rng.integers(0, len(n), len(n))
            bs.append(metricas(es_amd, ok, n, j)[2])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{m:<31} | {s:>15.1%} | {e:>21.1%} | {b:>8.1%} [{lo:.1%} ; {hi:.1%}]")
        resumen[m] = dict(sensibilidad=s, especificidad=e, balanceado=b, ic95=[lo, hi],
                          pacientes_amd=int(es_amd.sum()), pacientes_control=int((~es_amd).sum()))
        mk = re.match(r"v2_curva_k(\d+)_", m)
        if mk:
            filas_k[int(mk.group(1))].append(b)
    if filas_k:
        print("\nMedia por k (pacientes de Noor en entrenamiento; ningun modelo vio iAMD):")
        for k in sorted(filas_k):
            v = filas_k[k]
            print(f"  k={k:<3} media {np.mean(v):.1%}  (min {min(v):.1%}, max {max(v):.1%}, n={len(v)})")
    import json
    with open("evaluar_iamd_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print("\nGuardado evaluar_iamd_resumen.json. Prueba a nivel de pacientes (iAMD: 269 AMD, 115 control).")
    print("Recuerda: solo distingue AMD intermedia de normal, con equipo Bioptigen; no dice nada de otras clases.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predecir")
    p.add_argument("--modelos", nargs="+", default=None)
    p.add_argument("--tanda", type=int, default=8)
    p.add_argument("--rehacer", action="store_true")
    a = sub.add_parser("analizar")
    a.add_argument("--modelos", nargs="+", default=None)
    a.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    (predecir if args.cmd == "predecir" else analizar)(args)


if __name__ == "__main__":
    main()
