"""
curva_sitio.py
CURVA DE ADAPTACION POR SITIO: cuantos pacientes de un hospital nuevo (Noor) hacen falta en el
entrenamiento para que el clasificador funcione en OTROS pacientes de ese hospital.

Usa tu entrenar_v2.py y entrenar_multifuente.py SIN modificarlos. Solo cambia, en memoria, que
pacientes de Noor entran a entrenar:
  - Los pacientes de PRUEBA de Noor son siempre los mismos (el 30% de dividir_noor, semilla 42).
  - De los pacientes de entrenamiento de Noor (60%) entran solo k, en orden anidado
    (los 5 estan dentro de los 10, los 10 dentro de los 20...) e intercalando CNV, DRUSEN y NORMAL.
  - Noor NO se usa para validar/parar el entrenamiento en ningun k (val = solo fuentes internas).
  - k = 0 equivale a "hospital nuevo" (ningun paciente de Noor), pero evaluado en los mismos pacientes.
Receta de entrenamiento: igual que v2_todo (--descongelar todo --noor mixto, sampler celda).

Uso (cmd, carpeta Descargas):
  py -3.12 curva_sitio.py contar
  py -3.12 curva_sitio.py correr --ks 0 5 10 20 40 --subs 1 --seed 1
  py -3.12 curva_sitio.py analizar --ks 0 5 10 20 40 --subs 1 --seed 1 --referencia v2_todo_seed1 --umbral 0.80
Se puede interrumpir y repetir el mismo comando: lo terminado se salta. Registro: curva_consola.txt
"""
import argparse
import csv
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

RES = Path("resultados")
INFO = Path("curva_sitio")
LOG = Path("curva_consola.txt")
CLASES3 = ("CNV", "DRUSEN", "NORMAL")
IDX_FALSO = {n: i for i, n in enumerate(["AMD", "CNV", "DME", "DRUSEN", "ERM", "NORMAL", "RVO"])}


def orden_anidado(train_pac, carpeta, sub):
    """Orden fijo de los pacientes de entrenamiento: tres listas (una por clase), cada una barajada
    con semilla propia del subconjunto, intercaladas. Los primeros k pacientes forman el conjunto de k."""
    listas = []
    for j, c in enumerate(CLASES3):
        ps = sorted(p for p in train_pac if carpeta[p] == c)
        random.Random(1000 * sub + j).shuffle(ps)
        listas.append(ps)
    orden = []
    for i in range(max(len(x) for x in listas)):
        for x in listas:
            if i < len(x):
                orden.append(x[i])
    return orden


def instalar_parche(k, sub):
    import entrenar_multifuente as mf
    original = mf.dividir_noor

    def nuevo(items, pacientes, carpeta, semilla=42):
        partes = original(items, pacientes, carpeta, semilla)
        pac_de = {it[0]: p for it, p in zip(items, pacientes)}
        train_pac = sorted({pac_de[it[0]] for it in partes["train"]})
        orden = orden_anidado(train_pac, carpeta, sub)
        if k > len(orden):
            raise SystemExit(f"ERROR: k={k} pero solo hay {len(orden)} pacientes de Noor en entrenamiento.")
        elegidos = set(orden[:k])
        test_map = {it[0]: pac_de[it[0]] for it in partes["test"]}
        INFO.mkdir(exist_ok=True)
        with open(INFO / f"k{k}_s{sub}.json", "w", encoding="utf-8") as f:
            json.dump({"k": k, "sub": sub, "pacientes_train": sorted(elegidos),
                       "test_paciente_de_ruta": test_map}, f, ensure_ascii=False)
        tr = [it for it in partes["train"] if pac_de[it[0]] in elegidos]
        print(f"[curva] k={k} sub={sub}: {len(elegidos)} pacientes de Noor / {len(tr)} imagenes en train; "
              f"Noor en val: 0; pacientes de prueba: {len(set(test_map.values()))} ({len(partes['test'])} imagenes)")
        return {"train": tr, "val": [], "test": partes["test"]}

    mf.dividir_noor = nuevo


def una(args):
    instalar_parche(args.k, args.sub)
    import entrenar_v2
    sys.argv = ["entrenar_v2.py", "--nombre", f"curva_k{args.k}_s{args.sub}", "--descongelar", "todo",
                "--noor", "mixto", "--seed", str(args.seed)]
    if args.workers is not None:
        sys.argv += ["--workers", str(args.workers)]
    entrenar_v2.main()


def contar(args):
    import entrenar_multifuente as mf
    items, pac, car = mf.items_noor(IDX_FALSO)
    partes = mf.dividir_noor(items, pac, car)
    pac_de = {it[0]: p for it, p in zip(items, pac)}
    imgs = Counter(pac)
    print(f"Noor: {len(items)} imagenes, {len(set(pac))} pacientes")
    for nombre in ("train", "val", "test"):
        ps = sorted({pac_de[it[0]] for it in partes[nombre]})
        por_clase = Counter(car[p] for p in ps)
        print(f"  {nombre:<5}: {len(ps)} pacientes, {len(partes[nombre])} imagenes | pacientes por clase "
              + ", ".join(f"{c} {por_clase.get(c, 0)}" for c in CLASES3))
    train_pac = sorted({pac_de[it[0]] for it in partes["train"]})
    orden = orden_anidado(train_pac, car, 1)
    print(f"\nMaximo posible de k: {len(orden)}. Composicion del subconjunto 1:")
    for k in args.ks:
        if k > len(orden):
            print(f"  k={k}: NO alcanza")
            continue
        el = orden[:k]
        print(f"  k={k:<3} CNV {sum(car[p] == 'CNV' for p in el)}, DRUSEN {sum(car[p] == 'DRUSEN' for p in el)}, "
              f"NORMAL {sum(car[p] == 'NORMAL' for p in el)} | imagenes {sum(imgs[p] for p in el)}")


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
    for sub in args.subs:
        for k in args.ks:
            if k == 0 and sub != args.subs[0]:
                continue                      # k=0 no depende del subconjunto
            run = RES / f"v2_curva_k{k}_s{sub}_seed{args.seed}"
            if (run / "resumen.json").exists():
                print(f"k={k} sub={sub}: ya entrenado, se salta.")
                continue
            if run.exists() and any(run.iterdir()):
                sys.exit(f"ERROR: {run} existe pero esta incompleta. Renombrala (no la borres) y repite.")
            cmd = [sys.executable, __file__, "_una", "--k", str(k), "--sub", str(sub), "--seed", str(args.seed)]
            if args.workers is not None:
                cmd += ["--workers", str(args.workers)]
            ejecutar(cmd)
    print("\nLISTO lo pedido. Siguiente: py -3.12 curva_sitio.py analizar ...")


def leer_pred(ruta_csv, mapa):
    """-> {paciente: {clase: [aciertos, total]}} solo para NORMAL/DRUSEN/CNV reales."""
    out = defaultdict(lambda: {c: [0, 0] for c in CLASES3})
    with open(ruta_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["real"] not in CLASES3:
                continue
            p = mapa[r["ruta"]]
            out[p][r["real"]][1] += 1
            out[p][r["real"]][0] += int(r["predicha"] == r["real"])
    return out


def recall_bal(tabla, pacientes):
    rs = []
    for c in CLASES3:
        a = sum(tabla[p][c][0] for p in pacientes)
        t = sum(tabla[p][c][1] for p in pacientes)
        if t:
            rs.append(a / t)
    return float(np.mean(rs))


def con_ic(tabla, n_boot, rng):
    pacs = sorted(tabla)
    est = recall_bal(tabla, pacs)
    bs = []
    for _ in range(n_boot):
        j = rng.integers(0, len(pacs), len(pacs))
        bs.append(recall_bal(tabla, [pacs[i] for i in j]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi


def analizar(args):
    rng = np.random.default_rng(1)
    semillas = args.seeds if args.seeds else [args.seed]
    ruta0 = INFO / f"k0_s{args.subs[0]}.json"
    if not ruta0.exists():
        sys.exit(f"ERROR: falta {ruta0}; corre primero k=0.")
    mapa = json.load(open(ruta0, encoding="utf-8"))["test_paciente_de_ruta"]
    print(f"Pacientes de prueba (siempre los mismos): {len(set(mapa.values()))} | semillas de entrenamiento: {semillas}\n")
    print("   k | pac. Noor | subconjunto | semilla | recall balanceado | IC95% por paciente")
    resumen, por_k, por_k_seed = {}, defaultdict(list), defaultdict(list)
    for k in args.ks:
        for sub in args.subs:
            if k == 0 and sub != args.subs[0]:
                continue
            for sd in semillas:
                csv_p = RES / f"v2_curva_k{k}_s{sub}_seed{sd}" / "predicciones_noor.csv"
                if not csv_p.exists():
                    print(f"{k:>4} | sin resultados para sub {sub}, semilla {sd}")
                    continue
                est, lo, hi = con_ic(leer_pred(csv_p, mapa), args.n_boot, rng)
                por_k[k].append(est)
                por_k_seed[(k, sd)].append(est)
                print(f"{k:>4} | {k:>9} | {sub:>11} | {sd:>7} | {est:>16.1%} | [{lo:.1%} ; {hi:.1%}]")
                resumen[f"k{k}_s{sub}_seed{sd}"] = {"recall_balanceado": est, "ic95": [lo, hi]}
    if args.referencia:
        csv_p = RES / args.referencia / "predicciones_noor.csv"
        if csv_p.exists():
            est, lo, hi = con_ic(leer_pred(csv_p, mapa), args.n_boot, rng)
            print(f" ref | todos(60%) | {args.referencia}: {est:.1%} [{lo:.1%} ; {hi:.1%}]  "
                  f"(OJO: v2_todo uso ademas Noor en validacion)")
        else:
            print(f"(no encontre {csv_p})")
    medias = {k: float(np.mean(v)) for k, v in por_k.items()}
    print("\nMedia por k (entre subconjuntos y semillas):", {k: f"{v:.1%}" for k, v in medias.items()})
    if len(semillas) > 1:
        print("\nMedia por k y por semilla (entre subconjuntos):")
        for k in sorted(set(k for k, _ in por_k_seed)):
            print(f"  k={k:<3}", "  ".join(f"semilla {sd}: {np.mean(por_k_seed[(k, sd)]):.1%}"
                                          for sd in semillas if (k, sd) in por_k_seed))
        difs = []
        for k in sorted(set(k for k, _ in por_k_seed)):
            vals = [np.mean(por_k_seed[(k, sd)]) for sd in semillas if (k, sd) in por_k_seed]
            if len(vals) > 1:
                difs.append(max(vals) - min(vals))
        if difs:
            print(f"Mayor diferencia entre semillas en la media de un k: {max(difs):.1%} puntos.")
    if args.umbral is not None:
        ok = [k for k in sorted(medias) if medias[k] >= args.umbral]
        print(f"\nUmbral del protocolo: {args.umbral:.0%}. "
              + (f"Primer k que lo alcanza (media): {ok[0]}." if ok else "Ningun k lo alcanza."))
    with open("curva_sitio_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print("\nGuardado curva_sitio_resumen.json. Todo analisis extra despues de ver esto se anota como EXPLORATORIO.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("contar")
    c.add_argument("--ks", type=int, nargs="+", default=[0, 5, 10, 20, 40])
    r = sub.add_parser("correr")
    r.add_argument("--ks", type=int, nargs="+", default=[0, 5, 10, 20, 40])
    r.add_argument("--subs", type=int, nargs="+", default=[1])
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--workers", type=int, default=None)
    a = sub.add_parser("analizar")
    a.add_argument("--ks", type=int, nargs="+", default=[0, 5, 10, 20, 40])
    a.add_argument("--subs", type=int, nargs="+", default=[1])
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--seeds", type=int, nargs="+", default=None, help="varias semillas de entrenamiento (reemplaza a --seed)")
    a.add_argument("--referencia", default=None)
    a.add_argument("--umbral", type=float, default=None)
    a.add_argument("--n_boot", type=int, default=5000)
    u = sub.add_parser("_una")
    u.add_argument("--k", type=int, required=True)
    u.add_argument("--sub", type=int, required=True)
    u.add_argument("--seed", type=int, default=1)
    u.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    {"contar": contar, "correr": correr, "analizar": analizar, "_una": una}[args.cmd](args)


if __name__ == "__main__":
    main()
