"""
resumir_corridas.py
Lee todos los resultados\\<exp>_seed<n>\\resumen.json (ignora las corridas "_prueba") y muestra:
1) una tabla con cada corrida
2) media y desviacion estandar por experimento (cuando hay 2 o mas semillas)

Uso:  py -3.12 resumir_corridas.py
"""

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

RESULTADOS = Path(r"C:\Users\USER\Descargas\resultados")

corridas = []
for ruta in sorted(RESULTADOS.glob("*/resumen.json")):
    if ruta.parent.name.endswith("_prueba"):
        continue
    with open(ruta, encoding="utf-8") as f:
        d = json.load(f)
    por_clase = {c["clase"]: c for c in d["test"]["por_clase"]}
    corridas.append({
        "exp": d["experimento"], "seed": d["semilla"],
        "acc": d["test"]["exactitud"], "f1": d["test"]["macro_f1"],
        "rec": d["test"]["macro_recall"], "val_f1": d["f1_macro_val_mejor_epoca"],
        "n_test": d["test"]["n"], "epocas": d["epocas_corridas"], "mejor": d["mejor_epoca"],
        "min": d["segundos_totales"] / 60,
        **{f"f1_{c}": por_clase[c]["f1"] for c in por_clase},
        **{f"rec_{c}": por_clase[c]["recall"] for c in por_clase},
    })

if not corridas:
    raise SystemExit(f"No encontre ninguna corrida en {RESULTADOS}")

clases = [k[3:] for k in corridas[0] if k.startswith("f1_")]

print(f"Corridas encontradas: {len(corridas)}\n")
print("--- Por corrida (test) ---")
print(f"{'exp':<7}{'seed':>5}{'exact':>8}{'F1 macro':>10}{'F1 val':>8}" +
      "".join(f"{'F1 ' + c:>11}" for c in clases) + f"{'epocas':>8}{'mejor':>7}{'min':>6}")
for c in corridas:
    print(f"{c['exp']:<7}{c['seed']:>5}{c['acc']:>8.4f}{c['f1']:>10.3f}{c['val_f1']:>8.3f}" +
          "".join(f"{c['f1_' + k]:>11.3f}" for k in clases) +
          f"{c['epocas']:>8}{c['mejor']:>7}{c['min']:>6.0f}")

grupos = defaultdict(list)
for c in corridas:
    grupos[c["exp"]].append(c)

print("\n--- Media ± desviacion estandar por experimento (test) ---")
metricas = [("acc", "exactitud"), ("f1", "F1 macro"), ("rec", "recall macro")] + \
           [(f"f1_{k}", f"F1 {k}") for k in clases] + [(f"rec_{k}", f"recall {k}") for k in clases]
for exp, lista in sorted(grupos.items()):
    print(f"\n{exp}  (n corridas = {len(lista)}, semillas: {sorted(c['seed'] for c in lista)})")
    for clave, nombre in metricas:
        vals = [c[clave] for c in lista]
        if len(vals) > 1:
            texto = f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f}   (min {min(vals):.3f} - max {max(vals):.3f})"
        else:
            texto = f"{vals[0]:.3f}   (una sola corrida: sin desviacion)"
        print(f"  {nombre:<15}{texto}")


# ---------------------------------------------------------------- evaluacion diagnostica (evaluar_modelo.py)
eval_runs = defaultdict(list)
for ruta in sorted(RESULTADOS.glob("*/evaluacion_diagnostica.json")):
    nombre = ruta.parent.name
    if nombre.endswith("_prueba"):
        continue
    exp, _, seed = nombre.partition("_seed")
    with open(ruta, encoding="utf-8") as f:
        j = json.load(f)
    with open(ruta.parent / "evaluacion_diagnostica.csv", encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    eval_runs[exp].append({"seed": int(seed), "j": j, "filas": filas})


def mas_menos(vals):
    if len(vals) > 1:
        return f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f}"
    return f"{vals[0]:.3f} (1 corrida)"


if eval_runs:
    print("\n\n================ EVALUACION DIAGNOSTICA (evaluar_modelo.py) ================")
    for exp, lista in sorted(eval_runs.items()):
        print(f"\n{exp}  (semillas: {sorted(r['seed'] for r in lista)})")
        print("Todo el test, por corrida:")
        for r in sorted(lista, key=lambda x: x["seed"]):
            j = r["j"]
            print(f"  seed {r['seed']}: exactitud {j['exactitud'][0]:.4f} [{j['exactitud'][1]:.4f}-{j['exactitud'][2]:.4f}]"
                  f" | F1 macro {j['macro_f1'][0]:.3f} | sens. macro {j['macro_sensibilidad'][0]:.3f}"
                  f" | espec. macro {j['macro_especificidad'][0]:.3f} | AUC macro {j['macro_auc'][0]:.3f}")
        print("Todo el test, media ± desviacion entre semillas:")
        for clave, nombre in (("exactitud", "exactitud"), ("macro_f1", "F1 macro"),
                              ("macro_sensibilidad", "sensibilidad macro"),
                              ("macro_especificidad", "especificidad macro"), ("macro_auc", "AUC macro")):
            print(f"  {nombre:<22}{mas_menos([r['j'][clave][0] for r in lista])}")

        print("Por clase (todo el test), media ± desviacion entre semillas:")
        clases_ev = [fila["clase"] for fila in lista[0]["filas"]]
        print(f"  {'clase':<8}" + "".join(f"{m:>18}" for m in ("sens", "esp", "ppv", "npv", "auc", "f1")))
        for c in clases_ev:
            vals = {m: [float(next(fl for fl in r["filas"] if fl["clase"] == c)[m]) for r in lista]
                    for m in ("sens", "esp", "ppv", "npv", "auc", "f1")}
            print(f"  {c:<8}" + "".join(f"{mas_menos(vals[m]):>18}" for m in ("sens", "esp", "ppv", "npv", "auc", "f1")))

        for fuente in ("Kermany", "OCTDL"):
            sub = [r["j"]["por_fuente"][fuente] for r in lista if fuente in r["j"].get("por_fuente", {})]
            if sub:
                print(f"Solo imagenes de {fuente} (n={sub[0]['n']}), media ± desviacion entre semillas:")
                for clave, nombre in (("exactitud", "exactitud"), ("macro_f1", "F1 macro"), ("macro_auc", "AUC macro")):
                    print(f"  {nombre:<22}{mas_menos([s[clave][0] for s in sub])}")
