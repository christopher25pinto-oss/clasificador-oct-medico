"""
analizar_cv_aroi.py
Junta los 5 folds de la validacion cruzada en AROI y compara la etapa 2 contra el modelo base
en los MISMOS pacientes y cortes. IC95% remuestreando PACIENTES (los 23 juntos, fuera de muestra).

Uso (cmd, carpeta Descargas):
  py -3.12 analizar_cv_aroi.py --ramas todo --semillas 1
  py -3.12 analizar_cv_aroi.py --ramas todo layer4 --semillas 1 2 3 --min_dif 5

Base: rama todo -> v2_todo_seed<s> ; rama layer4 -> v2_control_seed<s>.
Los modelos base ya se evaluaron en TODO AROI (nunca vieron AROI): aqui solo se toman los cortes
de cada paciente; no hace falta reentrenarlos ni volver a correr nada.
Si tu prueba base quedo en otra carpeta (resultados\\<modelo>\\aroi_<etiqueta>), usa --carpeta_base aroi_<etiqueta>.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

RES = Path("resultados")
BASE_DE = {"todo": "v2_todo", "layer4": "v2_control"}


def leer(ruta):
    if not Path(ruta).exists():
        raise SystemExit(f"ERROR: no existe {ruta}")
    with open(ruta, newline="", encoding="utf-8") as f:
        return {(r["paciente"], r["archivo"]): r for r in csv.DictReader(f)}


def flt(x):
    return float(x) if x not in ("", None) else np.nan


def boot_media(pacs, vals, n_boot, rng):
    """Remuestreo de pacientes. vals: dict paciente -> array de diferencias por corte."""
    ids = list(vals)
    suma = np.array([np.nansum(vals[p]) for p in ids])
    cuenta = np.array([np.sum(~np.isnan(vals[p])) for p in ids])
    est = suma.sum() / cuenta.sum()
    bs = []
    for _ in range(n_boot):
        j = rng.integers(0, len(ids), len(ids))
        bs.append(suma[j].sum() / max(1, cuenta[j].sum()))
    return est, np.percentile(bs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ramas", nargs="+", choices=list(BASE_DE), default=["todo"])
    ap.add_argument("--semillas", type=int, nargs="+", default=[1])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--prefijo", default="cv")
    ap.add_argument("--carpeta_base", default="aroi")
    ap.add_argument("--min_dif", type=float, default=None, help="diferencia minima de interes (puntos porcentuales) fijada en el protocolo")
    ap.add_argument("--n_boot", type=int, default=5000)
    args = ap.parse_args()
    rng = np.random.default_rng(1)

    resumen = {}
    for rama in args.ramas:
        cv = {}      # (paciente, archivo) -> lista por semilla
        base = {}
        for s in args.semillas:
            for k in args.folds:
                ruta = RES / f"v2_{args.prefijo}{k}_etapa2_{rama}_seed{s}" / "aroi_cv" / "aroi_por_imagen.csv"
                for key, r in leer(ruta).items():
                    cv.setdefault(key, {})[s] = r
            for key, r in leer(RES / f"{BASE_DE[rama]}_seed{s}" / args.carpeta_base / "aroi_por_imagen.csv").items():
                base.setdefault(key, {})[s] = r
        faltan = [k for k in cv if k not in base]
        if faltan:
            raise SystemExit(f"ERROR: {len(faltan)} cortes de la CV no estan en la prueba base (ej. {faltan[0]}).")
        incompletos = [k for k, v in cv.items() if len(v) < len(args.semillas)]
        if incompletos:
            raise SystemExit(f"ERROR: {len(incompletos)} cortes no tienen todas las semillas (faltan folds por correr).")
        distintos = [k for k in cv if any(int(r["con_lesion"]) != int(base[k][s_]["con_lesion"])
                                          for s_, r in cv[k].items())]
        if distintos:
            raise SystemExit(f"ERROR: {len(distintos)} cortes tienen distinta marca de lesion entre la CV y la base "
                             f"(ej. {distintos[0]}). Revisa que ambas pruebas usaron el mismo umbral --min_frac.")
        llaves = sorted(cv)
        pacs = sorted({p for p, _ in llaves})
        lesion = [k for k in llaves if int(next(iter(cv[k].values()))["con_lesion"]) == 1]
        print(f"\n=== Rama {rama}: {len(llaves)} cortes, {len(pacs)} pacientes, {len(lesion)} cortes con lesion, "
              f"semillas {args.semillas} (base: {BASE_DE[rama]}) ===")

        def medida(fuente, key, campo):
            v = [flt(fuente[key][s][campo]) for s in args.semillas]
            return float(np.nanmean(v))

        def pred_en(fuente, key, clases):
            return float(np.mean([fuente[key][s]["prediccion"] in clases for s in args.semillas]))

        medidas = {
            "PUNTO MAXIMO en la lesion (%)  [PRINCIPAL]": ("punto_en_lesion", 100.0, None),
            "Enriquecimiento Grad-CAM (media)": ("enriquecimiento", 1.0, None),
            "Clasificado CNV o AMD (%)": (None, 100.0, {"CNV", "AMD"}),
            "Clasificado CNV (%)": (None, 100.0, {"CNV"}),
        }
        resumen[rama] = {}
        for nombre, (campo, esc, clases) in medidas.items():
            d_pac = {}
            m_cv, m_base = [], []
            for p in pacs:
                difs = []
                for key in lesion:
                    if key[0] != p:
                        continue
                    if campo:
                        a, b = medida(cv, key, campo), medida(base, key, campo)
                    else:
                        a, b = pred_en(cv, key, clases), pred_en(base, key, clases)
                    difs.append((a - b) * esc)
                    m_cv.append(a * esc)
                    m_base.append(b * esc)
                if difs:
                    d_pac[p] = np.array(difs)
            est, ic = boot_media(pacs, d_pac, args.n_boot, rng)
            mejoran = sum(1 for v in d_pac.values() if np.nanmean(v) > 0)
            print(f"\n{nombre}\n   etapa 2: {np.nanmean(m_cv):7.2f} | base: {np.nanmean(m_base):7.2f} | "
                  f"diferencia {est:+.2f}  IC95% por paciente [{ic[0]:+.2f} ; {ic[1]:+.2f}] | "
                  f"pacientes que mejoran: {mejoran} de {len(d_pac)}")
            resumen[rama][nombre] = {"dif": est, "ic95": ic.tolist(), "pacientes_que_mejoran": mejoran, "n_pacientes": len(d_pac)}
            if campo == "punto_en_lesion":
                if ic[0] > 0:
                    veredicto = "el IC95% excluye 0 a favor de la etapa 2"
                    if args.min_dif is not None:
                        veredicto += (" y la diferencia supera el minimo fijado" if est >= args.min_dif
                                      else " pero la diferencia NO alcanza el minimo fijado")
                else:
                    veredicto = "el IC95% incluye 0: resultado NO CONCLUYENTE (se reporta igual)"
                print(f"   >> Regla del protocolo (medida principal): {veredicto}.")
    with open("cv_aroi_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print("\nGuardado cv_aroi_resumen.json. Todo lo que agregues despues de ver esto se anota como EXPLORATORIO.")


if __name__ == "__main__":
    main()
