"""
grafica_curva.py
Figura de la curva de adaptacion por sitio, a partir de curva_sitio_resumen.json
(el que guarda: py -3.12 curva_sitio.py analizar ...). No entrena nada.

Uso (cmd, carpeta Descargas):
  py -3.12 grafica_curva.py
  py -3.12 grafica_curva.py --idioma es --referencia 90.1 --criterio 80
Si falta matplotlib:  py -3.12 -m pip install matplotlib

Muestra: cada subconjunto de pacientes como un punto con su IC95% (por paciente de prueba), la media por k
(linea), el criterio del protocolo y, opcionalmente, la referencia v2_todo. El eje x es ORDINAL (los k
estan equiespaciados), y el pie de figura debe decirlo.
"""
import argparse
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXTOS = {
    "en": {
        "x": "Noor patients included in training (k)",
        "y": "Balanced recall on held-out Noor patients (%)",
        "media": "Mean across patient subsets",
        "crit": "Pre-specified criterion",
        "ref": "Reference: all 264 training patients*",
        "sub": "Patient subset {}",
        "uno": "1 subset",
    },
    "es": {
        "x": "Pacientes de Noor en el entrenamiento (k)",
        "y": "Recall balanceado en pacientes de Noor reservados (%)",
        "media": "Media entre subconjuntos",
        "crit": "Criterio del protocolo",
        "ref": "Referencia: los 264 pacientes de train*",
        "sub": "Subconjunto {}",
        "uno": "1 subconjunto",
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resumen", default="curva_sitio_resumen.json")
    ap.add_argument("--salida", default="figura_curva_sitio.png")
    ap.add_argument("--idioma", choices=["en", "es"], default="en")
    ap.add_argument("--criterio", type=float, default=80.0)
    ap.add_argument("--referencia", type=float, default=None, help="recall de la referencia en %% (ej. 90.1)")
    args = ap.parse_args()
    T = TEXTOS[args.idioma]

    datos = {}
    for clave, v in json.load(open(args.resumen, encoding="utf-8")).items():
        m = re.fullmatch(r"k(\d+)_s(\d+)", clave)
        if m and "recall_balanceado" in v:
            datos[(int(m.group(1)), int(m.group(2)))] = v
    ks = sorted({k for k, _ in datos})
    pos = {k: i for i, k in enumerate(ks)}
    colores = {1: "#1f77b4", 2: "#d95f02", 3: "#1b9e77"}

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    por_k = {}
    for (k, s), v in sorted(datos.items()):
        y = v["recall_balanceado"] * 100
        lo, hi = v["ic95"][0] * 100, v["ic95"][1] * 100
        x = pos[k] + (s - 2) * 0.09 if k else pos[k]
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=5, capsize=2, lw=1,
                    color=colores.get(s, "gray"), alpha=0.9,
                    label=T["sub"].format(s) if k == 5 else None)
        por_k.setdefault(k, []).append(y)
    media = [np.mean(por_k[k]) for k in ks]
    ax.plot([pos[k] for k in ks], media, "-", color="black", lw=1.5, zorder=0, label=T["media"])
    ax.axhline(args.criterio, ls="--", color="gray", lw=1, label=f"{T['crit']} ({args.criterio:.0f}%)")
    if args.referencia is not None:
        ax.axhline(args.referencia, ls=":", color="firebrick", lw=1.2, label=f"{T['ref']} ({args.referencia:.1f}%)")
    for k in ks:
        if len(por_k[k]) == 1 and k != 0:
            ax.annotate(T["uno"], (pos[k], por_k[k][0]), textcoords="offset points", xytext=(0, -16),
                        ha="center", fontsize=7, color="dimgray")
    ax.set_xticks([pos[k] for k in ks])
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel(T["x"])
    ax.set_ylabel(T["y"])
    ax.set_ylim(40, 96)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(args.salida, dpi=300)
    print(f"Guardada {args.salida}")


if __name__ == "__main__":
    main()
