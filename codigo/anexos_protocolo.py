"""
anexos_protocolo.py
Llena los ANEXOS 1 y 2 del protocolo (ficha de metricas por clase y matriz de confusion 7x7) a partir de
resultados\\<modelo>\\predicciones_test.csv (test interno de Kermany + OCTDL). No usa GPU ni entrena nada.

Uso (cmd, carpeta Descargas):
  py -3.12 anexos_protocolo.py
  py -3.12 anexos_protocolo.py --modelo v2_todo_seed2
Salida: pantalla + anexo1_metricas.csv + anexo2_matriz.csv (para pegar en Word/Excel)

Definiciones (una clase contra todas las demas, para cada clase):
  Exactitud = (VP + VN) / total | Precision = VP / (VP + FP) | Sensibilidad = VP / (VP + FN)
  Especificidad = VN / (VN + FP) | F1 = 2 * precision * sensibilidad / (precision + sensibilidad)
  Promedio macro = media simple de las 7 clases. Global = exactitud global (aciertos / total);
  en precision, sensibilidad, especificidad y F1 el 'Global' es el promedio ponderado por el numero de imagenes de cada clase.
Aclara en el texto del anexo cual modelo usaste y que el test interno viene de la particion de prueba de Kermany y OCTDL.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

ORDEN = ["NORMAL", "CNV", "DME", "DRUSEN", "AMD", "RVO", "ERM"]
ETIQ = {"NORMAL": "Normal", "CNV": "Neovascularizacion coroidea (CNV)", "DME": "Edema macular diabetico (DME)",
        "DRUSEN": "Drusas", "AMD": "Degeneracion macular asociada a la edad (AMD)",
        "RVO": "Oclusion de vena retinal (RVO)", "ERM": "Membrana epirretiniana (ERM)"}


def div(a, b):
    return a / b if b else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="v2_todo_seed1")
    ap.add_argument("--resultados", default="resultados")
    args = ap.parse_args()

    ruta = Path(args.resultados) / args.modelo / "predicciones_test.csv"
    if not ruta.exists():
        raise SystemExit(f"ERROR: no existe {ruta}")
    conteo = Counter()
    with open(ruta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            conteo[(r["clase_real"].upper(), r["clase_predicha"].upper())] += 1
    clases = [c for c in ORDEN if any(k[0] == c or k[1] == c for k in conteo)]
    faltan = {k[0] for k in conteo} | {k[1] for k in conteo}
    extra = sorted(faltan - set(ORDEN))
    if extra:
        print(f"AVISO: clases fuera del orden esperado, se agregan al final: {extra}")
        clases += extra
    total = sum(conteo.values())

    filas, soportes = [], {}
    for c in clases:
        vp = conteo[(c, c)]
        fn = sum(conteo[(c, p)] for p in clases if p != c)
        fp = sum(conteo[(t, c)] for t in clases if t != c)
        vn = total - vp - fn - fp
        prec, sens, espec = div(vp, vp + fp), div(vp, vp + fn), div(vn, vn + fp)
        f1 = div(2 * prec * sens, prec + sens) if prec == prec and sens == sens else float("nan")
        filas.append([c, div(vp + vn, total), prec, sens, espec, f1])
        soportes[c] = vp + fn

    def prom(idx, pesos=None):
        vals = [(f[idx], (pesos[f[0]] if pesos else 1)) for f in filas if f[idx] == f[idx]]
        return sum(v * w for v, w in vals) / sum(w for _, w in vals)

    exact_global = sum(conteo[(c, c)] for c in clases) / total
    macro = ["Promedio macro"] + [prom(i) for i in range(1, 6)]
    glob = ["Global", exact_global] + [prom(i, soportes) for i in range(2, 6)]

    print(f"Modelo: {args.modelo} | imagenes de prueba: {total}\n")
    print("ANEXO 1 - Ficha de registro de resultados del modelo")
    print(f"{'Categoria':<48} {'Exactitud':>10} {'Precision':>10} {'Sensibil.':>10} {'Especif.':>10} {'F1':>8} {'n':>6}")
    for f in filas:
        print(f"{ETIQ.get(f[0], f[0]):<48} " + " ".join(f"{v:>10.3f}" for v in f[1:5]) + f" {f[5]:>8.3f} {soportes[f[0]]:>6}")
    print(f"{'Promedio macro':<48} " + " ".join(f"{v:>10.3f}" for v in macro[1:5]) + f" {macro[5]:>8.3f}")
    print(f"{'Global (ver definiciones)':<48} " + " ".join(f"{v:>10.3f}" for v in glob[1:5]) + f" {glob[5]:>8.3f}")

    print("\nANEXO 2 - Matriz de confusion (filas: real; columnas: predicho)")
    print(f"{'Real \\ Predicho':<16}" + "".join(f"{c:>9}" for c in clases))
    for t in clases:
        print(f"{t:<16}" + "".join(f"{conteo[(t, p)]:>9}" for p in clases))

    with open("anexo1_metricas.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["categoria", "exactitud", "precision", "sensibilidad", "especificidad", "f1", "n_imagenes"])
        for f in filas:
            w.writerow([ETIQ.get(f[0], f[0])] + [f"{v:.4f}" for v in f[1:]] + [soportes[f[0]]])
        w.writerow(["Promedio macro"] + [f"{v:.4f}" for v in macro[1:]] + [""])
        w.writerow(["Global"] + [f"{v:.4f}" for v in glob[1:]] + [total])
    with open("anexo2_matriz.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["real\\predicho"] + clases)
        for t in clases:
            w.writerow([t] + [conteo[(t, p)] for p in clases])
    print("\nGuardados anexo1_metricas.csv y anexo2_matriz.csv")


if __name__ == "__main__":
    main()
