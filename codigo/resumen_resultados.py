"""
resumen_resultados.py
Junta en una sola tabla los resultados que ya estan en las carpetas de 'resultados' (no corre ningun modelo,
no necesita GPU) y calcula media y desviacion estandar por grupo de semillas. Pensado para armar las tablas
del manuscrito sin copiar numeros a mano.

Lee, por modelo:
  resultados\\<modelo>\\resumen.json                       -> F1 macro y exactitud del test interno, Noor balanceado
  resultados\\<modelo>\\aroi\\aroi_resumen.json            -> AROI completo (23 pacientes), umbral 0.2%
  resultados\\<modelo>\\aroi_test\\aroi_resumen.json       -> AROI solo test (7 pacientes)
Lo que no exista queda en blanco (los modelos de la etapa 2 solo tienen AROI test, a proposito).

Uso (carpeta Descargas):
  py -3.12 resumen_resultados.py
Crea tabla_resultados.csv (una fila por modelo) y tabla_grupos.csv (media y DE por grupo) y los muestra.
Con --modelos puedes pasar otra lista.
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

GRUPOS = {
    "exp7 (referencia previa)": ["exp7_seed2"],
    "control (layer4)": [f"v2_control_seed{s}" for s in (1, 2, 3)],
    "todo (toda la red)": [f"v2_todo_seed{s}" for s in (1, 2, 3)],
    "aleatorio (sin ImageNet)": ["v2_aleatorio_seed1"],
    "etapa2_todo": [f"v2_etapa2_todo_seed{s}" for s in (1, 2, 3)],
    "etapa2_layer4": [f"v2_etapa2_layer4_seed{s}" for s in (1, 2, 3)],
}
COLUMNAS = [
    ("f1_macro_interno", "F1 macro interno"),
    ("exactitud_interna", "Exactitud interna"),
    ("noor_balanceado", "Noor balanceado"),
    ("aroi_cnv", "AROI completo: CNV"),
    ("aroi_cnv_o_amd", "AROI completo: CNV o AMD"),
    ("aroi_enriq", "AROI completo: enriquecimiento"),
    ("aroi_punto", "AROI completo: punto max. en lesion"),
    ("test_cnv", "AROI test: CNV"),
    ("test_cnv_o_amd", "AROI test: CNV o AMD"),
    ("test_enriq", "AROI test: enriquecimiento"),
    ("test_punto", "AROI test: punto max. en lesion"),
]
PORCENTAJE = {"exactitud_interna", "noor_balanceado", "aroi_cnv", "aroi_cnv_o_amd", "aroi_punto",
              "test_cnv", "test_cnv_o_amd", "test_punto"}


def leer(ruta):
    try:
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def get(d, *claves):
    for c in claves:
        if not isinstance(d, dict) or c not in d:
            return None
        d = d[c]
    return d


def fila_modelo(base, modelo):
    r = leer(base / modelo / "resumen.json")
    a = leer(base / modelo / "aroi" / "aroi_resumen.json")
    t = leer(base / modelo / "aroi_test" / "aroi_resumen.json")
    return {
        "modelo": modelo,
        "f1_macro_interno": get(r, "test_interno", "macro_f1"),
        "exactitud_interna": get(r, "test_interno", "exactitud"),
        "noor_balanceado": get(r, "noor", "recall_balanceado"),
        "aroi_cnv": get(a, "principal_CNV", "valor"),
        "aroi_cnv_o_amd": get(a, "secundaria_CNV_o_AMD", "valor"),
        "aroi_enriq": get(a, "gradcam", "enriquecimiento_mediana"),
        "aroi_punto": get(a, "gradcam", "punto_en_lesion"),
        "test_cnv": get(t, "principal_CNV", "valor"),
        "test_cnv_o_amd": get(t, "secundaria_CNV_o_AMD", "valor"),
        "test_enriq": get(t, "gradcam", "enriquecimiento_mediana"),
        "test_punto": get(t, "gradcam", "punto_en_lesion"),
    }


def fmt(clave, v):
    if v is None:
        return ""
    return f"{v * 100:.1f}" if clave in PORCENTAJE else f"{v:.3f}" if clave == "f1_macro_interno" else f"{v:.2f}"


def media_de(valores):
    v = [x for x in valores if x is not None]
    if not v:
        return None, None, 0
    return st.mean(v), (st.stdev(v) if len(v) > 1 else None), len(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", default=r"C:\Users\USER\Descargas\resultados")
    ap.add_argument("--modelos", nargs="*", default=None)
    args = ap.parse_args()
    base = Path(args.resultados)

    grupos = GRUPOS if not args.modelos else {"seleccion": args.modelos}
    filas = {m: fila_modelo(base, m) for g in grupos.values() for m in g}

    with open("tabla_resultados.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["modelo"] + [n for _, n in COLUMNAS])
        for m, fila in filas.items():
            w.writerow([m] + [fmt(c, fila[c]) for c, _ in COLUMNAS])

    print("Valores en %, salvo F1 macro y enriquecimiento. Media (DE) sobre las semillas disponibles; n entre corchetes.\n")
    with open("tabla_grupos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["grupo", "n_semillas"] + [n for _, n in COLUMNAS])
        for g, modelos in grupos.items():
            celdas, n_max = [], 0
            for c, nombre in COLUMNAS:
                m, sd, n = media_de([filas[x][c] for x in modelos])
                n_max = max(n_max, n)
                if m is None:
                    celdas.append("")
                else:
                    texto = fmt(c, m) + (f" ({fmt(c, sd)})" if sd is not None else "")
                    celdas.append(texto)
            w.writerow([g, n_max] + celdas)
            print(f"{g}  [{n_max} modelo(s)]")
            for (c, nombre), celda in zip(COLUMNAS, celdas):
                if celda:
                    print(f"    {nombre:<38} {celda}")
            print()
    print("Creados: tabla_resultados.csv (por modelo) y tabla_grupos.csv (media y DE por grupo).")
    print("AROI completo y AROI test no son comparables entre si: usan distintos pacientes (23 contra 7).")


if __name__ == "__main__":
    main()
