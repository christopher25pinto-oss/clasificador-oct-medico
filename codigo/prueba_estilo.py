"""
prueba_estilo.py
Prueba DIRECTA de dependencia de la fuente: cambia SOLO el estilo global de la imagen (frecuencias bajas,
tecnica FDA) y mira si el diagnostico del modelo cambia. Si el modelo mira la lesion, el estilo no deberia moverlo.

Dos bloques (usa solo el test interno; los estilos de referencia salen de imagenes de TRAIN):
  A) Imagenes de Kermany (CNV, DRUSEN, DME, NORMAL) con estilo OCTDL.
     Pregunta: ¿empiezan a salir como AMD/ERM/RVO (clases que solo existen en OCTDL)?
  B) Imagenes de OCTDL con AMD/ERM/RVO con estilo Kermany.
     Pregunta: ¿se cae el acierto o pasan a CNV/DRUSEN (clases que solo existen en Kermany)?
Cada bloque trae su CONTROL: mismo procedimiento pero con una referencia de la MISMA fuente. Eso mide cuanto
mueve la prediccion el procedimiento por si solo. Lo que importa es la diferencia entre la fila de estilo
cambiado y la fila de control.

Como leerlo:
  - Si el estilo cambiado mueve MUCHO mas que el control -> el modelo usa el estilo (evidencia fuerte de atajo).
  - Si no mueve mas que el control -> NO descarta el atajo: FDA solo cambia la apariencia global de bajas
    frecuencias, no el ruido (speckle) ni la resolucion de cada escaner. Es evidencia de un solo sentido.

Uso (carpeta Descargas, junto a los otros scripts):
  py -3.12 prueba_estilo.py v2_todo_seed1
  py -3.12 prueba_estilo.py v2_control_seed1 --beta 0.1
Guarda resultados\\<modelo>\\prueba_estilo.csv
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

import entrenar_modelo_oct_pytorch as base
import entrenar_multifuente as mf


class EstiloDS(Dataset):
    """Como el dataset de evaluacion, pero con el estilo de una imagen de referencia (si hay pool)."""

    def __init__(self, items, pool, beta, semilla):
        self.items, self.beta = items, beta
        rng = random.Random(semilla)
        self.refs = [rng.choice(pool) if pool else None for _ in items]      # una referencia fija por imagen
        self.redim = T.Resize((mf.IMG, mf.IMG))
        self.norm = T.Normalize(base.NORM_MEAN, base.NORM_STD)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ruta, y, _ = self.items[i]
        t = TF.to_tensor(self.redim(mf.cargar(ruta)))
        if self.refs[i] is not None:
            t2 = TF.to_tensor(self.redim(mf.cargar(self.refs[i])))
            t = mf.fda(t, t2, self.beta)
        return self.norm(t), y


def correr(model, items, pool, beta, semilla, device, workers):
    dl = DataLoader(EstiloDS(items, pool, beta, semilla), batch_size=64, shuffle=False, num_workers=workers)
    y, p, _, _ = base.predecir(model, dl, device)
    return y, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo", help="nombre de la carpeta en resultados, ej. v2_todo_seed1")
    ap.add_argument("--beta", type=float, default=0.05, help="tamano de la ventana de frecuencias bajas")
    ap.add_argument("--n_ref", type=int, default=300, help="imagenes de referencia de estilo por fuente")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dsf = base.DIR_ORIGINAL
    nombres = datasets.ImageFolder(f"{dsf}/train").classes
    idx = {n: i for i, n in enumerate(nombres)}
    solo_octdl = [idx[c] for c in mf.SOLO_OCTDL if c in idx]
    solo_kermany = [idx[c] for c in ("CNV", "DRUSEN") if c in idx]

    ruta_modelo = Path(base.DIR_RESULTADOS) / args.modelo / "mejor_modelo.pt"
    model = mf.construir_modelo(len(nombres), device)
    model.load_state_dict(torch.load(ruta_modelo, map_location=device))
    model.eval()

    tr = mf.items_base(f"{dsf}/train", nombres)
    te = mf.items_base(f"{dsf}/test", nombres)
    rng = random.Random(args.seed)
    pool = {}
    for fuente in ("Kermany", "OCTDL"):
        rutas = [r for r, _, f in tr if f == fuente]
        pool[fuente] = rng.sample(rutas, min(args.n_ref, len(rutas)))
    test_k = [it for it in te if it[2] == "Kermany"]
    test_o = [it for it in te if it[2] == "OCTDL" and nombres[it[1]] in mf.SOLO_OCTDL]
    print(f"Modelo: {args.modelo} | beta {args.beta} | Kermany test n={len(test_k)} | "
          f"OCTDL AMD/ERM/RVO test n={len(test_o)}")

    filas_csv = []

    def bloque(titulo, items, condiciones, destino, etiqueta_destino):
        print(f"\n{titulo}")
        base_pred = None
        for nombre, ref in condiciones:
            y, p = correr(model, items, pool[ref] if ref else None, args.beta, args.seed, device, args.workers)
            if base_pred is None:
                base_pred = p
            camb = float((p != base_pred).mean())
            acierto = float((y == p).mean())
            a_dest = float(np.isin(p, destino).mean())
            print(f"  {nombre:<26} acierto {acierto:6.1%} | enviadas a {etiqueta_destino} {a_dest:6.1%} | "
                  f"predicciones cambiadas {camb:6.1%}")
            for c in sorted(set(y.tolist())):
                m = y == c
                filas_csv.append([titulo.split(":")[0], nombre, nombres[c], int(m.sum()),
                                  f"{(p[m] == c).mean():.4f}", f"{np.isin(p[m], solo_octdl).mean():.4f}",
                                  f"{np.isin(p[m], solo_kermany).mean():.4f}", f"{(p[m] != base_pred[m]).mean():.4f}"])

    bloque("A) Imagenes de Kermany", test_k,
           [("sin cambio", None), ("control: estilo Kermany", "Kermany"), ("estilo OCTDL", "OCTDL")],
           solo_octdl, "AMD/ERM/RVO")
    bloque("B) Imagenes OCTDL con AMD/ERM/RVO", test_o,
           [("sin cambio", None), ("control: estilo OCTDL", "OCTDL"), ("estilo Kermany", "Kermany")],
           solo_kermany, "CNV/DRUSEN")

    print("\nLectura: compara la fila 'estilo ...' con la fila 'control'. Solo cuenta lo que supere al control.")
    print("Si no supera al control, NO queda descartado el atajo (FDA no cambia ruido ni resolucion).")

    salida = Path(base.DIR_RESULTADOS) / args.modelo / "prueba_estilo.csv"
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bloque", "condicion", "clase_real", "n", "acierto", "a_AMD_ERM_RVO", "a_CNV_DRUSEN",
                    "cambiadas_vs_sin_cambio"])
        w.writerows(filas_csv)
    print(f"Detalle por clase en: {salida}")


if __name__ == "__main__":
    main()
