"""
prueba_asimetria.py
Repite la prueba de tu manuscrito: para las clases que existen en las DOS fuentes (NORMAL y DME),
mira a dónde van los errores según la fuente de la imagen (Kermany u OCTDL).

Si el modelo se apoyaba en la fuente, los errores de imágenes de Kermany NUNCA van a las clases
que solo existen en OCTDL (AMD, ERM, RVO), y los errores de imágenes de OCTDL van SOLO a esas.
Si el modelo ya no depende de la fuente, esa asimetría debería desaparecer.

Usa dataset_final\\test (la misma de siempre). Ojo: OCTDL solo tiene 45 normales y 20 DME en test,
así que los números de OCTDL son pocos; interprétalos con cuidado.

Guárdalo en la misma carpeta que entrenar_multifuente.py (Descargas).

Uso (cmd):
    cd C:\\Users\\USER\\Descargas
    py -3.12 prueba_asimetria.py exp7_seed2
    py -3.12 prueba_asimetria.py multi_mixto_sin_fda_seed1
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import entrenar_modelo_oct_pytorch as base
import entrenar_multifuente as mf

RESULTADOS = Path(r"C:\Users\USER\Descargas\resultados")
SOLO_OCTDL = {"AMD", "ERM", "RVO"}
SOLO_KERMANY = {"CNV", "DRUSEN"}


def main():
    corrida = sys.argv[1]
    nombres = json.load(open(RESULTADOS / corrida / "config.json", encoding="utf-8"))["clases"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = mf.construir_modelo(len(nombres), device)
    model.load_state_dict(torch.load(RESULTADOS / corrida / "mejor_modelo.pt", map_location=device))

    items = mf.items_base(f"{base.DIR_ORIGINAL}/test", nombres)
    fuentes = np.array([f for _, _, f in items])
    dl = DataLoader(mf.MultiDS(items, False), batch_size=64, num_workers=2, worker_init_fn=base.worker_init)
    ys, ps, _, _ = base.predecir(model, dl, device, None, None)

    print(f"Modelo: {corrida} | imágenes de test: {len(ys)}")
    for clase in ("NORMAL", "DME"):
        c = nombres.index(clase)
        for fuente in ("Kermany", "OCTDL"):
            m = (ys == c) & (fuentes[: len(ys)] == fuente)
            n = int(m.sum())
            if n == 0:
                continue
            pred = [nombres[p] for p in ps[m]]
            err = [p for p in pred if p != clase]
            a_octdl = sum(p in SOLO_OCTDL for p in err)
            a_kermany = sum(p in SOLO_KERMANY for p in err)
            otros = len(err) - a_octdl - a_kermany
            print(f"{clase:<6} {fuente:<8} n={n:<5} recall {1 - len(err) / n:6.1%} | errores {len(err):<4} -> "
                  f"solo-OCTDL (AMD/ERM/RVO): {a_octdl} | solo-Kermany (CNV/DRUSEN): {a_kermany} | otros: {otros}")
    print("\nLectura: si los errores de Kermany nunca van a solo-OCTDL y los de OCTDL van todos ahí,"
          "\nel atajo de fuente sigue presente. Pocos errores de OCTDL = conclusión débil.")


if __name__ == "__main__":
    main()
