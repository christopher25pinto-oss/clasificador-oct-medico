"""
revision_segmentador.py
PASO 1: ¿el segmentador entrenado con AROI (escaner Cirrus) funciona en imagenes de OTRAS fuentes
(Kermany, OCTDL, OCTID, Noor)? Esto lo debe juzgar una persona con experiencia en OCT.

Que hace:
  1) Carga el segmentador completo (modelo_segmentacion.pt, de etapa1_segmentacion.py).
  2) Toma una muestra de imagenes: unas pocas por cada combinacion fuente x clase, mas algunas imagenes de AROI
     test como REFERENCIA (alli deberia funcionar; esas pacientes nunca se usaron para entrenar).
  3) Dibuja en cada imagen las lesiones que el programa detecta (quiste, SRF, PED) y arma un panel
     [original | original con marcas] con una leyenda de colores.
  4) Mezcla el orden y le pone nombres anonimos (R001, R002, ...): quien revisa NO sabe la fuente ni el diagnostico.
  5) Crea la hoja que se llena (hoja_revision.csv), un LEEME corto y un zip para enviar.
  6) Guarda la CLAVE (que es cada imagen) en un archivo APARTE que NO se debe enviar.

Uso (carpeta Descargas, junto a los otros scripts):
  py -3.12 revision_segmentador.py etapa1_aroi_seg_seed1
Opciones: --por_celda 3 (imagenes por fuente x clase)  --aroi_ref 8  --seed 1
Crea:  paquete_revision\\ (imagenes, hoja, LEEME)   paquete_revision.zip   clave_oculta_revision.csv (PRIVADO)
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion
from torchvision import datasets
from torchvision.models.segmentation import deeplabv3_resnet50

import entrenar_modelo_oct_pytorch as base
import entrenar_multifuente as mf
import prueba_aroi as pa

COLORES = {5: (230, 40, 40), 6: (255, 210, 0), 7: (40, 120, 255)}      # quiste, PED, SRF
LEYENDA = [(5, "quiste (liquido dentro de la retina)"), (7, "SRF (liquido subretiniano)"),
           (6, "PED (desprendimiento del epitelio pigmentario)")]
TAM_MODELO = 256                                  # el mismo tamano con que se entreno el segmentador


# ------------------------------------------------------------------ utilidades (sin torch)
def muestrear(items, nombres, k, rng):
    """items: (ruta, clase_idx, fuente). Hasta k por cada combinacion (fuente, clase)."""
    celdas = defaultdict(list)
    for ruta, y, fuente in items:
        celdas[(fuente, nombres[y])].append((ruta, y, fuente))
    elegidos = []
    for clave in sorted(celdas):
        lista = celdas[clave]
        elegidos += rng.sample(lista, min(k, len(lista)))
    return elegidos


def fuente_legible(f):
    return str(f)


def _fuente(tam=16):
    try:
        return ImageFont.load_default(size=tam)
    except TypeError:
        return ImageFont.load_default()


def dibujar_panel(im, mascara, etiqueta, max_lado=640):
    """im: PIL RGB. mascara: indices (h,w) en el espacio normalizado del modelo. Devuelve un PIL con
    [original | marcas] y una franja de leyenda. Solo se dibujan quiste, SRF y PED."""
    W, H = im.size
    esc = max_lado / max(W, H)
    w, h = max(1, round(W * esc)), max(1, round(H * esc))
    original = np.asarray(im.convert("RGB").resize((w, h), Image.BILINEAR)).astype(np.float32)
    m = np.asarray(Image.fromarray(mascara.astype(np.uint8)).resize((w, h), Image.NEAREST))
    sup = original.copy()
    for c, color in COLORES.items():
        region = m == c
        if region.any():
            sup[region] = 0.55 * sup[region] + 0.45 * np.array(color, dtype=np.float32)
            borde = region & ~binary_erosion(region)
            sup[borde] = color
    sep = np.full((h, 8, 3), 255, dtype=np.float32)
    panel = np.concatenate([original, sep, sup], axis=1).clip(0, 255).astype(np.uint8)
    franja_h = 46
    lienzo = Image.new("RGB", (panel.shape[1], panel.shape[0] + franja_h), (255, 255, 255))
    lienzo.paste(Image.fromarray(panel), (0, 0))
    d = ImageDraw.Draw(lienzo)
    f = _fuente(15)
    d.text((6, 4), etiqueta, fill=(255, 255, 255), font=_fuente(18), stroke_width=2, stroke_fill=(0, 0, 0))
    x = 8
    y0 = panel.shape[0] + 14
    for c, texto in LEYENDA:
        d.rectangle([x, y0, x + 16, y0 + 16], fill=COLORES[c])
        d.text((x + 22, y0), texto, fill=(0, 0, 0), font=f)
        x += 22 + int(d.textlength(texto, font=f)) + 22
    return lienzo


COLUMNAS_HOJA = ["ID",
                 "1_Evaluable (si/no)",
                 "2_Las marcas senalan lesiones reales (todas/algunas/ninguna/no_hay_marcas)",
                 "3_Hay marcas en zonas sin lesion (no/pocas/muchas)",
                 "4_Hay lesiones visibles sin marcar (no/algunas/muchas)",
                 "5_Diagnostico segun la imagen de la IZQUIERDA (normal/CNV_AMD_neovascular/drusas_AMD_seca/DME/ERM/RVO/otro/no_se)",
                 "6_Seguridad del diagnostico (alta/media/baja)",
                 "7_Comentarios (opcional)"]

LEEME = """REVISION CIEGA DE MARCAS DE LESIONES EN IMAGENES OCT
-----------------------------------------------------
1. Abra cada imagen de la carpeta 'imagenes' (R001, R002, ...). Izquierda: la imagen original. Derecha: la misma
   imagen con las marcas de colores del programa (rojo = quiste, azul = liquido subretiniano, amarillo = PED).
2. Mire PRIMERO solo la imagen de la izquierda y anote su diagnostico. Despues evalue las marcas.
3. Llene una fila de 'hoja_revision.csv' por imagen (se abre con Excel). Use SOLO las opciones indicadas
   entre parentesis en cada columna. 'no_se' es una respuesta valida.
4. No intente averiguar de donde viene cada imagen ni cual es su diagnostico real: la revision es ciega.
5. Guarde la hoja y devuelvala. Las instrucciones completas estan en el documento que acompana este paquete.
Son datos de bases publicas; no contienen datos personales.
"""


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo", help="carpeta en resultados con modelo_segmentacion.pt, ej. etapa1_aroi_seg_seed1")
    ap.add_argument("--por_celda", type=int, default=3)
    ap.add_argument("--aroi_ref", type=int, default=8)
    ap.add_argument("--salida", default="paquete_revision")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--aroi", default=None)
    args = ap.parse_args()
    if args.aroi:
        pa.DIR_AROI = Path(args.aroi)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ruta_modelo = Path(base.DIR_RESULTADOS) / args.modelo / "modelo_segmentacion.pt"
    if not ruta_modelo.exists():
        raise SystemExit(f"ERROR: no existe {ruta_modelo}. Entrena la etapa 1 con la version nueva de "
                         f"etapa1_segmentacion.py (guarda el segmentador completo).")
    model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=8, aux_loss=False).to(device)
    model.load_state_dict(torch.load(ruta_modelo, map_location=device))
    model.eval()
    norm_mean = torch.tensor(base.NORM_MEAN).view(3, 1, 1)
    norm_std = torch.tensor(base.NORM_STD).view(3, 1, 1)

    def predecir_mascara(im):
        x = TF.to_tensor(T.Resize((TAM_MODELO, TAM_MODELO))(im.convert("RGB")))
        x = ((x - norm_mean) / norm_std).unsqueeze(0).to(device)
        with torch.no_grad():
            return model(x)["out"].argmax(1)[0].cpu().numpy()

    rng = random.Random(args.seed)
    dsf = base.DIR_ORIGINAL
    nombres = datasets.ImageFolder(f"{dsf}/train").classes
    idx = {n: i for i, n in enumerate(nombres)}
    items = mf.items_base(f"{dsf}/test", nombres) + mf.items_octid(idx)
    noor_items, _, _ = mf.items_noor(idx)
    items += noor_items
    elegidos = [(r, nombres[y], f, "clasificacion") for r, y, f in muestrear(items, nombres, args.por_celda, rng)]

    # referencia: cortes de AROI test con lesion (alli el segmentador deberia funcionar)
    cand = []
    for sp, ruta, rmask in pa.listar(["test"]):
        im_ = pa.decodificar(np.array(Image.open(rmask)))
        if np.isin(im_, list(pa.LESION)).mean() >= 0.002:
            cand.append((str(ruta), "AROI_test", "AROI", "referencia_AROI"))
    elegidos += rng.sample(cand, min(args.aroi_ref, len(cand)))

    rng.shuffle(elegidos)
    salida = Path(args.salida)
    if salida.exists():
        raise SystemExit(f"ERROR: {salida} ya existe. Renombralo o borralo antes (no se sobrescribe).")
    (salida / "imagenes").mkdir(parents=True)
    clave = []
    for n, (ruta, clase, fuente, tipo) in enumerate(elegidos, 1):
        im = mf.cargar(ruta)
        mascara = predecir_mascara(im)
        ident = f"R{n:03d}"
        dibujar_panel(im, mascara, ident).save(salida / "imagenes" / f"{ident}.png")
        fr = {nombre: float((mascara == c).mean()) for c, nombre in ((5, "quiste"), (6, "PED"), (7, "SRF"))}
        clave.append([ident, tipo, fuente_legible(fuente), clase, ruta,
                      f"{fr['quiste']:.5f}", f"{fr['PED']:.5f}", f"{fr['SRF']:.5f}"])

    with open(salida / "hoja_revision.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(COLUMNAS_HOJA)
        for fila in clave:
            w.writerow([fila[0]] + [""] * (len(COLUMNAS_HOJA) - 1))
    (salida / "LEEME.txt").write_text(LEEME, encoding="utf-8")
    with open("clave_oculta_revision.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ID", "tipo", "fuente", "clase_del_dataset", "ruta", "frac_quiste", "frac_PED", "frac_SRF"])
        w.writerows(clave)
    shutil.make_archive(str(salida), "zip", root_dir=str(salida.parent.resolve()), base_dir=salida.name)

    por = defaultdict(int)
    for fila in clave:
        por[fila[2]] += 1
    print(f"Paquete listo: {len(clave)} imagenes ({', '.join(f'{k}: {v}' for k, v in sorted(por.items()))})")
    print(f"  Para enviar:  {salida}.zip   (imagenes + hoja + LEEME)")
    print("  PRIVADO, NO ENVIAR:  clave_oculta_revision.csv  (dice de donde viene cada imagen)")
    print("Antes de enviarlo, abre 3 o 4 imagenes de la carpeta para comprobar que se ven bien.")


if __name__ == "__main__":
    main()
