"""
Prueba el modelo YA entrenado (ResNet50, 7 clases) en Noor, un hospital que el modelo
nunca vio. Mide dos cosas:
  1) cuánto acierta en normal, drusas y CNV;
  2) cuántas imágenes de Noor manda a clases que solo existen en OCTDL (AMD, ERM, RVO).
     Si manda muchas, es la evidencia del atajo de fuente.

Uso (cmd), poniendo la ruta real de tu modelo:
    cd C:\\Users\\USER\\Descargas
    py -3.12 probar_en_noor.py "C:\\ruta\\mejor_modelo_oct.pt"

Guarda predicciones_noor.csv con una fila por imagen.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision as tv
from PIL import Image
from torch.utils.data import DataLoader, Dataset

CLASES = ["AMD", "CNV", "DME", "DRUSEN", "ERM", "NORMAL", "RVO"]   # orden alfabético
SOLO_OCTDL = {"AMD", "ERM", "RVO"}
CARPETAS = {"CNV", "DRUSEN", "NORMAL"}
RAIZ = Path(r"C:\Users\USER\Descargas\datasets_raw\noor")


def clave(texto):
    return texto.replace("\\", "/").rsplit(".", 1)[0].upper()


def clave_real(p):
    partes = p.relative_to(RAIZ).parts
    for i, x in enumerate(partes):
        if x.upper() in CARPETAS:
            return clave("/".join(partes[i:]))
    return None


class NoorDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        im = Image.open(self.items[i][0])
        if im.mode in ("I;16", "I", "F"):
            a = np.array(im, dtype=np.float64)
            a = (a - a.min()) / max(1.0, a.max() - a.min()) * 255
            im = Image.fromarray(a.astype(np.uint8))
        return self.tf(im.convert("RGB")), i


def cargar_modelo(ruta):
    obj = torch.load(ruta, map_location="cpu", weights_only=False)  # es tu propio archivo
    if isinstance(obj, nn.Module):
        return obj
    sd = obj
    if isinstance(obj, dict):
        sd = obj.get("model_state_dict", obj.get("state_dict", obj))
    m = tv.models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, 128), nn.ReLU(),
                         nn.Dropout(0.3), nn.Linear(128, 7))
    m.load_state_dict(sd)
    return m


def main():
    ruta_modelo = Path(sys.argv[1])
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    filas = list(csv.DictReader(open(next(RAIZ.rglob("data_information.csv")), encoding="utf-8")))
    etiqueta = {clave(f["Directory"]): f["Label"].upper() for f in filas}
    items = []
    for p in RAIZ.rglob("*"):
        if p.suffix.lower() in (".tif", ".jpg"):
            k = clave_real(p)
            if k in etiqueta:
                items.append((p, etiqueta[k]))
    print("Imágenes a probar:", len(items))

    tf = tv.transforms.Compose([
        tv.transforms.Resize((224, 224)),
        tv.transforms.ToTensor(),
        tv.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dl = DataLoader(NoorDS(items, tf), batch_size=64, num_workers=2)
    modelo = cargar_modelo(ruta_modelo).to(dev).eval()

    pred = [None] * len(items)
    with torch.no_grad():
        for x, idx in dl:
            p = modelo(x.to(dev)).argmax(1).cpu().tolist()
            for i, pi in zip(idx.tolist(), p):
                pred[i] = pi

    with open("predicciones_noor.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "etiqueta_noor", "prediccion"])
        for (ruta, et), pi in zip(items, pred):
            w.writerow([str(ruta), et, CLASES[pi]])

    total_ok = 0
    for et in ("NORMAL", "DRUSEN", "CNV"):
        sel = [(CLASES[pred[i]], items[i][0].suffix.lower())
               for i in range(len(items)) if items[i][1] == et]
        n = len(sel)
        c = Counter(p for p, _ in sel)
        total_ok += c[et]
        a_octdl = sum(c[k] for k in SOLO_OCTDL)
        print(f"\n{et} (n={n}): " + ", ".join(f"{k} {v / n:.1%}" for k, v in c.most_common()))
        print(f"  acierto {c[et] / n:.1%} | enviadas a AMD/ERM/RVO (solo OCTDL): {a_octdl / n:.1%}")
        for ext in (".jpg", ".tif"):
            s = [p for p, e in sel if e == ext]
            if s:
                print(f"  {ext}: acierto {sum(p == et for p in s) / len(s):.1%} (n={len(s)})")
    print(f"\nAcierto global en Noor: {total_ok / len(items):.1%}")


if __name__ == "__main__":
    main()
