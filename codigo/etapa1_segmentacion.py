"""
etapa1_segmentacion.py
ETAPA 1 de la propuesta del Dr. Joel: que la red aprenda ANATOMIA y LESION (capas, fluido) antes de
aprender a clasificar. Entrena un segmentador (DeepLabV3 con encoder ResNet50) con mascaras y guarda
solo el encoder en 'encoder_etapa1.pt'. Luego, la ETAPA 2 es:

  py -3.12 entrenar_v2.py --nombre etapa2 --encoder_pt "C:\\...\\encoder_etapa1.pt" --descongelar todo --noor mixto --seed 1

Carpeta de datos (--datos):
  <datos>\\imagenes\\<paciente>_<corte>.png      (cualquier formato PIL; se pasa a RGB)
  <datos>\\mascaras\\<paciente>_<corte>.png      (mismo nombre; cada pixel = indice de clase, 0 = fondo)
El nombre debe llevar el paciente antes del ULTIMO guion bajo: asi la validacion se separa POR PACIENTE
(si no, cortes del mismo paciente caerian en train y val y la validacion saldria inflada).
--clases = numero de clases contando el fondo (ej. fondo + IRF + SRF + PED = 4).

Uso:
  py -3.12 etapa1_segmentacion.py --datos "C:\\ruta\\seg" --clases 4 --nombre seg1 --prueba_rapida
  py -3.12 etapa1_segmentacion.py --datos "C:\\ruta\\seg" --clases 4 --nombre seg1

AROI: usa SOLO sus splits train y val (con preparar_aroi_etapa1.py, que no lee test). Nunca el split test.
  py -3.12 etapa1_segmentacion.py --datos datasets_raw\\aroi_etapa1\\train --datos_val datasets_raw\\aroi_etapa1\\val --clases 8 --nombre aroi
Resultados: resultados\\etapa1_<nombre>_seed<semilla>\\ (encoder_etapa1.pt, modelo_segmentacion.pt, log_epocas.csv, config.json).
"""
import argparse
import csv
import json
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.models.segmentation import deeplabv3_resnet50

import entrenar_modelo_oct_pytorch as base

TAM = 256
EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def cargar_rgb(ruta):
    im = Image.open(ruta)
    if im.mode in ("I;16", "I", "F"):
        a = np.array(im, dtype=np.float64)
        a = (a - a.min()) / max(1.0, a.max() - a.min()) * 255
        im = Image.fromarray(a.astype(np.uint8))
    return im.convert("RGB")


def paciente_de(ruta):
    stem = Path(ruta).stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def listar_pares(datos):
    imgs = {p.stem: p for p in (Path(datos) / "imagenes").iterdir() if p.suffix.lower() in EXT}
    mask = {p.stem: p for p in (Path(datos) / "mascaras").iterdir() if p.suffix.lower() in EXT}
    comunes = sorted(set(imgs) & set(mask))
    if not comunes:
        raise SystemExit("ERROR: no hay pares imagen/mascara con el mismo nombre.")
    print(f"pares imagen/mascara: {len(comunes)} | sin pareja: {len(set(imgs) ^ set(mask))}")
    return [(str(imgs[s]), str(mask[s])) for s in comunes]


def dividir_por_paciente(pares, frac_val, semilla):
    grupos = defaultdict(list)
    for p in pares:
        grupos[paciente_de(p[0])].append(p)
    ids = sorted(grupos)
    random.Random(semilla).shuffle(ids)
    n_val = max(1, int(len(ids) * frac_val)) if len(ids) > 1 else 0
    val_ids = set(ids[:n_val])
    tr = [p for g in ids if g not in val_ids for p in grupos[g]]
    va = [p for g in ids if g in val_ids for p in grupos[g]]
    print(f"pacientes: {len(ids)} (val {len(val_ids)}) | cortes train {len(tr)} | val {len(va)}")
    return tr, va


class SegDS(Dataset):
    def __init__(self, pares, entrenar, k):
        self.pares, self.entrenar, self.k = pares, entrenar, k
        self.norm = torch.tensor(base.NORM_MEAN).view(3, 1, 1), torch.tensor(base.NORM_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.pares)

    def __getitem__(self, i):
        ri, rm = self.pares[i]
        im = cargar_rgb(ri).resize((TAM, TAM), Image.BILINEAR)
        m = Image.open(rm).convert("L").resize((TAM, TAM), Image.NEAREST)
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
        y = torch.from_numpy(np.array(m)).long().clamp(0, self.k - 1)
        if self.entrenar:
            if random.random() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            x = (x * random.uniform(0.85, 1.15) + random.uniform(-0.08, 0.08)).clamp(0, 1)
        return (x - self.norm[0]) / self.norm[1], y


def dice_loss(logits, y, k):
    p = torch.softmax(logits, 1)
    oh = F.one_hot(y, k).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    d = (2 * inter + 1) / (den + 1)
    return 1 - d[1:].mean() if k > 1 else 1 - d.mean()      # sin contar el fondo


def evaluar(model, loader, device, k, max_b=None):
    model.eval()
    perd, n = 0.0, 0
    inter, den = torch.zeros(k), torch.zeros(k)
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if max_b and i >= max_b:
                break
            x, y = x.to(device), y.to(device)
            out = model(x)["out"]
            perd += (F.cross_entropy(out, y) + dice_loss(out, y, k)).item() * x.size(0)
            n += x.size(0)
            pred = out.argmax(1)
            for c in range(k):
                inter[c] += ((pred == c) & (y == c)).sum().item()
                den[c] += (pred == c).sum().item() + (y == c).sum().item()
    dice = ((2 * inter + 1e-6) / (den + 1e-6)).tolist()
    return perd / max(1, n), dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True)
    ap.add_argument("--clases", type=int, required=True, help="incluye el fondo")
    ap.add_argument("--nombre", default="seg")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--inicio", choices=["imagenet", "aleatorio"], default="imagenet")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--paciencia", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--datos_val", default=None,
                    help="carpeta (con imagenes/ y mascaras/) SOLO para validar; si se da, no se divide por paciente")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sin_amp", action="store_true")
    ap.add_argument("--resultados", default=None)
    ap.add_argument("--prueba_rapida", action="store_true")
    args = ap.parse_args()
    if args.resultados:
        base.DIR_RESULTADOS = args.resultados
    base.fijar_semillas(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_amp = device.type == "cuda" and not args.sin_amp
    k = args.clases
    epocas = 2 if args.prueba_rapida else args.epocas
    max_b = 10 if args.prueba_rapida else None

    run_dir = Path(base.DIR_RESULTADOS) / f"etapa1_{args.nombre}_seed{args.seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"ERROR: {run_dir} ya existe. Cambia --nombre o --seed.")
    run_dir.mkdir(parents=True, exist_ok=True)

    pares = listar_pares(args.datos)
    if args.datos_val:
        tr, va = pares, listar_pares(args.datos_val)
        print(f"entrenamiento: {len(tr)} cortes | validacion (carpeta aparte): {len(va)} cortes")
    else:
        tr, va = dividir_por_paciente(pares, args.val_frac, args.seed)
    com = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=(device.type == "cuda"),
               persistent_workers=(args.workers > 0), worker_init_fn=base.worker_init)
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(SegDS(tr, True, k), shuffle=True, generator=g, drop_last=True, **com)
    val_loader = DataLoader(SegDS(va or tr, False, k), shuffle=False, **com)

    pesos_bb = models.ResNet50_Weights.IMAGENET1K_V2 if args.inicio == "imagenet" else None
    model = deeplabv3_resnet50(weights=None, weights_backbone=pesos_bb, num_classes=k, aux_loss=False).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "n_train": len(tr), "n_val": len(va),
                   "fecha": datetime.now().isoformat(timespec="seconds")}, f, indent=2, ensure_ascii=False)
    base.escribir_csv(run_dir / "log_epocas.csv", ["epoca", "perdida_train", "perdida_val", "dice_medio_sin_fondo", "segundos"], [])

    ruta_enc = run_dir / "encoder_etapa1.pt"
    mejor, sin_mejora = float("inf"), 0
    for ep in range(1, epocas + 1):
        t0 = time.time()
        model.train()
        suma, vistos = 0.0, 0
        for i, (x, y) in enumerate(train_loader):
            if max_b and i >= max_b:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=usar_amp):
                out = model(x)["out"]
            out = out.float()
            loss = F.cross_entropy(out, y) + dice_loss(out, y, k)
            loss.backward()
            opt.step()
            suma += loss.item() * x.size(0)
            vistos += x.size(0)
        vl, dice = evaluar(model, val_loader, device, k, max_b)
        sched.step(vl)
        d_medio = float(np.mean(dice[1:])) if k > 1 else float(dice[0])
        seg = time.time() - t0
        print(f"Epoca {ep}/{epocas} | train {suma / vistos:.4f} | val {vl:.4f} | Dice medio (sin fondo) {d_medio:.3f} | "
              f"por clase " + " ".join(f"{d:.2f}" for d in dice) + f" | {seg:.0f} s")
        with open(run_dir / "log_epocas.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, f"{suma / vistos:.5f}", f"{vl:.5f}", f"{d_medio:.5f}", f"{seg:.1f}"])
        if vl < mejor:
            mejor, sin_mejora = vl, 0
            torch.save(model.backbone.state_dict(), ruta_enc)     # solo el encoder (claves de ResNet50)
            torch.save(model.state_dict(), run_dir / "modelo_segmentacion.pt")   # segmentador completo (para aplicarlo a otras imagenes)
        else:
            sin_mejora += 1
            if sin_mejora >= args.paciencia:
                print("Sin mejora en varias epocas: early stopping.")
                break
    print(f"\nEncoder guardado en: {ruta_enc}")
    print(f'Siguiente: py -3.12 entrenar_v2.py --nombre etapa2 --encoder_pt "{ruta_enc}" --descongelar todo --noor mixto --seed 1')


if __name__ == "__main__":
    main()
