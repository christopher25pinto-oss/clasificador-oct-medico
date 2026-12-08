"""
entrenar_multifuente.py
Reentrena el clasificador OCT (ResNet50, 7 clases, igual que tu exp7) sumando fuentes nuevas
y, opcionalmente, la Adaptación de Dominio de Fourier (FDA) durante el entrenamiento.

IMPORTANTE: guárdalo en la MISMA carpeta que entrenar_modelo_oct_pytorch.py (Descargas),
porque reutiliza sus funciones (FocalLoss, métricas, etc.).

Qué hace
--------
Entrenamiento:  dataset_final/train (Kermany + OCTDL)  +  OCTID (todo a train)
                + Noor (según --noor)
FDA:            con probabilidad --fda_p, a una imagen de entrenamiento se le cambia el
                "estilo global" (frecuencias bajas) por el de otra imagen de OTRA fuente,
                sin tocar la lesión (frecuencias altas).
Evaluación:     (a) dataset_final/test  (la misma de siempre)
                (b) Noor: recall en normal / drusas / CNV y cuántas imágenes se mandan a
                    AMD/ERM/RVO (clases que solo existen en OCTDL).

Modos de Noor (--noor)
----------------------
externo (por defecto): Noor NO se usa para entrenar ni como estilo FDA. Todo Noor es prueba.
                       Es la prueba de generalización a un hospital nuevo.
mixto:                 Noor se divide POR PACIENTE (60% train, 10% val, 30% test, semilla fija).
                       Mide cuánto ayuda tener datos de ese hospital (no es hospital nuevo).
no:                    Noor no se usa.

Ejemplos (cmd, dentro de Descargas)
-----------------------------------
 py -3.12 entrenar_multifuente.py --nombre prueba --prueba_rapida
 py -3.12 entrenar_multifuente.py --nombre sin_fda --fda_p 0   --seed 1
 py -3.12 entrenar_multifuente.py --nombre con_fda --fda_p 0.5 --seed 1
 py -3.12 entrenar_multifuente.py --evaluar_modelo "C:\\ruta\\mejor_modelo.pt"   (solo evalúa)
"""
import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, models
from torchvision import transforms as T
from torchvision.transforms import functional as TF

import entrenar_modelo_oct_pytorch as base   # tu script original

# ============ RUTAS ============
DIR_NOOR = Path(r"C:\Users\USER\Descargas\datasets_raw\noor")
DIR_OCTID = Path(r"C:\Users\USER\Descargas\datasets_raw\octid")
# ===============================

IMG = 224
SOLO_OCTDL = {"AMD", "ERM", "RVO"}
CARPETAS_NOOR = {"CNV", "DRUSEN", "NORMAL"}
EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# ------------------------------------------------------------------ imágenes y FDA
def cargar(ruta):
    im = Image.open(ruta)
    if im.mode in ("I;16", "I", "F"):                      # tif de 16 bits -> 8 bits
        a = np.array(im, dtype=np.float64)
        a = (a - a.min()) / max(1.0, a.max() - a.min()) * 255
        im = Image.fromarray(a.astype(np.uint8))
    return im.convert("RGB")


def fda(src, trg, beta):
    """Pone las frecuencias bajas (amplitud) de 'trg' en 'src'. Tensores (3,H,W) en [0,1]."""
    fs = torch.fft.fft2(src, dim=(-2, -1))
    ft = torch.fft.fft2(trg, dim=(-2, -1))
    amp_s = torch.fft.fftshift(torch.abs(fs), dim=(-2, -1)).clone()
    amp_t = torch.fft.fftshift(torch.abs(ft), dim=(-2, -1))
    fase_s = torch.angle(fs)
    _, h, w = src.shape
    b = max(1, int(min(h, w) * beta))
    ch, cw = h // 2, w // 2
    amp_s[:, ch - b: ch + b + 1, cw - b: cw + b + 1] = amp_t[:, ch - b: ch + b + 1, cw - b: cw + b + 1]
    amp_s = torch.fft.ifftshift(amp_s, dim=(-2, -1))
    salida = torch.fft.ifft2(amp_s * torch.exp(1j * fase_s), dim=(-2, -1)).real
    return salida.clamp(0, 1)


class MultiDS(Dataset):
    """items: lista de (ruta, clase_idx, fuente). pool: fuente -> rutas usables como 'estilo' FDA."""

    def __init__(self, items, entrenar, fda_p=0.0, fda_beta=0.05, pool=None):
        self.items, self.entrenar = items, entrenar
        self.fda_p, self.fda_beta, self.pool = fda_p, fda_beta, pool or {}
        self.geo = T.Compose([T.Resize((IMG, IMG)), T.RandomHorizontalFlip(),
                              T.RandomRotation(8), T.RandomAffine(0, translate=(0.05, 0.05))])
        self.redim = T.Resize((IMG, IMG))
        self.color = T.ColorJitter(brightness=0.15, contrast=0.15)
        self.norm = T.Normalize(base.NORM_MEAN, base.NORM_STD)
        self.borrar = T.RandomErasing(p=0.5, scale=(0.02, 0.1))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ruta, y, fuente = self.items[i]
        im = cargar(ruta)
        if not self.entrenar:
            return self.norm(TF.to_tensor(self.redim(im))), y
        t = TF.to_tensor(self.geo(im))
        if self.fda_p > 0 and random.random() < self.fda_p:
            otras = [f for f, r in self.pool.items() if f != fuente and r]
            if otras:
                r2 = random.choice(self.pool[random.choice(otras)])
                t2 = TF.to_tensor(self.redim(cargar(r2)))
                t = fda(t, t2, random.uniform(0.005, self.fda_beta))
        t = self.borrar(self.norm(self.color(t)))
        return t, y


# ------------------------------------------------------------------ listas de imágenes
def items_base(carpeta, nombres):
    ds = datasets.ImageFolder(carpeta)
    assert ds.classes == nombres, "las clases no coinciden"
    return [(r, y, base.origen_de(r)) for r, y in ds.samples]


def items_octid(idx):
    items = []
    for sub, clase in (("normal", "NORMAL"), ("amd", "AMD")):
        for p in sorted((DIR_OCTID / sub).rglob("*")):
            if p.suffix.lower() in EXT:
                items.append((str(p), idx[clase], "OCTID"))
    return items


def clave(texto):
    return texto.replace("\\", "/").rsplit(".", 1)[0].upper()


def items_noor(idx):
    """Devuelve (items, paciente_por_item, carpeta_por_paciente). Etiqueta = columna Label."""
    filas = list(csv.DictReader(open(next(DIR_NOOR.rglob("data_information.csv")), encoding="utf-8")))
    info = {clave(f["Directory"]): (f["Label"].upper(), f"{f['Class'].upper()}_{f['Patient ID']}",
                                    f["Class"].upper()) for f in filas}
    items, pacientes, carpeta = [], [], {}
    for p in sorted(DIR_NOOR.rglob("*")):
        if p.suffix.lower() not in EXT:
            continue
        partes = p.relative_to(DIR_NOOR).parts
        i = next((k for k, x in enumerate(partes) if x.upper() in CARPETAS_NOOR), None)
        if i is None:
            continue
        k = clave("/".join(partes[i:]))
        if k in info and info[k][0] in idx:
            items.append((str(p), idx[info[k][0]], "Noor"))
            pacientes.append(info[k][1])
            carpeta[info[k][1]] = info[k][2]
    return items, pacientes, carpeta


def dividir_noor(items, pacientes, carpeta, semilla=42):
    """60/10/30 por paciente, estratificado por la carpeta (diagnóstico del paciente)."""
    rng = random.Random(semilla)
    asigna = {}
    for c in sorted(set(carpeta.values())):
        ps = sorted(p for p, cc in carpeta.items() if cc == c)
        rng.shuffle(ps)
        n = len(ps)
        a, b = int(n * 0.6), int(n * 0.7)
        for j, p in enumerate(ps):
            asigna[p] = "train" if j < a else ("val" if j < b else "test")
    out = {"train": [], "val": [], "test": []}
    for it, p in zip(items, pacientes):
        out[asigna[p]].append(it)
    return out


# ------------------------------------------------------------------ evaluación en Noor
def evaluar_noor(model, items, device, nombres, run_dir=None, max_batches=None):
    if not items:
        return None
    dl = DataLoader(MultiDS(items, False), batch_size=64, num_workers=2, worker_init_fn=base.worker_init)
    ys, ps, conf, _ = base.predecir(model, dl, device, None, max_batches)
    items = items[:len(ys)]
    res, recalls = {}, []
    print("\n--- NOOR (imágenes de otro hospital) ---")
    for nom in ("NORMAL", "DRUSEN", "CNV"):
        c = nombres.index(nom)
        m = ys == c
        n = int(m.sum())
        if n == 0:
            continue
        pred = Counter(nombres[p] for p in ps[m])
        rec = pred[nom] / n
        a_octdl = sum(pred[k] for k in SOLO_OCTDL) / n
        recalls.append(rec)
        res[nom] = {"n": n, "recall": rec, "hacia_AMD_ERM_RVO": a_octdl,
                    "predicciones": dict(pred)}
        print(f"{nom:<7} n={n:<5} recall {rec:6.1%} | enviadas a AMD/ERM/RVO {a_octdl:6.1%} | "
              + ", ".join(f"{k} {v / n:.0%}" for k, v in pred.most_common(4)))
    res["recall_balanceado"] = float(np.mean(recalls)) if recalls else 0.0
    res["acierto_global"] = float((ys == ps)[np.isin(ys, [nombres.index(x) for x in ("NORMAL", "DRUSEN", "CNV")])].mean())
    print(f"Recall balanceado (promedio de las 3 clases): {res['recall_balanceado']:.1%} | "
          f"acierto global: {res['acierto_global']:.1%}")
    if run_dir:
        with open(Path(run_dir) / "predicciones_noor.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ruta", "real", "predicha", "confianza"])
            for (r, y, _), p, cf in zip(items, ps, conf):
                w.writerow([r, nombres[y], nombres[p], f"{cf:.4f}"])
    return res


def construir_modelo(k, device):
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    for p in m.parameters():
        p.requires_grad = False
    for p in m.layer4.parameters():
        p.requires_grad = True
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 128), nn.ReLU(),
                         nn.Dropout(0.3), nn.Linear(128, k))
    return m.to(device)


def parsear():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", default="multi")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noor", choices=["externo", "mixto", "no"], default="externo")
    ap.add_argument("--fda_p", type=float, default=0.0, help="probabilidad de aplicar FDA (0 = apagado)")
    ap.add_argument("--fda_beta", type=float, default=0.05, help="tamaño máx. del bloque de bajas frecuencias")
    ap.add_argument("--sampler", choices=["clase", "celda"], default="clase",
                    help="clase = como tu exp7; celda = además equilibra las fuentes dentro de cada clase")
    ap.add_argument("--epocas", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prueba_rapida", action="store_true")
    ap.add_argument("--evaluar_modelo", default=None, help="solo evalúa este .pt (no entrena)")
    return ap.parse_args()


def main():
    args = parsear()
    base.fijar_semillas(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dsf = base.DIR_ORIGINAL
    nombres = datasets.ImageFolder(f"{dsf}/train").classes
    idx = {n: i for i, n in enumerate(nombres)}
    k = len(nombres)
    max_b = 15 if args.prueba_rapida else None

    # ---- listas de imágenes
    tr = items_base(f"{dsf}/train", nombres) + items_octid(idx)
    va = items_base(f"{dsf}/val", nombres)
    te = items_base(f"{dsf}/test", nombres)
    noor_test = []
    if args.noor != "no":
        n_items, n_pac, n_car = items_noor(idx)
        if args.noor == "externo":
            noor_test = n_items
        else:
            partes = dividir_noor(n_items, n_pac, n_car)
            tr += partes["train"]; va += partes["val"]; noor_test = partes["test"]
    print(f"train {len(tr)} | val {len(va)} | test interno {len(te)} | test Noor {len(noor_test)}")
    print("fuentes en train:", dict(Counter(f for _, _, f in tr)))

    # ---- solo evaluar
    if args.evaluar_modelo:
        model = construir_modelo(k, device)
        model.load_state_dict(torch.load(args.evaluar_modelo, map_location=device))
        evaluar_noor(model, noor_test, device, nombres, None, max_b)
        return

    run_dir = Path(base.DIR_RESULTADOS) / f"multi_{args.nombre}_seed{args.seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"ERROR: {run_dir} ya existe. Cambia --nombre o --seed.")
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- datos de entrenamiento
    pool = defaultdict(list)                       # estilos disponibles para FDA
    for r, _, f in tr:
        pool[f].append(r)
    train_ds = MultiDS(tr, True, args.fda_p, args.fda_beta, pool)
    conteo_clase = Counter(y for _, y, _ in tr)
    if args.sampler == "clase":
        pesos = [1.0 / conteo_clase[y] for _, y, _ in tr]
    else:
        celda = Counter((y, f) for _, y, f in tr)
        fuentes_por_clase = defaultdict(set)
        for _, y, f in tr:
            fuentes_por_clase[y].add(f)
        pesos = [1.0 / (len(fuentes_por_clase[y]) * celda[(y, f)]) for _, y, f in tr]
    g1, g2 = torch.Generator(), torch.Generator()
    g1.manual_seed(args.seed); g2.manual_seed(args.seed + 1)
    sampler = WeightedRandomSampler(pesos, num_samples=len(tr), replacement=True, generator=g1)
    com = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=(device.type == "cuda"),
               persistent_workers=(args.workers > 0), worker_init_fn=base.worker_init)
    train_loader = DataLoader(train_ds, sampler=sampler, generator=g2, **com)
    val_loader = DataLoader(MultiDS(va, False), shuffle=False, **com)
    test_loader = DataLoader(MultiDS(te, False), shuffle=False, **com)

    # ---- modelo (igual a exp7)
    model = construir_modelo(k, device)
    criterio = base.FocalLoss(gamma=base.GAMMA_FOCAL)
    opt = torch.optim.Adam([{"params": model.layer4.parameters(), "lr": 1e-5},
                            {"params": model.fc.parameters(), "lr": 1e-4}])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "clases": nombres, "n_train": len(tr),
                   "fuentes_train": dict(Counter(f for _, _, f in tr)),
                   "fecha": datetime.now().isoformat(timespec="seconds")}, f, indent=2, ensure_ascii=False)

    epocas = 2 if args.prueba_rapida else args.epocas
    ruta_mod = run_dir / "mejor_modelo.pt"
    base.escribir_csv(run_dir / "log_epocas.csv",
                      ["epoca", "perdida_train", "perdida_val", "exactitud_val", "f1_macro_val", "segundos"], [])
    mejor, sin_mejora, mejor_ep = float("inf"), 0, 0
    for ep in range(1, epocas + 1):
        t0 = time.time()
        model.train()
        suma, vistos = 0.0, 0
        for i, (x, y) in enumerate(train_loader):
            if max_b and i >= max_b:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = criterio(model(x), y)
            loss.backward()
            opt.step()
            suma += loss.item() * x.size(0)
            vistos += x.size(0)
        yv, pv, _, vl = base.predecir(model, val_loader, device, criterio, max_b)
        _, _, mac = base.metricas_desde_matriz(confusion_matrix(yv, pv, labels=list(range(k))), nombres)
        sched.step(vl)
        seg = time.time() - t0
        print(f"Epoca {ep}/{epocas} | train {suma / vistos:.4f} | val {vl:.4f} | "
              f"acc val {(yv == pv).mean():.4f} | F1 macro val {mac['f1']:.4f} | {seg:.0f} s")
        with open(run_dir / "log_epocas.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, f"{suma / vistos:.5f}", f"{vl:.5f}", f"{(yv == pv).mean():.5f}",
                                    f"{mac['f1']:.5f}", f"{seg:.1f}"])
        if vl < mejor:
            mejor, sin_mejora, mejor_ep = vl, 0, ep
            torch.save(model.state_dict(), ruta_mod)
        else:
            sin_mejora += 1
            if sin_mejora >= 6:
                print("Sin mejora en varias épocas: early stopping.")
                break

    # ---- evaluación final con el mejor checkpoint
    model.load_state_dict(torch.load(ruta_mod, map_location=device))
    yt, pt, _, _ = base.predecir(model, test_loader, device, None, max_b)
    cm = confusion_matrix(yt, pt, labels=list(range(k)))
    filas, acc, mac = base.metricas_desde_matriz(cm, nombres)
    print(f"\n--- TEST INTERNO ({int(cm.sum())} imágenes) ---")
    for f_ in filas:
        print(f"{f_['clase']:<8} n={f_['soporte']:<5} recall {f_['recall']:.2f}  F1 {f_['f1']:.2f}")
    print(f"MACRO F1 {mac['f1']:.3f} | exactitud {acc:.4f}")
    res_noor = evaluar_noor(model, noor_test, device, nombres, run_dir, max_b)

    with open(run_dir / "resumen.json", "w", encoding="utf-8") as f:
        json.dump({"mejor_epoca": mejor_ep, "test_interno": {"exactitud": acc, "macro_f1": mac["f1"],
                                                              "por_clase": filas},
                   "noor": res_noor}, f, indent=2, ensure_ascii=False)
    print(f"\nResultados en: {run_dir}")


if __name__ == "__main__":
    main()
