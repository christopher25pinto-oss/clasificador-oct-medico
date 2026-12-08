"""
entrenar_dann.py
Igual que entrenar_multifuente.py (mismas fuentes, mismo ResNet50, focal loss, exp7), pero con una
RED ADVERSARIAL DE DOMINIO (DANN):
  - Un segundo clasificador adivina de qué FUENTE viene la imagen (Kermany, OCTDL, OCTID, Noor).
  - Entre las características y ese clasificador hay una Capa de Inversión de Gradiente (GRL):
    al retropropagar, el gradiente se multiplica por -lambda. Así el extractor aprende a
    OLVIDAR la información de la fuente, mientras sigue aprendiendo a clasificar la lesión.

RIESGO (honesto): ERM y RVO existen en una sola fuente (OCTDL). Quitar la información de la
fuente puede bajarles el rendimiento. Por eso --lam es ajustable (prueba 0.1, 0.3 y 1.0).

El modelo se guarda en formato compatible: mejor_modelo.pt carga en un ResNet50 normal, así que
funcionan sin cambios prueba_asimetria.py, auditoria_gradcam_noor.py, etc.

Guárdalo en la misma carpeta que entrenar_multifuente.py (Descargas).

Ejemplos (cmd, dentro de Descargas):
  py -3.12 entrenar_dann.py --nombre prueba --prueba_rapida
  py -3.12 entrenar_dann.py --nombre lam03 --noor mixto --lam 0.3 --seed 1
  py -3.12 prueba_asimetria.py dann_lam03_seed1
"""
import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models

import entrenar_modelo_oct_pytorch as base
import entrenar_multifuente as mf


class GRL(torch.autograd.Function):
    """Identidad hacia adelante; multiplica el gradiente por -lam hacia atrás."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class DANN(nn.Module):
    def __init__(self, k, n_dom):
        super().__init__()
        r = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        for p in r.parameters():
            p.requires_grad = False
        for p in r.layer4.parameters():
            p.requires_grad = True
        r.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, 128), nn.ReLU(), nn.Dropout(0.3),
                             nn.Linear(128, k))
        self.r = r                                      # ResNet50 normal (se guarda este)
        self.dom = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n_dom))

    def feats(self, x):
        r = self.r
        x = r.maxpool(r.relu(r.bn1(r.conv1(x))))
        x = r.layer4(r.layer3(r.layer2(r.layer1(x))))
        return torch.flatten(r.avgpool(x), 1)

    def forward(self, x, lam=0.0):
        f = self.feats(x)
        return self.r.fc(f), self.dom(GRL.apply(f, lam))


class DomDS(mf.MultiDS):
    def __init__(self, items, dom_idx):
        super().__init__(items, True, 0.0, 0.05, None)
        self.dom = [dom_idx[f] for _, _, f in items]

    def __getitem__(self, i):
        t, y = super().__getitem__(i)
        return t, y, self.dom[i]


def parsear():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", default="dann")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noor", choices=["externo", "mixto", "no"], default="mixto")
    ap.add_argument("--lam", type=float, default=0.3, help="fuerza máxima de la inversión de gradiente")
    ap.add_argument("--peso_dom", type=float, default=1.0, help="peso de la pérdida del clasificador de fuente")
    ap.add_argument("--sampler", choices=["clase", "celda"], default="celda")
    ap.add_argument("--epocas", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prueba_rapida", action="store_true")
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

    tr = mf.items_base(f"{dsf}/train", nombres) + mf.items_octid(idx)
    va = mf.items_base(f"{dsf}/val", nombres)
    te = mf.items_base(f"{dsf}/test", nombres)
    noor_test = []
    if args.noor != "no":
        n_items, n_pac, n_car = mf.items_noor(idx)
        if args.noor == "externo":
            noor_test = n_items
        else:
            partes = mf.dividir_noor(n_items, n_pac, n_car)
            tr += partes["train"]; va += partes["val"]; noor_test = partes["test"]
    fuentes = sorted({f for _, _, f in tr})
    dom_idx = {f: i for i, f in enumerate(fuentes)}
    print(f"train {len(tr)} | val {len(va)} | test interno {len(te)} | test Noor {len(noor_test)}")
    print("fuentes (dominios) en train:", dict(Counter(f for _, _, f in tr)))

    run_dir = Path(base.DIR_RESULTADOS) / f"dann_{args.nombre}_seed{args.seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"ERROR: {run_dir} ya existe. Cambia --nombre o --seed.")
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = DomDS(tr, dom_idx)
    conteo = Counter(y for _, y, _ in tr)
    if args.sampler == "clase":
        pesos = [1.0 / conteo[y] for _, y, _ in tr]
    else:
        celda = Counter((y, f) for _, y, f in tr)
        fpc = defaultdict(set)
        for _, y, f in tr:
            fpc[y].add(f)
        pesos = [1.0 / (len(fpc[y]) * celda[(y, f)]) for _, y, f in tr]
    g1, g2 = torch.Generator(), torch.Generator()
    g1.manual_seed(args.seed); g2.manual_seed(args.seed + 1)
    sampler = WeightedRandomSampler(pesos, num_samples=len(tr), replacement=True, generator=g1)
    com = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=(device.type == "cuda"),
               persistent_workers=(args.workers > 0), worker_init_fn=base.worker_init)
    train_loader = DataLoader(train_ds, sampler=sampler, generator=g2, **com)
    val_loader = DataLoader(mf.MultiDS(va, False), shuffle=False, **com)
    test_loader = DataLoader(mf.MultiDS(te, False), shuffle=False, **com)

    model = DANN(k, len(fuentes)).to(device)
    criterio = base.FocalLoss(gamma=base.GAMMA_FOCAL)
    opt = torch.optim.Adam([
        {"params": model.r.layer4.parameters(), "lr": 1e-5},
        {"params": model.r.fc.parameters(), "lr": 1e-4},
        {"params": model.dom.parameters(), "lr": 1e-4}])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "clases": nombres, "dominios": fuentes, "n_train": len(tr),
                   "fecha": datetime.now().isoformat(timespec="seconds")}, f, indent=2, ensure_ascii=False)

    epocas = 2 if args.prueba_rapida else args.epocas
    ruta_mod = run_dir / "mejor_modelo.pt"
    base.escribir_csv(run_dir / "log_epocas.csv",
                      ["epoca", "perdida_clase", "perdida_dominio", "acierto_dominio_train",
                       "perdida_val", "f1_macro_val", "segundos"], [])
    mejor, sin_mejora, mejor_ep = float("inf"), 0, 0
    azar = 1.0 / len(fuentes)
    for ep in range(1, epocas + 1):
        t0 = time.time()
        model.train()
        sc = sd = ok_d = vistos = 0
        nb = len(train_loader)
        for i, (x, y, d) in enumerate(train_loader):
            if max_b and i >= max_b:
                break
            x, y, d = x.to(device, non_blocking=True), y.to(device, non_blocking=True), d.to(device)
            p = ((ep - 1) + i / nb) / epocas
            lam = args.lam * (2.0 / (1.0 + math.exp(-10 * p)) - 1.0)
            out, dom = model(x, lam)
            lc, ld = criterio(out, y), F.cross_entropy(dom, d)
            opt.zero_grad()
            (lc + args.peso_dom * ld).backward()
            opt.step()
            n = x.size(0)
            sc += lc.item() * n; sd += ld.item() * n; vistos += n
            ok_d += (dom.argmax(1) == d).sum().item()
        yv, pv, _, vl = base.predecir(model.r, val_loader, device, criterio, max_b)
        _, _, mac = base.metricas_desde_matriz(confusion_matrix(yv, pv, labels=list(range(k))), nombres)
        sched.step(vl)
        seg = time.time() - t0
        print(f"Epoca {ep}/{epocas} | clase {sc / vistos:.4f} | dominio {sd / vistos:.4f} | "
              f"acierto fuente {ok_d / vistos:.1%} (azar {azar:.0%}) | val {vl:.4f} | "
              f"F1 macro val {mac['f1']:.4f} | lam {lam:.2f} | {seg:.0f} s")
        with open(run_dir / "log_epocas.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, f"{sc / vistos:.5f}", f"{sd / vistos:.5f}", f"{ok_d / vistos:.4f}",
                                    f"{vl:.5f}", f"{mac['f1']:.5f}", f"{seg:.1f}"])
        if vl < mejor:
            mejor, sin_mejora, mejor_ep = vl, 0, ep
            torch.save(model.r.state_dict(), ruta_mod)          # formato ResNet50 normal
        else:
            sin_mejora += 1
            if sin_mejora >= 6:
                print("Sin mejora en varias épocas: early stopping.")
                break

    model.r.load_state_dict(torch.load(ruta_mod, map_location=device))
    yt, pt, _, _ = base.predecir(model.r, test_loader, device, None, max_b)
    cm = confusion_matrix(yt, pt, labels=list(range(k)))
    filas, acc, mac = base.metricas_desde_matriz(cm, nombres)
    print(f"\n--- TEST INTERNO ({int(cm.sum())} imágenes) ---")
    for f_ in filas:
        print(f"{f_['clase']:<8} n={f_['soporte']:<5} recall {f_['recall']:.2f}  F1 {f_['f1']:.2f}")
    print(f"MACRO F1 {mac['f1']:.3f} | exactitud {acc:.4f}")
    res_noor = mf.evaluar_noor(model.r, noor_test, device, nombres, run_dir, max_b)
    with open(run_dir / "resumen.json", "w", encoding="utf-8") as f:
        json.dump({"mejor_epoca": mejor_ep, "test_interno": {"exactitud": acc, "macro_f1": mac["f1"],
                                                              "por_clase": filas}, "noor": res_noor},
                  f, indent=2, ensure_ascii=False)
    print(f"\nResultados en: {run_dir}")
    print(f"Siguiente: py -3.12 prueba_asimetria.py dann_{args.nombre}_seed{args.seed}")


if __name__ == "__main__":
    main()
