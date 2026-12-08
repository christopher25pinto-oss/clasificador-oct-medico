"""
entrenar_v2.py
Entrena el clasificador OCT (ResNet50, 7 clases) cambiando QUE parte de la red aprende y DESDE DONDE parte.
Es la rama "descongelar / desde cero / etapa 1" de la propuesta del Dr. Joel.

IMPORTANTE: guardalo en la MISMA carpeta (Descargas) que entrenar_modelo_oct_pytorch.py y
entrenar_multifuente.py, porque reutiliza sus funciones, listas de imagenes y evaluacion en Noor.

Opciones nuevas
---------------
--inicio       imagenet (por defecto) | aleatorio (pesos al azar, sin ImageNet)
--descongelar  cabeza | layer4 | layer3 (layer3+layer4) | todo (por defecto)
--encoder_pt   ruta a 'encoder_etapa1.pt' (sale de etapa1_segmentacion.py). Carga ese encoder
               y luego entrena segun --descongelar (etapa 2).

Si no pones lr/epocas/paciencia, usa estos valores (quedan guardados en config.json):
  aleatorio : lr 1e-3 (todo), 40 epocas, paciencia 10
  imagenet  : lr cuerpo 1e-5 (layer4/layer3) o 3e-5 (todo), lr cabeza 1e-4, 20 epocas, paciencia 6

Todas las ramas deben usar ESTE script (incluida la de control) para que la comparacion sea justa.
Control (equivale a tu exp7/celda, pero con este mismo codigo y AMP):
  py -3.12 entrenar_v2.py --nombre control --descongelar layer4 --lr_backbone 1e-5 --noor mixto --seed 1

Ramas:
  py -3.12 entrenar_v2.py --nombre todo      --descongelar todo --noor mixto --seed 1
  py -3.12 entrenar_v2.py --nombre aleatorio --inicio aleatorio --descongelar todo --noor mixto --seed 1
  py -3.12 entrenar_v2.py --nombre etapa2    --encoder_pt "C:\\ruta\\encoder_etapa1.pt" --descongelar todo --noor mixto --seed 1

Prueba de 1-2 minutos (agrega al final):  --prueba_rapida

Resultados: resultados\\v2_<nombre>_seed<semilla>\\ (mismos archivos que multifuente + predicciones_test.csv).
El mejor_modelo.pt es un ResNet50 normal: sirve con prueba_asimetria.py y con --evaluar_modelo.
"""
import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models

import entrenar_modelo_oct_pytorch as base
import entrenar_multifuente as mf

# que parte del cuerpo de la red se entrena en cada opcion (la cabeza 'fc' siempre se entrena)
CAPAS = {
    "cabeza": [],
    "layer4": ["layer4"],
    "layer3": ["layer3", "layer4"],
    "todo": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
}


def construir_modelo(k, device, inicio, descongelar, encoder_pt):
    pesos = models.ResNet50_Weights.IMAGENET1K_V2 if inicio == "imagenet" else None
    m = models.resnet50(weights=pesos)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 128), nn.ReLU(),
                         nn.Dropout(0.3), nn.Linear(128, k))
    if encoder_pt:
        sd = torch.load(encoder_pt, map_location="cpu")
        sd = {n: v for n, v in sd.items() if not n.startswith("fc.")}
        res = m.load_state_dict(sd, strict=False)
        faltan = [n for n in res.missing_keys if not n.startswith("fc.")]
        print(f"Encoder cargado desde {encoder_pt} | claves del cuerpo que faltan: {len(faltan)} | "
              f"claves que sobran: {len(res.unexpected_keys)}")
        if faltan or res.unexpected_keys:
            raise SystemExit("ERROR: el encoder no coincide con ResNet50 (revisa que venga de etapa1_segmentacion.py).")
    entrenables = tuple(c + "." for c in CAPAS[descongelar])
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith("fc.") or n.startswith(entrenables)
    return m.to(device)


def parsear():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", default="rama")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--inicio", choices=["imagenet", "aleatorio"], default="imagenet")
    ap.add_argument("--descongelar", choices=list(CAPAS), default="todo")
    ap.add_argument("--encoder_pt", default=None)
    ap.add_argument("--noor", choices=["externo", "mixto", "no"], default="mixto")
    ap.add_argument("--sampler", choices=["clase", "celda"], default="celda")
    ap.add_argument("--lr_backbone", type=float, default=None)
    ap.add_argument("--lr_cabeza", type=float, default=None)
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--paciencia", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sin_amp", action="store_true", help="apaga la precision mixta (bfloat16)")
    ap.add_argument("--dataset", default=None, help="sobrescribe la carpeta dataset_final")
    ap.add_argument("--resultados", default=None, help="sobrescribe la carpeta de resultados")
    ap.add_argument("--prueba_rapida", action="store_true")
    return ap.parse_args()


def main():
    args = parsear()
    if args.dataset:
        base.DIR_ORIGINAL = args.dataset
    if args.resultados:
        base.DIR_RESULTADOS = args.resultados
    base.fijar_semillas(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_amp = device.type == "cuda" and not args.sin_amp

    # ---- valores por defecto segun el punto de partida
    aleatorio = args.inicio == "aleatorio"
    lr_b = args.lr_backbone if args.lr_backbone is not None else (
        1e-3 if aleatorio else (3e-5 if args.descongelar == "todo" else 1e-5))
    lr_c = args.lr_cabeza if args.lr_cabeza is not None else (1e-3 if aleatorio else 1e-4)
    epocas = args.epocas if args.epocas is not None else (40 if aleatorio else 20)
    paciencia = args.paciencia if args.paciencia is not None else (10 if aleatorio else 6)
    if args.prueba_rapida:
        epocas = 2
    max_b = 15 if args.prueba_rapida else None

    dsf = base.DIR_ORIGINAL
    nombres = datasets.ImageFolder(f"{dsf}/train").classes
    idx = {n: i for i, n in enumerate(nombres)}
    k = len(nombres)

    # ---- listas de imagenes (igual que entrenar_multifuente.py)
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
            tr += partes["train"]
            va += partes["val"]
            noor_test = partes["test"]
    print(f"train {len(tr)} | val {len(va)} | test interno {len(te)} | test Noor {len(noor_test)}")
    print("fuentes en train:", dict(Counter(f for _, _, f in tr)))
    print(f"inicio={args.inicio} | descongelar={args.descongelar} | lr cuerpo {lr_b:g} | lr cabeza {lr_c:g} | "
          f"epocas {epocas} | paciencia {paciencia} | amp {usar_amp} | sampler {args.sampler}")

    run_dir = Path(base.DIR_RESULTADOS) / f"v2_{args.nombre}_seed{args.seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"ERROR: {run_dir} ya existe. Cambia --nombre o --seed.")
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- datos
    train_ds = mf.MultiDS(tr, True)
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
    g1.manual_seed(args.seed)
    g2.manual_seed(args.seed + 1)
    sampler = WeightedRandomSampler(pesos, num_samples=len(tr), replacement=True, generator=g1)
    com = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=(device.type == "cuda"),
               persistent_workers=(args.workers > 0), worker_init_fn=base.worker_init)
    train_loader = DataLoader(train_ds, sampler=sampler, generator=g2, **com)
    val_loader = DataLoader(mf.MultiDS(va, False), shuffle=False, **com)
    test_loader = DataLoader(mf.MultiDS(te, False), shuffle=False, **com)

    # ---- modelo
    model = construir_modelo(k, device, args.inicio, args.descongelar, args.encoder_pt)
    n_ent = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"parametros entrenables: {n_ent / 1e6:.1f} M de {n_tot / 1e6:.1f} M")
    cuerpo = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    grupos = [{"params": model.fc.parameters(), "lr": lr_c}]
    if cuerpo:
        grupos.insert(0, {"params": cuerpo, "lr": lr_b})
    opt = torch.optim.Adam(grupos)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    criterio = base.FocalLoss(gamma=base.GAMMA_FOCAL)

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "lr_cuerpo_usado": lr_b, "lr_cabeza_usado": lr_c, "epocas_usadas": epocas,
                   "paciencia_usada": paciencia, "amp": usar_amp, "clases": nombres, "n_train": len(tr),
                   "fuentes_train": dict(Counter(f for _, _, f in tr)),
                   "parametros_entrenables": n_ent, "parametros_totales": n_tot,
                   "fecha": datetime.now().isoformat(timespec="seconds")}, f, indent=2, ensure_ascii=False)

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
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=usar_amp):
                salida = model(x)
            loss = criterio(salida.float(), y)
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
            if sin_mejora >= paciencia:
                print("Sin mejora en varias epocas: early stopping.")
                break

    # ---- evaluacion final con el mejor checkpoint
    model.load_state_dict(torch.load(ruta_mod, map_location=device))
    yt, pt, conf, _ = base.predecir(model, test_loader, device, None, max_b)
    cm = confusion_matrix(yt, pt, labels=list(range(k)))
    filas, acc, mac = base.metricas_desde_matriz(cm, nombres)
    print(f"\n--- TEST INTERNO ({int(cm.sum())} imagenes) ---")
    for f_ in filas:
        print(f"{f_['clase']:<8} n={f_['soporte']:<5} recall {f_['recall']:.2f}  F1 {f_['f1']:.2f}")
    print(f"MACRO F1 {mac['f1']:.3f} | exactitud {acc:.4f}")
    base.escribir_csv(run_dir / "predicciones_test.csv", ["ruta", "fuente", "clase_real", "clase_predicha", "confianza"],
                      [[te[i][0], te[i][2], nombres[yt[i]], nombres[pt[i]], f"{conf[i]:.4f}"] for i in range(len(yt))])
    res_noor = mf.evaluar_noor(model, noor_test, device, nombres, run_dir, max_b)

    with open(run_dir / "resumen.json", "w", encoding="utf-8") as f:
        json.dump({"mejor_epoca": mejor_ep, "test_interno": {"exactitud": acc, "macro_f1": mac["f1"],
                                                              "por_clase": filas},
                   "noor": res_noor}, f, indent=2, ensure_ascii=False)
    print(f"\nResultados en: {run_dir}")
    print(f"Siguiente: py -3.12 prueba_asimetria.py v2_{args.nombre}_seed{args.seed}")


if __name__ == "__main__":
    main()
