"""
evaluar_modelo.py
Evaluacion de tipo "prueba diagnostica" de una corrida ya entrenada, sobre el conjunto de test.
Calcula por clase (uno contra el resto): sensibilidad, especificidad, VPP, VPN, F1 y AUC-ROC,
mas exactitud y promedios macro, con IC 95% por BOOTSTRAP AGRUPADO POR PACIENTE (las imagenes de
un mismo paciente no se tratan como independientes).

Ademas repite el analisis SOLO con imagenes de Kermany y SOLO con imagenes de OCTDL. Asi se quita la
ventaja de reconocer la fuente: el AUC de una clase exclusiva de una base (AMD, ERM, RVO en OCTDL; CNV,
DRUSEN en Kermany) calculado contra todo el test esta inflado, y dentro de cada fuente no lo esta.

NOTA sobre VPP/VPN: dependen de la proporcion de cada clase en el test (que NO es la prevalencia
clinica real); en el paper se reportan como propiedades del conjunto de prueba.

Uso:  py -3.12 evaluar_modelo.py exp7_seed1
      py -3.12 evaluar_modelo.py exp7_seed1 2000      (2000 remuestreos en vez de 1000)

Requiere que exista resultados\\<corrida>\\mejor_modelo.pt y config.json (los crea el entrenador).
Guarda: probabilidades_test.csv, evaluacion_diagnostica.csv, evaluacion_por_fuente.csv y
evaluacion_diagnostica.json.
"""

import csv
import json
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=RuntimeWarning)

RESULTADOS = Path(r"C:\Users\USER\Descargas\resultados")
SEMILLA_BOOT = 12345


# ---------------------------------------------------------------- calculo (sin torch)
def id_paciente(ruta) -> str:
    """Kermany: CLASE-ID-N (con guion). OCTDL: etiqueta_id_n (con guion bajo)."""
    stem = Path(ruta).stem
    if "-" in stem:
        m = re.match(r"^[A-Za-z]+-(\d+)-\d+", stem)
        return "K" + (m.group(1) if m else stem)
    partes = stem.split("_")
    return "O" + (partes[1] if len(partes) > 1 else stem)


def matriz(y, p, k):
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def metricas_cm(cm):
    n = cm.sum()
    tp = np.diag(cm).astype(float)
    fn = cm.sum(1) - tp
    fp = cm.sum(0) - tp
    tn = n - tp - fn - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "sens": np.where(tp + fn > 0, tp / (tp + fn), np.nan),
            "esp": np.where(tn + fp > 0, tn / (tn + fp), np.nan),
            "ppv": np.where(tp + fp > 0, tp / (tp + fp), np.nan),
            "npv": np.where(tn + fn > 0, tn / (tn + fn), np.nan),
            "f1": np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan),
            "exactitud": tp.sum() / n,
        }


def auc_por_clase(y, probs, k):
    out = np.full(k, np.nan)
    for c in range(k):
        pos = y == c
        if pos.any() and (~pos).any():
            out[c] = roc_auc_score(pos, probs[:, c])
    return out


def evaluar(y, p, probs, k):
    cm = matriz(y, p, k)
    m = metricas_cm(cm)
    ausentes = cm.sum(1) == 0          # clases sin imagenes reales en este subconjunto
    for clave in ("sens", "esp", "ppv", "npv", "f1"):
        m[clave][ausentes] = np.nan
    m["auc"] = auc_por_clase(y, probs, k)
    m["macro_f1"] = float(np.nanmean(m["f1"]))
    m["macro_sens"] = float(np.nanmean(m["sens"]))
    m["macro_esp"] = float(np.nanmean(m["esp"]))
    m["macro_auc"] = float(np.nanmean(m["auc"]))
    return m


def bootstrap_por_paciente(y, p, probs, clusters, k, B, semilla=SEMILLA_BOOT):
    """Remuestrea PACIENTES completos con reemplazo. Devuelve {estadistico: (inf, sup)}."""
    rng = np.random.default_rng(semilla)
    indices = defaultdict(list)
    for i, c in enumerate(clusters):
        indices[c].append(i)
    grupos = [np.array(v) for v in indices.values()]
    m = len(grupos)
    muestras = defaultdict(list)
    for _ in range(B):
        sel = rng.integers(0, m, m)
        idx = np.concatenate([grupos[j] for j in sel])
        r = evaluar(y[idx], p[idx], probs[idx], k)
        for clave in ("exactitud", "macro_f1", "macro_sens", "macro_esp", "macro_auc"):
            muestras[clave].append(r[clave])
        for nombre in ("sens", "esp", "ppv", "npv", "f1", "auc"):
            for c in range(k):
                muestras[f"{nombre}_{c}"].append(r[nombre][c])
    ic = {}
    for clave, vals in muestras.items():
        v = np.array(vals, dtype=float)
        if np.isnan(v).all():
            ic[clave] = (float("nan"), float("nan"))
        else:
            ic[clave] = tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5]))
    return ic, m


# ---------------------------------------------------------------- probabilidades (usa torch)
def calcular_probabilidades(run: Path, cfg: dict, destino: Path):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, models

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path.cwd()))
    import entrenar_modelo_oct_pytorch as E

    nombres = cfg["clases"]
    k = len(nombres)
    _, transform_eval = E.construir_transforms(cfg["preset"]["aug"])
    test_ds = datasets.ImageFolder(f"{cfg['preset']['dataset']}/test", transform=transform_eval)
    if test_ds.classes != nombres:
        raise SystemExit(f"ERROR: las clases del test {test_ds.classes} no coinciden con {nombres}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 128), nn.ReLU(),
                             nn.Dropout(0.3), nn.Linear(128, k))
    model.load_state_dict(torch.load(run / "mejor_modelo.pt", map_location=device))
    model = model.to(device).eval()

    loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    todas = []
    with torch.no_grad():
        for imgs, _ in loader:
            todas.append(torch.softmax(model(imgs.to(device)), dim=1).cpu().numpy())
    probs = np.concatenate(todas)

    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ruta", "clase_real"] + [f"prob_{c}" for c in nombres])
        for (ruta, lab), pr in zip(test_ds.samples, probs):
            w.writerow([ruta, nombres[lab]] + [f"{x:.6f}" for x in pr])
    print(f"Probabilidades guardadas en: {destino}")


def leer_probabilidades(ruta_csv: Path, nombres):
    rutas, ys, probs = [], [], []
    with open(ruta_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rutas.append(r["ruta"])
            ys.append(nombres.index(r["clase_real"]))
            probs.append([float(r[f"prob_{c}"]) for c in nombres])
    return rutas, np.array(ys), np.array(probs)


# ---------------------------------------------------------------- principal
def fmt(x, ic, d=3):
    return f"{x:.{d}f} [{ic[0]:.{d}f}-{ic[1]:.{d}f}]"


MET = ("sens", "esp", "ppv", "npv", "f1", "auc")


def reportar(titulo, y, p, probs, clusters, nombres, B):
    k = len(nombres)
    est = evaluar(y, p, probs, k)
    ic, n_grupos = bootstrap_por_paciente(y, p, probs, clusters, k, B)
    n_por_clase = np.bincount(y, minlength=k)
    print(f"\n--- {titulo} | n={len(y)} | IC 95% bootstrap por paciente ({n_grupos} grupos) ---")
    print(f"{'clase':<8}{'n':>6}  {'sensibilidad':<20}{'especificidad':<20}{'VPP':<20}{'VPN':<20}{'AUC':<20}")
    filas = []
    for c, nombre in enumerate(nombres):
        if n_por_clase[c] == 0:
            continue
        print(f"{nombre:<8}{n_por_clase[c]:>6}  "
              f"{fmt(est['sens'][c], ic[f'sens_{c}']):<20}{fmt(est['esp'][c], ic[f'esp_{c}']):<20}"
              f"{fmt(est['ppv'][c], ic[f'ppv_{c}']):<20}{fmt(est['npv'][c], ic[f'npv_{c}']):<20}"
              f"{fmt(est['auc'][c], ic[f'auc_{c}']):<20}")
        filas.append([nombre, int(n_por_clase[c])] + sum(
            ([f"{est[m][c]:.4f}", f"{ic[f'{m}_{c}'][0]:.4f}", f"{ic[f'{m}_{c}'][1]:.4f}"] for m in MET), []))
    print(f"Exactitud:                 {fmt(est['exactitud'], ic['exactitud'], 4)}")
    print(f"F1 macro (clases presentes):      {fmt(est['macro_f1'], ic['macro_f1'])}")
    print(f"Sensibilidad macro:               {fmt(est['macro_sens'], ic['macro_sens'])}")
    print(f"Especificidad macro:              {fmt(est['macro_esp'], ic['macro_esp'])}")
    print(f"AUC macro:                        {fmt(est['macro_auc'], ic['macro_auc'])}")
    return est, ic, n_grupos, filas


def resumen_macro(est, ic, n):
    return {"n": int(n),
            "exactitud": [est["exactitud"], *ic["exactitud"]],
            "macro_f1": [est["macro_f1"], *ic["macro_f1"]],
            "macro_sensibilidad": [est["macro_sens"], *ic["macro_sens"]],
            "macro_especificidad": [est["macro_esp"], *ic["macro_esp"]],
            "macro_auc": [est["macro_auc"], *ic["macro_auc"]]}


def main():
    corrida = sys.argv[1] if len(sys.argv) > 1 else "exp7_seed1"
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    run = RESULTADOS / corrida
    with open(run / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    nombres = cfg["clases"]

    ruta_prob = run / "probabilidades_test.csv"
    if not ruta_prob.exists():
        print("Calculando probabilidades del test (1-3 minutos)...")
        calcular_probabilidades(run, cfg, ruta_prob)
    rutas, y, probs = leer_probabilidades(ruta_prob, nombres)
    p = probs.argmax(1)
    clusters = [id_paciente(r) for r in rutas]
    print(f"Corrida: {corrida} | imagenes de test: {len(y)} | pacientes distintos (IDs): {len(set(clusters))}")

    acc_aqui = float((y == p).mean())
    try:
        with open(run / "resumen.json", encoding="utf-8") as f:
            acc_resumen = json.load(f)["test"]["exactitud"]
        print(f"Control: exactitud aqui {acc_aqui:.4f} | en el entrenamiento {acc_resumen:.4f}")
        if abs(acc_aqui - acc_resumen) > 0.001:
            print("  (diferencia pequena, esperable por redondeo numerico de la GPU con otro tamano de lote;"
                  " para el paper se usa esta evaluacion, calculada desde las probabilidades guardadas)")
    except (OSError, KeyError):
        pass

    print(f"Bootstrap agrupado por paciente: {B} remuestreos por analisis (puede tardar varios minutos)...")
    est, ic, n_grupos, filas = reportar("EVALUACION DIAGNOSTICA (uno contra el resto), todo el test",
                                        y, p, probs, clusters, nombres, B)
    print("\nVPP y VPN dependen de la proporcion de clases del test; no son prevalencias clinicas.")

    encabezado = ["clase", "n"] + [f"{m}{s}" for m in MET for s in ("", "_ic_inf", "_ic_sup")]
    with open(run / "evaluacion_diagnostica.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(encabezado)
        w.writerows(filas)

    por_fuente, filas_fuente = {}, []
    for etiqueta, letra in (("Kermany", "K"), ("OCTDL", "O")):
        m = np.array([c.startswith(letra) for c in clusters])
        if not m.any():
            continue
        est_f, ic_f, ng_f, filas_f = reportar(
            f"SOLO imagenes de {etiqueta} (sin la ventaja de reconocer la fuente)",
            y[m], p[m], probs[m], [c for c, mm in zip(clusters, m) if mm], nombres, B)
        filas_fuente += [[etiqueta] + fila for fila in filas_f]
        por_fuente[etiqueta] = resumen_macro(est_f, ic_f, m.sum())
    with open(run / "evaluacion_por_fuente.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fuente"] + encabezado)
        w.writerows(filas_fuente)

    with open(run / "evaluacion_diagnostica.json", "w", encoding="utf-8") as f:
        json.dump({"corrida": corrida, "grupos_bootstrap": n_grupos, "remuestreos": B,
                   **resumen_macro(est, ic, len(y)), "por_fuente": por_fuente}, f, indent=2)
    print(f"\nGuardado en: {run}")
    print("  evaluacion_diagnostica.csv | evaluacion_por_fuente.csv | evaluacion_diagnostica.json")


if __name__ == "__main__":
    main()
