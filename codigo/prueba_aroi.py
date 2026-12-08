"""
prueba_aroi.py
Prueba EXTERNA con AROI (hospital que el modelo nunca vio; pacientes con AMD neovascular, Zeiss Cirrus).
Hace dos mediciones, definidas en protocolo_aroi.txt (guardalo con fecha ANTES de correr esto):

  1) QUE RESPONDE EL MODELO en los B-scans con lesion anotada (quiste, PED o SRF).
     Medida principal: proporcion clasificada como CNV. Secundaria: CNV o AMD.
  2) CUANTO DEL GRAD-CAM CAE SOBRE LA LESION, comparado con el tejido retiniano promedio.
       - enriquecimiento = densidad de Grad-CAM en la lesion / densidad en toda la retina (1 = sin preferencia)
       - punto maximo del Grad-CAM dentro de la lesion (dilatada unos pixeles), contra el azar
     Los intervalos de confianza se remuestrean POR PACIENTE (los cortes de un paciente no son independientes).

Mascaras de AROI (INFO.json): 0 sobre ILM | 1 ILM-IPL/INL | 2 IPL/INL-RPE | 3 RPE-BM | 4 bajo BM |
                              5 quiste | 6 PED | 7 SRF   (los valores en el PNG son 0, 23, 46, ... 161)

Uso (carpeta Descargas, junto a los otros scripts):
  py -3.12 prueba_aroi.py v2_todo_seed1
  py -3.12 prueba_aroi.py v2_todo_seed1 --splits test        (solo el split test de AROI)
  py -3.12 prueba_aroi.py v2_todo_seed1 --min_frac 0.005 --etiqueta sens_0005   (analisis de sensibilidad)
  py -3.12 prueba_aroi.py v2_todo_seed1 --control_exploratorio --etiqueta expl   (control EXPLORATORIO del Grad-CAM)
  py -3.12 prueba_aroi.py v2_todo_seed1 --capa layer3 --etiqueta capa3            (EXPLORATORIO: Grad-CAM mas fino)
Guarda en resultados\\<modelo>\\aroi\\ : aroi_por_imagen.csv, aroi_resumen.json y ejemplos\\*.png

Limites: solo AMD neovascular (no hay normales), un solo escaner (Cirrus, igual que OCTID), imagenes
redimensionadas a 224x224 como en el entrenamiento. Es una prueba parcial, no una validacion clinica.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion
from torchvision import datasets

import entrenar_modelo_oct_pytorch as base
import entrenar_multifuente as mf

DIR_AROI = Path(r"C:\Users\USER\Descargas\datasets_raw\aroi\AROI")
PASO = 23                                   # los valores del PNG son multiplos de 23
LESION = {5: "quiste", 6: "PED", 7: "SRF"}
RETINA = {1, 2, 3, 5, 6, 7}                 # capas retinianas + lesiones (que estan dentro de la retina)


# ------------------------------------------------------------------ utilidades (sin torch)
def decodificar(mascara):
    """Devuelve la mascara con indices 0..7 (acepta valores 0,23,...,161 o ya indices)."""
    v = np.asarray(mascara)
    if v.ndim == 3:
        v = v[..., 0]
    idx = v.astype(np.int64) if v.max() <= 7 else np.rint(v / PASO).astype(np.int64)
    return np.clip(idx, 0, 7)


def metricas_cam(cam, idx, dilatacion=8):
    """cam: (H,W) >= 0. idx: indices de la mascara (H,W). Devuelve dict o None si no aplica."""
    les = np.isin(idx, list(LESION))
    ret = np.isin(idx, list(RETINA))
    total = float(cam.sum())
    if total <= 0 or les.sum() == 0 or ret.sum() == 0:
        return None
    cam = cam / total
    e_les, e_ret = float(cam[les].sum()), float(cam[ret].sum())
    a_les, a_ret = float(les.mean()), float(ret.mean())
    enr = (e_les / a_les) / (e_ret / a_ret) if e_ret > 0 else float("nan")
    y, x = np.unravel_index(np.argmax(cam), cam.shape)
    cerca = binary_dilation(les, iterations=dilatacion)
    return {"enriquecimiento": enr, "punto_en_lesion": bool(cerca[y, x]),
            "azar_punto": float(cerca[ret].mean())}


def ic_por_paciente(pacientes, valores, estadistico, n_boot=2000, semilla=1):
    """IC 95% remuestreando pacientes completos."""
    pacientes = np.asarray(pacientes)
    valores = np.asarray(valores, dtype=float)
    ids = np.unique(pacientes)
    por = {p: valores[pacientes == p] for p in ids}
    rng = np.random.default_rng(semilla)
    est = []
    for _ in range(n_boot):
        v = np.concatenate([por[p] for p in rng.choice(ids, size=len(ids), replace=True)])
        v = v[~np.isnan(v)]
        est.append(estadistico(v) if len(v) else np.nan)
    lo, hi = np.nanpercentile(est, [2.5, 97.5])
    return float(lo), float(hi)


def guardar_ejemplo(ruta, im, cam, idx):
    """Panel: original | original con contorno de la lesion | Grad-CAM con contorno."""
    img = np.array(im.convert("RGB").resize((idx.shape[1], idx.shape[0]))).astype(np.float32)
    les = np.isin(idx, list(LESION))
    borde = les & ~binary_erosion(les)
    c = cam / (cam.max() + 1e-8)
    calor = np.zeros_like(img)
    calor[..., 0] = 255 * c
    calor[..., 1] = 255 * np.clip(2 * c - 1, 0, 1)
    sup = (0.55 * img + 0.45 * calor).astype(np.uint8)
    con_borde = img.astype(np.uint8).copy()
    con_borde[borde] = (0, 255, 0)
    sup[borde] = (0, 255, 0)
    panel = np.concatenate([img.astype(np.uint8), con_borde, sup], axis=1)
    Image.fromarray(panel).resize((panel.shape[1] * 2, panel.shape[0] * 2), Image.NEAREST).save(ruta)


def listar(splits):
    items = []
    for sp in splits:
        for p in sorted((DIR_AROI / sp / "bscan").glob("*.png")):
            m = DIR_AROI / sp / "semseg" / p.name
            if m.exists():
                items.append((sp, p, m))
            else:
                print(f"AVISO: {p.name} no tiene mascara; se omite")
    return items


# ------------------------------------------------------------------ Grad-CAM
class GradCAM:
    def __init__(self, model, capa="layer4"):
        self.model = model
        self.act = None
        self.grad = None
        getattr(model, capa).register_forward_hook(self._hook)

    def _hook(self, modulo, entrada, salida):
        self.act = salida
        salida.register_hook(self._guardar_grad)

    def _guardar_grad(self, g):
        self.grad = g

    def __call__(self, x, clase=None):
        self.model.zero_grad(set_to_none=True)
        salida = self.model(x)
        probs = torch.softmax(salida.detach(), 1)[0]
        pred = int(probs.argmax())
        salida[0, pred if clase is None else clase].backward()
        pesos = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((pesos * self.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        return cam.detach().cpu().numpy(), probs.cpu().numpy(), pred


# ------------------------------------------------------------------ principal
def main():
    global DIR_AROI
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo", help="carpeta en resultados, ej. v2_todo_seed1")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--min_frac", type=float, default=0.002,
                    help="fraccion minima de la imagen con lesion para contar como 'con lesion'")
    ap.add_argument("--dilatacion", type=int, default=8, help="pixeles (a 224x224) para el punto maximo")
    ap.add_argument("--clase_cam", choices=["predicha", "CNV"], default="predicha")
    ap.add_argument("--ejemplos", type=int, default=24)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--aroi", default=None, help="sobrescribe la carpeta AROI")
    ap.add_argument("--capa", choices=["layer4", "layer3"], default="layer4",
                    help="EXPLORATORIO: capa del Grad-CAM (layer3 da un mapa de 14x14 en vez de 7x7)")
    ap.add_argument("--tam", type=int, default=224,
                    help="EXPLORATORIO: tamano de entrada (el modelo se entreno a 224; 448 da un mapa mas fino)")
    ap.add_argument("--etiqueta", default="",
                    help="sufijo de la carpeta de salida, para correr variantes sin sobrescribir (ej. sens_0005)")
    ap.add_argument("--control_exploratorio", action="store_true",
                    help="EXPLORATORIO (no esta en el protocolo): repite el Grad-CAM contra la mascara de OTRO paciente")
    args = ap.parse_args()
    if args.aroi:
        DIR_AROI = Path(args.aroi)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nombres = datasets.ImageFolder(f"{base.DIR_ORIGINAL}/train").classes
    idx_cl = {n: i for i, n in enumerate(nombres)}
    model = mf.construir_modelo(len(nombres), device)
    model.load_state_dict(torch.load(Path(base.DIR_RESULTADOS) / args.modelo / "mejor_modelo.pt",
                                     map_location=device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)                  # necesario para que Grad-CAM tenga gradientes
    gc = GradCAM(model, args.capa)
    objetivo = idx_cl["CNV"] if args.clase_cam == "CNV" else None

    items = listar(args.splits)
    if not items:
        raise SystemExit(f"ERROR: no hay imagenes en {DIR_AROI} (splits {args.splits})")
    vistos = set()
    for _, _, rm in items[:30]:
        vistos |= set(np.unique(np.array(Image.open(rm))).tolist())
    print(f"Modelo: {args.modelo} | imagenes AROI: {len(items)} | valores en las primeras mascaras: {sorted(vistos)}")
    if not vistos <= {0, 23, 46, 69, 92, 115, 138, 161} and max(vistos) > 7:
        print("AVISO: hay valores inesperados en las mascaras; revisa INFO.json antes de confiar en los resultados")

    tam = args.tam
    dilat = max(1, round(args.dilatacion * tam / 224))
    redim = T.Resize((tam, tam))
    norm = T.Normalize(base.NORM_MEAN, base.NORM_STD)
    filas, candidatos = [], []
    for k, (sp, ruta, rmask) in enumerate(items):
        idx_full = decodificar(np.array(Image.open(rmask)))
        frac = float(np.isin(idx_full, list(LESION)).mean())
        im = mf.cargar(str(ruta))
        x = norm(TF.to_tensor(redim(im))).unsqueeze(0).to(device)
        cam, probs, pred = gc(x, clase=objetivo)
        idx224 = np.array(Image.fromarray(idx_full.astype(np.uint8)).resize((tam, tam), Image.NEAREST))
        con_les = frac >= args.min_frac
        met = metricas_cam(cam, idx224, dilat) if con_les else None
        fila = {"split": sp, "paciente": ruta.stem.split("_")[0], "archivo": ruta.name, "frac_lesion": f"{frac:.5f}",
                "con_lesion": int(con_les), "prediccion": nombres[pred]}
        fila.update({f"p_{n}": f"{probs[i]:.4f}" for i, n in enumerate(nombres)})
        if met:
            fila.update({"enriquecimiento": f"{met['enriquecimiento']:.4f}",
                         "punto_en_lesion": int(met["punto_en_lesion"]), "azar_punto": f"{met['azar_punto']:.4f}"})
            candidatos.append((k, im, cam, idx224, ruta.name))
        filas.append(fila)
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(items)}")

    salida = Path(base.DIR_RESULTADOS) / args.modelo / ("aroi" + (f"_{args.etiqueta}" if args.etiqueta else ""))
    (salida / "ejemplos").mkdir(parents=True, exist_ok=True)
    campos = list(filas[0].keys())
    for f in filas:
        for c in ("enriquecimiento", "punto_en_lesion", "azar_punto"):
            f.setdefault(c, "")
    campos = list(dict.fromkeys(campos + ["enriquecimiento", "punto_en_lesion", "azar_punto"]))
    with open(salida / "aroi_por_imagen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)
    random.Random(1).shuffle(candidatos)
    for k, im, cam, idx224, nombre in candidatos[:args.ejemplos]:
        guardar_ejemplo(salida / "ejemplos" / f"ej_{k:04d}_{nombre}", im, cam, idx224)

    # ---------------- resumen
    pac = np.array([f["paciente"] for f in filas])
    con = np.array([f["con_lesion"] for f in filas]) == 1
    pred = np.array([f["prediccion"] for f in filas])
    print(f"\n=== AROI | {len(filas)} B-scans de {len(set(pac))} pacientes | con lesion anotada: {int(con.sum())} "
          f"({len(set(pac[con]))} pacientes) | sin lesion: {int((~con).sum())} ===")
    resumen = {"modelo": args.modelo, "n_bscans": len(filas), "n_pacientes": len(set(pac)),
               "n_con_lesion": int(con.sum()), "min_frac": args.min_frac, "splits": args.splits}

    def linea(nombre_m, indicador):
        ic = ic_por_paciente(pac[con], indicador, np.mean, args.n_boot)
        m = float(np.mean(indicador))
        print(f"  {nombre_m:<34} {m:6.1%}   IC95% por paciente [{ic[0]:.1%} - {ic[1]:.1%}]")
        return {"valor": m, "ic95": list(ic)}

    print("\n1) Respuesta del modelo en B-scans CON lesion:")
    resumen["principal_CNV"] = linea("PRINCIPAL: clasificadas como CNV", (pred[con] == "CNV").astype(float))
    resumen["secundaria_CNV_o_AMD"] = linea("secundaria: CNV o AMD", np.isin(pred[con], ["CNV", "AMD"]).astype(float))
    print("  reparto completo (con lesion / sin lesion):")
    for n in nombres:
        a = float((pred[con] == n).mean())
        b = float((pred[~con] == n).mean()) if (~con).any() else float("nan")
        print(f"    {n:<8} {a:6.1%}   /  {b:6.1%}")
    resumen["reparto_con_lesion"] = {n: float((pred[con] == n).mean()) for n in nombres}

    cam_ok = np.array([f["enriquecimiento"] != "" for f in filas])
    if cam_ok.any():
        enr = np.array([float(f["enriquecimiento"]) for f, o in zip(filas, cam_ok) if o])
        pun = np.array([float(f["punto_en_lesion"]) for f, o in zip(filas, cam_ok) if o])
        azar = np.array([float(f["azar_punto"]) for f, o in zip(filas, cam_ok) if o])
        pc = pac[cam_ok]
        ic_e = ic_por_paciente(pc, enr, np.nanmedian, args.n_boot)
        ic_p = ic_por_paciente(pc, pun, np.mean, args.n_boot)
        print(f"\n2) Grad-CAM sobre la lesion ({int(cam_ok.sum())} B-scans; clase del CAM: {args.clase_cam}):")
        print(f"  enriquecimiento (mediana; 1 = sin preferencia)  {np.nanmedian(enr):5.2f}   "
              f"IC95% [{ic_e[0]:.2f} - {ic_e[1]:.2f}] | B-scans con enriquecimiento > 1: {np.nanmean(enr > 1):.1%}")
        print(f"  punto maximo dentro de la lesion                {pun.mean():6.1%}   "
              f"IC95% [{ic_p[0]:.1%} - {ic_p[1]:.1%}] | por azar se esperaria {azar.mean():.1%}")
        resumen["gradcam"] = {"enriquecimiento_mediana": float(np.nanmedian(enr)), "ic95": list(ic_e),
                              "punto_en_lesion": float(pun.mean()), "ic95_punto": list(ic_p),
                              "azar_punto": float(azar.mean()), "clase_cam": args.clase_cam}
        if args.control_exploratorio and len(set(pc)) > 1:
            rng = random.Random(7)
            enr_n, pun_n, pac_n = [], [], []
            for k, _, cam, _, _ in candidatos:
                otros = [c for c in candidatos if filas[c[0]]["paciente"] != filas[k]["paciente"]]
                m = metricas_cam(cam, rng.choice(otros)[3], dilat)
                if m:
                    enr_n.append(m["enriquecimiento"])
                    pun_n.append(float(m["punto_en_lesion"]))
                    pac_n.append(filas[k]["paciente"])
            enr_n, pun_n = np.array(enr_n), np.array(pun_n)
            ic_en = ic_por_paciente(pac_n, enr_n, np.nanmedian, args.n_boot)
            ic_pn = ic_por_paciente(pac_n, pun_n, np.mean, args.n_boot)
            print("\n   CONTROL EXPLORATORIO (no esta en el protocolo): el mismo Grad-CAM contra la mascara de OTRO paciente.")
            print("   Si el modelo solo mirara la zona central de la macula, aqui tambien saldria > 1.")
            print(f"   enriquecimiento (mediana)    {np.nanmedian(enr_n):5.2f}   IC95% [{ic_en[0]:.2f} - {ic_en[1]:.2f}]"
                  f"   (con la mascara real: {np.nanmedian(enr):.2f})")
            print(f"   punto maximo en la 'lesion'  {pun_n.mean():6.1%}   IC95% [{ic_pn[0]:.1%} - {ic_pn[1]:.1%}]"
                  f"   (con la mascara real: {pun.mean():.1%})")
            resumen["control_exploratorio_mascara_otro_paciente"] = {
                "enriquecimiento_mediana": float(np.nanmedian(enr_n)), "ic95": list(ic_en),
                "punto_en_lesion": float(pun_n.mean()), "ic95_punto": list(ic_pn)}
    with open(salida / "aroi_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(f"\nDetalle en: {salida}")
    print("Revisa algunos paneles de 'ejemplos' (original | contorno verde de la lesion | Grad-CAM).")
    print("Recuerda: solo AMD neovascular, un escaner (Cirrus), sin normales. Prueba parcial.")


if __name__ == "__main__":
    main()
