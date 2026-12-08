"""
prueba_oclusion.py
Prueba de OCLUSION con AROI: ¿cambia el diagnostico del modelo cuando se BORRA la lesion que el especialista marco?

Para cada B-scan con lesion anotada (quiste, PED o SRF) se hacen tres versiones de la imagen (a 224x224):
  1) original
  2) SIN LESION: los pixeles de la lesion (dilatados unos pixeles) se rellenan con el promedio suavizado de los
     vecinos sanos
  3) CONTROL: se borra, igual que en (2), una zona con LA MISMA FORMA Y TAMANO, pero desplazada a otro lugar de la
     retina sana (sin tocar la lesion)
El control es indispensable: tapar cualquier area ya cambia la imagen. Lo que importa es la DIFERENCIA entre borrar
la lesion y borrar un area igual en otro sitio.

Medida principal: caida de la probabilidad de CNV al borrar la lesion MENOS la caida al borrar el control
(pareada por imagen; IC95% remuestreando pacientes). Secundarias: cambio de clase, paso a NORMAL, por tamano.

Como leerla:
  - diferencia positiva con IC que excluye 0: la zona de la lesion pesa mas que un area igual de retina sana.
  - diferencia cercana a 0: no se puede decir. NO prueba que el modelo use atajos: la AMD neovascular tiene otros
    signos que no se borran (drusas, epitelio pigmentario, engrosamiento).
  - borrar la lesion no tiene por que dar NORMAL: la retina sigue mostrando enfermedad.
Limite: el relleno es suave y sin el moteado (speckle) del OCT; el control usa exactamente el mismo relleno.

Usar SOLO modelos que nunca vieron AROI (v2_todo, v2_control, exp7_seed2). Los de la etapa 2 usaron AROI train y val.

Uso (carpeta Descargas, junto a prueba_aroi.py):
  py -3.12 prueba_oclusion.py v2_todo_seed1
Guarda en resultados\\<modelo>\\oclusion\\ : oclusion_por_imagen.csv, oclusion_resumen.json y ejemplos\\*.png
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter
from torchvision import datasets

import entrenar_modelo_oct_pytorch as base
import entrenar_multifuente as mf
import prueba_aroi as pa

CAPAS_RETINA = (1, 2, 3)          # ILM-IPL/INL, IPL/INL-RPE, RPE-BM (sin lesiones)


# ------------------------------------------------------------------ utilidades (sin torch)
def rellenar(img, borrar, sigmas=(3, 6, 12, 24, 48, 96)):
    """Reemplaza los pixeles 'borrar' (True) por el promedio gaussiano normalizado de los vecinos NO borrados."""
    if img.ndim == 3:
        return np.stack([rellenar(img[..., c], borrar, sigmas) for c in range(img.shape[2])], axis=-1)
    out = img.astype(np.float64).copy()
    valido = ~borrar
    if not valido.any():
        return out.astype(img.dtype)
    for s in sigmas:
        if valido.all():
            break
        num = gaussian_filter(np.where(valido, out, 0.0), s)
        den = gaussian_filter(valido.astype(np.float64), s)
        nuevo = (~valido) & (den > 1e-4)
        out[nuevo] = num[nuevo] / den[nuevo]
        valido = valido | nuevo
    if not valido.all():
        out[~valido] = out[valido].mean()
    return out.astype(img.dtype)


def mascara_control(lesion, retina_sana, rng, intentos=300, min_en_retina=0.9):
    """Misma forma y tamano que 'lesion', desplazada a otro lugar de la retina sana. None si no encuentra sitio."""
    ys, xs = np.nonzero(lesion)
    if len(ys) == 0:
        return None
    H, W = lesion.shape
    for _ in range(intentos):
        dy = int(rng.integers(-ys.min(), H - ys.max()))
        dx = int(rng.integers(-xs.min(), W - xs.max()))
        if dy == 0 and dx == 0:
            continue
        ny, nx = ys + dy, xs + dx
        if lesion[ny, nx].any():                    # no debe tocar la lesion
            continue
        if retina_sana[ny, nx].mean() < min_en_retina:
            continue
        m = np.zeros_like(lesion)
        m[ny, nx] = True
        return m
    return None


def procesar(arr, idx, predecir_fn, indice_cnv, indice_normal, dilatar, min_retina_control, rng):
    """arr: (H,W,3) float en [0,1]; idx: indices de mascara (H,W). Devuelve dict o None si no hay lesion."""
    les = np.isin(idx, list(pa.LESION))
    if not les.any():
        return None
    les_d = binary_dilation(les, iterations=dilatar) if dilatar > 0 else les
    sana = np.isin(idx, CAPAS_RETINA) & ~les_d
    ctrl = mascara_control(les_d, sana, rng, min_en_retina=min_retina_control)
    imgs = [arr, rellenar(arr, les_d)]
    if ctrl is not None:
        imgs.append(rellenar(arr, ctrl))
    p = predecir_fn(imgs)
    res = {"p_cnv": [float(p[i][indice_cnv]) for i in range(len(p))],
           "p_normal": [float(p[i][indice_normal]) for i in range(len(p))],
           "pred": [int(np.argmax(p[i])) for i in range(len(p))],
           "control_valido": ctrl is not None, "_mascaras": (les_d, ctrl, imgs)}
    return res


def guardar_panel(ruta, arr, imagenes, les_d, ctrl):
    def u8(a):
        return (np.clip(a, 0, 1) * 255).astype(np.uint8)

    def borde(m):
        return m & ~binary_erosion(m)
    orig = u8(arr).copy()
    orig[borde(les_d)] = (0, 255, 0)
    sin = u8(imagenes[1]).copy()
    paneles = [orig, sin]
    if ctrl is not None:
        c = u8(imagenes[2]).copy()
        c[borde(ctrl)] = (255, 255, 0)
        paneles.append(c)
    panel = np.concatenate(paneles, axis=1)
    Image.fromarray(panel).resize((panel.shape[1] * 2, panel.shape[0] * 2), Image.NEAREST).save(ruta)


def resumir(filas, n_boot=2000):
    """filas: lista de dicts con paciente, frac, p_cnv(3), pred(3), p_normal(3), indices cnv/normal."""
    v = [f for f in filas if f["control_valido"]]
    pac = np.array([f["paciente"] for f in v])
    d_les = np.array([f["p_cnv"][0] - f["p_cnv"][1] for f in v])
    d_ctl = np.array([f["p_cnv"][0] - f["p_cnv"][2] for f in v])
    dif = d_les - d_ctl
    out = {"n_con_lesion": len(filas), "n_con_control": len(v), "n_pacientes": len(set(pac))}

    def ic(vals):
        lo, hi = pa.ic_por_paciente(pac, vals, np.mean, n_boot)
        return float(np.mean(vals)), [lo, hi]
    out["p_cnv_original"] = float(np.mean([f["p_cnv"][0] for f in v]))
    out["p_cnv_sin_lesion"] = float(np.mean([f["p_cnv"][1] for f in v]))
    out["p_cnv_sin_control"] = float(np.mean([f["p_cnv"][2] for f in v]))
    out["caida_lesion"], out["caida_lesion_ic"] = ic(d_les)
    out["caida_control"], out["caida_control_ic"] = ic(d_ctl)
    out["diferencia_principal"], out["diferencia_ic"] = ic(dif)
    # cambio de clase, solo en las que el modelo clasificaba como CNV
    cnv = [f for f in v if f["pred"][0] == f["cnv"]]
    if cnv:
        out["n_clasificadas_cnv"] = len(cnv)
        out["cambia_clase_lesion"] = float(np.mean([f["pred"][1] != f["cnv"] for f in cnv]))
        out["cambia_clase_control"] = float(np.mean([f["pred"][2] != f["cnv"] for f in cnv]))
        out["a_normal_lesion"] = float(np.mean([f["pred"][1] == f["normal"] for f in cnv]))
        out["a_normal_control"] = float(np.mean([f["pred"][2] == f["normal"] for f in cnv]))
    # por tamano (terciles de la fraccion de lesion)
    fr = np.array([f["frac"] for f in v])
    cortes = np.quantile(fr, [1 / 3, 2 / 3])
    grupo = np.digitize(fr, cortes)
    out["por_tamano"] = {}
    for g, nombre in enumerate(("pequena", "mediana", "grande")):
        m = grupo == g
        if m.sum() > 1 and len(set(pac[m])) > 1:
            lo, hi = pa.ic_por_paciente(pac[m], dif[m], np.mean, n_boot)
            out["por_tamano"][nombre] = {"n": int(m.sum()), "diferencia": float(dif[m].mean()), "ic": [lo, hi]}
    out["cortes_tamano"] = [float(cortes[0]), float(cortes[1])]
    return out


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo", help="carpeta en resultados, ej. v2_todo_seed1")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--min_frac", type=float, default=0.002)
    ap.add_argument("--dilatar", type=int, default=2, help="pixeles (a 224x224) que se agrandan las mascaras")
    ap.add_argument("--min_retina_control", type=float, default=0.9)
    ap.add_argument("--ejemplos", type=int, default=16)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--aroi", default=None)
    args = ap.parse_args()
    if args.aroi:
        pa.DIR_AROI = Path(args.aroi)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nombres = datasets.ImageFolder(f"{base.DIR_ORIGINAL}/train").classes
    i_cnv, i_normal = nombres.index("CNV"), nombres.index("NORMAL")
    model = mf.construir_modelo(len(nombres), device)
    model.load_state_dict(torch.load(Path(base.DIR_RESULTADOS) / args.modelo / "mejor_modelo.pt", map_location=device))
    model.eval()
    norm = T.Normalize(base.NORM_MEAN, base.NORM_STD)
    tam = mf.IMG
    redim = T.Resize((tam, tam))

    def predecir_fn(imgs):
        x = torch.stack([norm(torch.from_numpy(np.ascontiguousarray(i.transpose(2, 0, 1))).float()) for i in imgs])
        with torch.no_grad():
            return torch.softmax(model(x.to(device)), 1).cpu().numpy()

    items = pa.listar(args.splits)
    if not items:
        raise SystemExit(f"ERROR: no hay imagenes en {pa.DIR_AROI}")
    salida = Path(base.DIR_RESULTADOS) / args.modelo / "oclusion"
    (salida / "ejemplos").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    paso = max(1, len(items) // max(1, args.ejemplos))
    filas, guardados, sin_control = [], 0, 0
    for k, (sp, ruta, rmask) in enumerate(items):
        idx_full = pa.decodificar(np.array(Image.open(rmask)))
        frac = float(np.isin(idx_full, list(pa.LESION)).mean())
        if frac < args.min_frac:
            continue
        arr = np.asarray(redim(mf.cargar(str(ruta))), dtype=np.float32) / 255.0
        idx = np.array(Image.fromarray(idx_full.astype(np.uint8)).resize((tam, tam), Image.NEAREST))
        r = procesar(arr, idx, predecir_fn, i_cnv, i_normal, args.dilatar, args.min_retina_control, rng)
        if r is None:
            continue
        les_d, ctrl, imgs = r.pop("_mascaras")
        if not r["control_valido"]:
            sin_control += 1
        r.update({"paciente": ruta.stem.split("_")[0], "archivo": ruta.name, "split": sp, "frac": frac,
                  "cnv": i_cnv, "normal": i_normal})
        filas.append(r)
        if k % paso == 0 and guardados < args.ejemplos:
            guardar_panel(salida / "ejemplos" / f"oc_{k:04d}_{ruta.name}", arr, imgs, les_d, ctrl)
            guardados += 1
        if len(filas) % 200 == 0:
            print(f"  {len(filas)} B-scans con lesion procesados")

    with open(salida / "oclusion_por_imagen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "paciente", "archivo", "frac_lesion", "control_valido",
                    "p_cnv_original", "p_cnv_sin_lesion", "p_cnv_sin_control",
                    "pred_original", "pred_sin_lesion", "pred_sin_control"])
        for f_ in filas:
            pc, pr = f_["p_cnv"], f_["pred"]
            w.writerow([f_["split"], f_["paciente"], f_["archivo"], f"{f_['frac']:.5f}", int(f_["control_valido"]),
                        f"{pc[0]:.4f}", f"{pc[1]:.4f}", f"{pc[2]:.4f}" if len(pc) > 2 else "",
                        nombres[pr[0]], nombres[pr[1]], nombres[pr[2]] if len(pr) > 2 else ""])

    res = resumir(filas, args.n_boot)
    res.update({"modelo": args.modelo, "min_frac": args.min_frac, "dilatar": args.dilatar, "sin_control_valido": sin_control})
    with open(salida / "oclusion_resumen.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    def pct(x):
        return f"{x:.1%}"
    print(f"\n=== OCLUSION | {args.modelo} | B-scans con lesion: {res['n_con_lesion']} | con control valido: "
          f"{res['n_con_control']} ({res['n_pacientes']} pacientes) ===")
    print(f"  P(CNV) promedio: original {res['p_cnv_original']:.3f} | sin lesion {res['p_cnv_sin_lesion']:.3f} | "
          f"sin area control {res['p_cnv_sin_control']:.3f}")
    print(f"  Caida de P(CNV) al borrar la lesion    {res['caida_lesion']:+.3f}   IC95% [{res['caida_lesion_ic'][0]:+.3f} a {res['caida_lesion_ic'][1]:+.3f}]")
    print(f"  Caida de P(CNV) al borrar el control   {res['caida_control']:+.3f}   IC95% [{res['caida_control_ic'][0]:+.3f} a {res['caida_control_ic'][1]:+.3f}]")
    print(f"  DIFERENCIA (principal)                 {res['diferencia_principal']:+.3f}   IC95% [{res['diferencia_ic'][0]:+.3f} a {res['diferencia_ic'][1]:+.3f}]")
    if "cambia_clase_lesion" in res:
        print(f"  De las {res['n_clasificadas_cnv']} clasificadas CNV: cambian de clase al borrar lesion {pct(res['cambia_clase_lesion'])} | control {pct(res['cambia_clase_control'])}"
              f" ; pasan a NORMAL: lesion {pct(res['a_normal_lesion'])} | control {pct(res['a_normal_control'])}")
    print("  Diferencia por tamano de lesion (terciles):")
    for nombre, d in res["por_tamano"].items():
        print(f"    {nombre:<9} n={d['n']:<4} {d['diferencia']:+.3f}   IC95% [{d['ic'][0]:+.3f} a {d['ic'][1]:+.3f}]")
    print(f"\nDetalle en: {salida}")
    print("Revisa 'ejemplos' (original con contorno verde | sin lesion | control con contorno amarillo): el relleno debe verse razonable.")
    print("Una diferencia cercana a 0 NO prueba que use atajos; una positiva NO prueba que razone por anatomia.")


if __name__ == "__main__":
    main()
