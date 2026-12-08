"""
recortar_dataset.py
Recorte automatico (auto-cropping) del dataset de OCT.

Elimina el espacio vitreo (fondo negro superior) y la zona profunda bajo la coroides,
aislando la region retiniana mediante un umbral de brillo (mismo algoritmo del Exp. 7).
Genera una COPIA del dataset en una carpeta nueva; no modifica el original.

Cambios respecto a la version anterior:
- Solo procesa imagenes (.jpg/.jpeg/.png); ignora .DS_Store y otros archivos.
- Cuenta bien: separa recortadas, copiadas sin recorte y errores de lectura.
- Guarda recorte_log.csv con el tamano original y recortado de cada imagen.
- Se detiene si la carpeta de salida ya existe y no esta vacia.

Uso:  py -3.12 recortar_dataset.py
"""

import csv
import statistics
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# ============ CONFIGURA ESTAS RUTAS ============
DATASET_ORIGINAL = r"C:\Users\USER\Descargas\dataset_final"
DATASET_RECORTADO = r"C:\Users\USER\Descargas\dataset_final_recortado"
# ==============================================

UMBRAL_BRILLO = 15   # pixeles por debajo de este valor se consideran fondo
MARGEN_PX = 10       # margen extra alrededor de la region detectada
EXT = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def es_imagen(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in EXT and not p.name.startswith(".")


def recortar_imagen(ruta_entrada: Path, ruta_salida: Path):
    """Devuelve (estado, (alto_orig, ancho_orig), (alto_rec, ancho_rec))."""
    img = cv2.imread(str(ruta_entrada), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "error_lectura", (0, 0), (0, 0)

    alto, ancho = img.shape
    _, binaria = cv2.threshold(img, UMBRAL_BRILLO, 255, cv2.THRESH_BINARY)

    # Limpieza morfologica para evitar que ruido puntual afecte el bounding box
    kernel = np.ones((5, 5), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)

    contornos, _ = cv2.findContours(binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        # Imagen muy oscura o atipica: se copia sin recortar
        cv2.imwrite(str(ruta_salida), img)
        return "sin_contorno_copiada", (alto, ancho), (alto, ancho)

    x, y, w, h = cv2.boundingRect(max(contornos, key=cv2.contourArea))
    x0, y0 = max(0, x - MARGEN_PX), max(0, y - MARGEN_PX)
    x1, y1 = min(ancho, x + w + MARGEN_PX), min(alto, y + h + MARGEN_PX)

    recorte = img[y0:y1, x0:x1]
    cv2.imwrite(str(ruta_salida), recorte)
    return "recortada", (alto, ancho), recorte.shape


def main():
    origen = Path(DATASET_ORIGINAL)
    destino = Path(DATASET_RECORTADO)

    if not origen.exists():
        raise SystemExit(f"ERROR: no existe {origen}")
    if destino.exists() and any(destino.iterdir()):
        raise SystemExit(f"ERROR: {destino} ya existe y no esta vacia. Borrala y vuelve a correr.")
    destino.mkdir(parents=True, exist_ok=True)

    estados = Counter()
    por_split_clase = Counter()
    fraccion_area = []
    filas_log = []
    procesadas = 0

    for split in SPLITS:
        carpeta_split = origen / split
        if not carpeta_split.exists():
            print(f"AVISO: no existe {carpeta_split}")
            continue
        for carpeta_clase in sorted(carpeta_split.iterdir()):
            if not carpeta_clase.is_dir():
                continue
            carpeta_salida = destino / split / carpeta_clase.name
            carpeta_salida.mkdir(parents=True, exist_ok=True)
            for img_path in sorted(carpeta_clase.iterdir()):
                if not es_imagen(img_path):
                    continue
                estado, (ha, wa), (hr, wr) = recortar_imagen(img_path, carpeta_salida / img_path.name)
                estados[estado] += 1
                procesadas += 1
                if estado != "error_lectura":
                    por_split_clase[(split, carpeta_clase.name)] += 1
                    fraccion_area.append((hr * wr) / (ha * wa))
                else:
                    print(f"[AVISO] No se pudo leer: {img_path}")
                filas_log.append([split, carpeta_clase.name, img_path.name, wa, ha, wr, hr, estado])
                if procesadas % 10000 == 0:
                    print(f"  {procesadas} imagenes procesadas")
        print(f"Split '{split}' procesado.")

    with open(destino / "recorte_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "clase", "archivo", "ancho_orig", "alto_orig",
                    "ancho_rec", "alto_rec", "estado"])
        w.writerows(filas_log)

    print(f"\nListo. Imagenes procesadas: {procesadas}")
    for estado, n in estados.items():
        print(f"  {estado}: {n}")
    if fraccion_area:
        print(f"Area conservada tras el recorte: mediana {100 * statistics.median(fraccion_area):.1f}% "
              f"(minimo {100 * min(fraccion_area):.1f}%)")

    clases = sorted({c for _, c in por_split_clase})
    print("\n--- Imagenes guardadas (split / clase) ---")
    print(f"{'clase':<9}" + "".join(f"{s:>9}" for s in SPLITS))
    for c in clases:
        print(f"{c:<9}" + "".join(f"{por_split_clase[(s, c)]:>9}" for s in SPLITS))
    print(f"\nGuardadas en: {destino}")
    print(f"Registro por imagen: {destino / 'recorte_log.csv'}")
    if estados["error_lectura"]:
        print("ATENCION: hubo imagenes que no se pudieron leer; no estan en la carpeta recortada.")


if __name__ == "__main__":
    main()
