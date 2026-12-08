"""
organizar_dataset_oct.py
Unifica KERMANY (OCT2017) + OCTDL en un solo dataset de 7 clases:
AMD, CNV, DME, DRUSEN, ERM, NORMAL, RVO.

- KERMANY: por defecto se junta train+val+test y se vuelve a dividir agrupando por el
  ID del nombre de archivo (CLASE-ID-N), porque la division original comparte IDs entre
  train y test. Con KERMANY_MODO = "oficial" se conserva la division original.
- OCTDL: se divide POR PACIENTE (70/15/15), y cada paciente se asigna a UN
  SOLO split aunque tenga imagenes en varias clases (evita fuga de datos).
- Filtra archivos que no son imagenes (.DS_Store, Thumbs.db, etc.).
- Guarda un manifiesto CSV (split, clase, origen, paciente, archivo) y corre
  una auditoria de fuga de pacientes al terminar.

Uso:  py -3.12 organizar_dataset_oct.py
"""

import collections
import csv
import hashlib
import random
import re
import shutil
from pathlib import Path

# ===================== CONFIGURA ESTAS RUTAS =====================

KERMANY_TRAIN = Path(r"C:\Users\USER\Descargas\oct2017\OCT2017_\train")
KERMANY_VAL = Path(r"C:\Users\USER\Descargas\oct2017\OCT2017_\val")
KERMANY_TEST = Path(r"C:\Users\USER\Descargas\oct2017\OCT2017_\test")
OCTDL_ROOT = Path(
    r"C:\Users\USER\Descargas\OCTDL Optical Coherence Tomography Dataset for "
    r"Image-Based Deep Learning Methods\OCTDL\OCTDL"
)
CSV_PATH = Path(r"C:\Users\USER\Descargas\OCTDL_labels.csv")
SALIDA = Path(r"C:\Users\USER\Descargas\dataset_final")

# ===================== OPCIONES =====================

SEMILLA = 42
MODO = "copy"                      # "copy" o "move"
LIMPIAR_SALIDA = False             # True = borra SALIDA si ya existe
HASH_DUPLICADOS = True             # True = busca imagenes identicas entre splits (suma unos minutos)
SPLIT_OCTDL = {"train": 0.70, "val": 0.15, "test": 0.15}
KERMANY_MODO = "por_paciente"      # "por_paciente" (recomendado) u "oficial" (division original)
SPLIT_KERMANY = {"train": 0.80, "val": 0.10, "test": 0.10}   # solo si KERMANY_MODO = "por_paciente"
EXT = {".jpg", ".jpeg", ".png"}

MAPEO_KERMANY = {"NORMAL": "NORMAL", "DRUSEN": "DRUSEN", "DME": "DME", "CNV": "CNV"}
MAPEO_OCTDL = {"NO": "NORMAL", "DME": "DME", "AMD": "AMD", "RVO": "RVO", "ERM": "ERM"}
# Clases de OCTDL excluidas a proposito: RAO y VID

# =================================================================

SPLITS = ("train", "val", "test")
rng = random.Random(SEMILLA)
registro = []  # cada fila: dict(split, clase, origen, paciente, archivo, destino)


def es_imagen(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in EXT and not p.name.startswith(".")


def transferir(origen: Path, destino: Path):
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists():
        raise SystemExit(f"ERROR: colision de nombres, ya existe {destino}")
    if MODO == "move":
        shutil.move(str(origen), str(destino))
    else:
        shutil.copy2(str(origen), str(destino))


def limpiar_id(valor) -> str:
    s = str(valor).strip()
    return s[:-2] if re.fullmatch(r"\d+\.0", s) else s


# ---------------------------------------------------------------- KERMANY
def paciente_kermany(stem: str) -> str:
    # formato: CLASE-IDPACIENTE-N  (ej. CNV-1016042-1)
    m = re.match(r"^[A-Za-z]+-(\d+)-\d+$", stem)
    return m.group(1) if m else ""


def procesar_kermany_oficial():
    fuentes = [("train", KERMANY_TRAIN), ("val", KERMANY_VAL), ("test", KERMANY_TEST)]
    for split, carpeta in fuentes:
        if not carpeta.exists():
            print(f"AVISO: no existe la carpeta Kermany '{split}': {carpeta}")
            continue
        for carpeta_clase in sorted(carpeta.iterdir()):
            if not carpeta_clase.is_dir():
                continue
            clase = MAPEO_KERMANY.get(carpeta_clase.name.upper())
            if not clase:
                continue
            for img in sorted(carpeta_clase.iterdir()):
                if not es_imagen(img):
                    continue
                destino = SALIDA / split / clase / img.name
                transferir(img, destino)
                registro.append({
                    "split": split, "clase": clase, "origen": "Kermany",
                    "paciente": paciente_kermany(img.stem),
                    "archivo": img.name, "destino": destino,
                })
        print(f"Kermany '{split}' procesado.")


def procesar_kermany_por_paciente():
    """
    Junta train+val+test de Kermany y los divide agrupando por el ID del nombre del
    archivo (CLASE-ID-N): todas las imagenes con el mismo ID van al mismo split.
    Es seguro tanto si el ID es un paciente unico como si no lo es.

    Si un mismo nombre (clase + archivo) aparece en dos splits originales:
      - mismo contenido (md5)  -> es la misma imagen: se conserva una sola copia.
      - contenido distinto     -> son imagenes diferentes: se conservan las dos y la
                                  segunda se renombra agregando "__<split original>".
    """
    grupos = collections.defaultdict(list)   # id -> [(clase, ruta, nombre_final)]
    vistos = {}                              # (clase, nombre) -> ruta de la primera copia
    duplicados_exactos, renombrados = 0, 0
    fuentes = (("train", KERMANY_TRAIN), ("val", KERMANY_VAL), ("test", KERMANY_TEST))
    for split_orig, carpeta in fuentes:
        if not carpeta.exists():
            print(f"AVISO: no existe la carpeta Kermany: {carpeta}")
            continue
        for carpeta_clase in sorted(carpeta.iterdir()):
            if not carpeta_clase.is_dir():
                continue
            clase = MAPEO_KERMANY.get(carpeta_clase.name.upper())
            if not clase:
                continue
            for img in sorted(carpeta_clase.iterdir()):
                if not es_imagen(img):
                    continue
                clave = (clase, img.name)
                nombre_final = img.name
                if clave in vistos:
                    if md5(vistos[clave]) == md5(img):
                        duplicados_exactos += 1
                        continue
                    nombre_final = f"{img.stem}__{split_orig}{img.suffix}"
                    renombrados += 1
                else:
                    vistos[clave] = img
                pid = paciente_kermany(img.stem) or f"sinid_{img.stem}"
                grupos[pid].append((clase, img, nombre_final))

    ids = sorted(grupos)
    rng.shuffle(ids)
    contador = {s: 0 for s in SPLITS}
    for pid in ids:
        split = min(SPLITS, key=lambda s: contador[s] / SPLIT_KERMANY[s])
        for clase, img, nombre_final in grupos[pid]:
            destino = SALIDA / split / clase / nombre_final
            transferir(img, destino)
            registro.append({
                "split": split, "clase": clase, "origen": "Kermany",
                "paciente": paciente_kermany(img.stem), "archivo": nombre_final,
                "destino": destino,
            })
        contador[split] += len(grupos[pid])
    print(f"Kermany (division por ID): {len(ids)} grupos | imagenes {contador}")
    print(f"Kermany: nombres repetidos entre splits originales -> "
          f"duplicados exactos omitidos: {duplicados_exactos} | "
          f"imagenes distintas con el mismo nombre (conservadas y renombradas): {renombrados}")


def procesar_kermany():
    if KERMANY_MODO == "oficial":
        procesar_kermany_oficial()
    else:
        procesar_kermany_por_paciente()


# ---------------------------------------------------------------- OCTDL
def localizar_csv():
    """Usa CSV_PATH; si no existe, busca *labels*.csv en la carpeta de OCTDL y 3 niveles hacia arriba."""
    if CSV_PATH.exists():
        return CSV_PATH
    for carpeta in [OCTDL_ROOT, *OCTDL_ROOT.parents][:4]:
        for candidato in sorted(carpeta.glob("*labels*.csv")):
            return candidato
    return None


def cargar_pacientes_csv() -> dict:
    mapa = {}
    ruta = localizar_csv()
    if ruta is None:
        print(f"AVISO: no encontre el CSV de OCTDL ({CSV_PATH}). "
              "Se usara el ID de paciente del nombre del archivo (formato etiqueta_idpaciente_n).")
        return mapa
    print(f"CSV de pacientes OCTDL: {ruta}")
    with open(ruta, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        campos = {c.strip().lower(): c for c in (reader.fieldnames or [])}
        col_f, col_p = campos.get("file_name"), campos.get("patient_id")
        if not col_f or not col_p:
            raise SystemExit(
                f"ERROR: el CSV debe tener las columnas file_name y patient_id. "
                f"Encontre: {list(campos)}"
            )
        for row in reader:
            nombre = (row[col_f] or "").strip()
            if nombre:
                mapa[Path(nombre).stem] = limpiar_id(row[col_p])
    return mapa


def agrupar_octdl(mapa_csv: dict):
    """Devuelve {clase: {paciente: [imagenes]}} y la cantidad de imagenes sin match en el CSV."""
    por_clase, sin_match = {}, 0
    for carpeta in sorted(OCTDL_ROOT.iterdir()):
        if not carpeta.is_dir():
            continue
        clase = MAPEO_OCTDL.get(carpeta.name.upper())
        if not clase:
            continue
        grupos = por_clase.setdefault(clase, collections.defaultdict(list))
        for img in sorted(carpeta.iterdir()):
            if not es_imagen(img):
                continue
            pid = mapa_csv.get(img.stem)
            if pid is None:
                sin_match += 1
                partes = img.stem.split("_")
                pid = limpiar_id(partes[1]) if len(partes) > 1 else img.stem
            grupos[pid].append(img)
    return por_clase, sin_match


def asignar_pacientes(por_clase: dict) -> dict:
    """
    Asigna cada paciente a UN solo split. Se procesan primero las clases con
    menos pacientes (las raras) para que reciban su proporcion; los pacientes que
    aparecen en mas de una clase conservan el split ya asignado.
    """
    asignacion = {}
    for clase in sorted(por_clase, key=lambda c: (len(por_clase[c]), c)):
        pacientes = sorted(por_clase[clase])
        n = len(pacientes)
        n_tr = round(n * SPLIT_OCTDL["train"])
        n_va = round(n * SPLIT_OCTDL["val"])
        n_te = n - n_tr - n_va
        if n >= 3:  # val y test deben tener al menos un paciente
            n_va, n_te = max(n_va, 1), max(n_te, 1)
            n_tr = n - n_va - n_te
        cupo = {"train": n_tr, "val": n_va, "test": n_te}
        for p in pacientes:
            if p in asignacion:
                cupo[asignacion[p]] -= 1
        libres = [p for p in pacientes if p not in asignacion]
        bolsa = [s for s in SPLITS for _ in range(max(cupo[s], 0))]
        bolsa += ["train"] * max(len(libres) - len(bolsa), 0)
        rng.shuffle(bolsa)
        for p, split in zip(libres, bolsa):
            asignacion[p] = split
    return asignacion


def procesar_octdl():
    mapa_csv = cargar_pacientes_csv()
    por_clase, sin_match = agrupar_octdl(mapa_csv)
    print(f"OCTDL: imagenes sin match en el CSV (se uso el nombre del archivo): {sin_match}")

    asignacion = asignar_pacientes(por_clase)

    for clase in sorted(por_clase):
        n_img = {s: 0 for s in SPLITS}
        n_pac = {s: 0 for s in SPLITS}
        for pid, imgs in por_clase[clase].items():
            split = asignacion[pid]
            n_pac[split] += 1
            for img in imgs:
                destino = SALIDA / split / clase / img.name
                transferir(img, destino)
                n_img[split] += 1
                registro.append({
                    "split": split, "clase": clase, "origen": "OCTDL",
                    "paciente": pid, "archivo": img.name, "destino": destino,
                })
        print(f"OCTDL {clase}: imagenes {n_img} | pacientes {n_pac}")


# ---------------------------------------------------------------- SALIDAS
def guardar_manifiesto():
    ruta = SALIDA / "manifiesto_dataset.csv"
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "clase", "origen", "paciente", "archivo"])
        for r in registro:
            w.writerow([r["split"], r["clase"], r["origen"], r["paciente"], r["archivo"]])
    print(f"Manifiesto guardado en: {ruta}")


def resumen():
    print("\n--- Resumen final (imagenes por split / clase / origen) ---")
    cuenta = collections.Counter((r["split"], r["clase"], r["origen"]) for r in registro)
    clases = sorted({r["clase"] for r in registro})
    print(f"{'clase':<8}" + "".join(f"{s:>10}" for s in SPLITS) + f"{'total':>10}")
    tot = {s: 0 for s in SPLITS}
    for c in clases:
        fila = {s: sum(v for (sp, cl, _), v in cuenta.items() if sp == s and cl == c) for s in SPLITS}
        for s in SPLITS:
            tot[s] += fila[s]
        print(f"{c:<8}" + "".join(f"{fila[s]:>10}" for s in SPLITS) + f"{sum(fila.values()):>10}")
    print(f"{'TOTAL':<8}" + "".join(f"{tot[s]:>10}" for s in SPLITS) + f"{sum(tot.values()):>10}")
    print("\nPor origen:")
    for o in ("Kermany", "OCTDL"):
        print(f"  {o}: " + " | ".join(
            f"{s} {sum(v for (sp, _, og), v in cuenta.items() if sp == s and og == o)}" for s in SPLITS))


def auditar_fuga_pacientes():
    print("\n--- Auditoria de fuga de pacientes ---")
    pac = collections.defaultdict(set)
    for r in registro:
        if r["paciente"]:
            pac[(r["origen"], r["paciente"])].add(r["split"])
    for origen in ("OCTDL", "Kermany"):
        fugas = [k for k, v in pac.items() if k[0] == origen and len(v) > 1]
        total = sum(1 for k in pac if k[0] == origen)
        print(f"{origen}: {len(fugas)} pacientes en mas de un split (de {total} pacientes)")
        if origen == "OCTDL" and fugas:
            print("  ATENCION: OCTDL debe dar 0. Revisa el CSV y el script.")
        if origen == "Kermany" and fugas:
            print("  Nota: viene de la particion original de Kermany; declararlo como limitacion.")


def md5(ruta: Path) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def auditar_duplicados():
    print("\n--- Auditoria de imagenes identicas (md5) ---")
    vistos = collections.defaultdict(list)
    for r in registro:
        vistos[md5(r["destino"])].append((r["split"], r["clase"]))
    entre_splits = sum(1 for v in vistos.values() if len({s for s, _ in v}) > 1)
    misma_split = sum(1 for v in vistos.values() if len(v) > 1 and len({s for s, _ in v}) == 1)
    clases_distintas = sum(1 for v in vistos.values() if len({c for _, c in v}) > 1)
    print(f"Contenidos repetidos entre splits distintos: {entre_splits}")
    print(f"Contenidos repetidos dentro de un mismo split: {misma_split}")
    print(f"Contenidos repetidos con etiquetas distintas: {clases_distintas}")


def preparar_salida():
    if SALIDA.exists() and any(SALIDA.iterdir()):
        if LIMPIAR_SALIDA:
            shutil.rmtree(SALIDA)
        else:
            raise SystemExit(
                f"ERROR: {SALIDA} ya existe y no esta vacia. Borrala o pon LIMPIAR_SALIDA = True."
            )
    SALIDA.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    print(f"Semilla: {SEMILLA} | Modo: {MODO} | Kermany: {KERMANY_MODO}")
    preparar_salida()
    procesar_kermany()
    procesar_octdl()
    guardar_manifiesto()
    resumen()
    auditar_fuga_pacientes()
    if HASH_DUPLICADOS:
        auditar_duplicados()
    print("\nListo. Dataset unificado en:", SALIDA)
