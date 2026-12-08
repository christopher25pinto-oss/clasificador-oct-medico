"""
inventario_datos.py
Lista TODAS las imagenes del proyecto con fuente, particion, clase y paciente. Lo usan
tabla1_dataset.py y auditoria_duplicados.py (asi los dos ven exactamente lo mismo).
Reutiliza tus scripts (entrenar_modelo_oct_pytorch.py y entrenar_multifuente.py) SIN modificarlos:
  * Kermany / OCTDL: carpeta dataset_final\\{train,val,test}\\<CLASE>\\ (la fuente sale de base.origen_de)
  * OCTID: solo entra a entrenamiento (carpetas normal y amd), como en entrenar_v2.py
  * Noor: la division por paciente es la de mf.dividir_noor (60/10/30, semilla 42)
  * AROI: prueba externa (no entra a entrenamiento de ningun clasificador)
"""
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
AROI_DEF = r"C:\Users\USER\Descargas\datasets_raw\aroi\AROI"


def paciente_kermany(stem):
    p = stem.split("-")
    return f"{p[0]}-{p[1]}" if len(p) >= 2 else stem       # CLASE-IDPACIENTE-N


def paciente_octdl(stem):
    p = stem.split("_")
    return f"{p[0]}_{p[1]}" if len(p) >= 2 else stem       # etiqueta_id_n  [verifica que id = paciente]


IAMD_DEF = str(Path("datasets_raw") / "duke_iamd_png")


def inventario(aroi=AROI_DEF, incluir_aroi=True, iamd=IAMD_DEF):
    import entrenar_modelo_oct_pytorch as base
    import entrenar_multifuente as mf

    filas = []
    raiz = Path(base.DIR_ORIGINAL)
    for part in ("train", "val", "test"):
        for carpeta in sorted((raiz / part).iterdir()):
            if not carpeta.is_dir():
                continue
            for p in sorted(carpeta.rglob("*")):
                if p.suffix.lower() in EXT:
                    f = base.origen_de(str(p))
                    pac = paciente_kermany(p.stem) if f == "Kermany" else paciente_octdl(p.stem)
                    filas.append(dict(ruta=str(p), fuente=f, particion=part, clase=carpeta.name.upper(), paciente=pac))

    for sub, clase in (("normal", "NORMAL"), ("amd", "AMD")):
        d = Path(mf.DIR_OCTID) / sub
        if d.exists():
            for p in sorted(d.rglob("*")):
                if p.suffix.lower() in EXT:
                    filas.append(dict(ruta=str(p), fuente="OCTID", particion="train", clase=clase, paciente="n/d"))

    nombres = sorted(c.name for c in (raiz / "train").iterdir() if c.is_dir())
    idx = {n: i for i, n in enumerate(nombres)}
    items, pacs, car = mf.items_noor(idx)
    partes = mf.dividir_noor(items, pacs, car)
    pac_de = {it[0]: p for it, p in zip(items, pacs)}
    for part in ("train", "val", "test"):
        for it in partes[part]:
            filas.append(dict(ruta=it[0], fuente="Noor", particion=part, clase=nombres[it[1]].upper(),
                              paciente=pac_de[it[0]]))

    if incluir_aroi:
        a = Path(aroi)
        for sp in ("train", "val", "test"):
            d = a / sp / "bscan"
            if d.exists():
                for p in sorted(d.glob("*.png")):
                    filas.append(dict(ruta=str(p), fuente="AROI", particion="externa", clase="CNV/AMD (lesion)",
                                      paciente=p.stem.split("_")[0]))
        # Duke iAMD (segundo sitio externo; AMD intermedia contra control). Solo si ya se convirtio con convertir_iamd.py
    d = Path(iamd)
    # Si existe curva_iamd\\split.json, iAMD se parte como en curva_iamd.py: pacientes de prueba -> "test",
    # el resto (reserva para entrenar) -> "train". Asi la auditoria compara tambien entrenamiento y prueba DENTRO de iAMD.
    prueba = None
    sp = Path("curva_iamd") / "split.json"
    if sp.exists():
        import json
        prueba = set(json.load(open(sp, encoding="utf-8"))["test"])
    for sub, clase in (("amd", "AMD"), ("control", "NORMAL")):
        if (d / sub).exists():
            for p in sorted((d / sub).glob("*.png")):
                pac = p.stem.rsplit("_", 1)[0]
                part = "externa" if prueba is None else ("test" if pac in prueba else "train")
                filas.append(dict(ruta=str(p), fuente="iAMD", particion=part, clase=clase, paciente=pac))
    return filas
