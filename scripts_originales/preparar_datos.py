"""Extrae los datasets, los agrupa en 3 clases (sano / plaga / bacteria) y guarda
copias redimensionadas en data/procesado/<clase>/.

Nombre de cada archivo: <fuente>_<grupo>[__<variante>].jpg
- <fuente> permite balancear el muestreo entre datasets.
- Todo lo que comparte <grupo> (la misma foto recortada, la misma planta en
  distintos días) cae en la misma partición de entrenamiento o validación.
"""
import hashlib, io, re, shutil, zipfile
from pathlib import Path
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "data" / "procesado"
LADO = 512

# Dataset "Tomato Leaf Disease" (hojas, estilo PlantVillage). Hongos y virus no se usan.
MAPA_HOJAS = {
    "Tomato___healthy": "sano",
    "Tomato___Bacterial_spot": "bacteria",                          # Xanthomonas spp.
    "Tomato___Spider_mites Two-spotted_spider_mite": "plaga",       # Tetranychus urticae
}
# Dataset "Tomato Disease" (campo): Wilt = marchitez bacteriana (Ralstonia solanacearum).
MAPA_CAMPO = {"Wilt": "bacteria"}
# TOM2024, categoría A (fotos originales sin aumentar). La B son copias aumentadas de la A.
MAPA_TOM = {
    "healthy_leaf": "sano", "healthy_fruit": "sano",
    "Mite_d": "plaga", "helicoverpa_armigera_p": "plaga", "tuta_absoluta_p": "plaga",
    "Bacterial_floundering_d": "bacteria",                          # marchitez bacteriana
}
# TLID (hojas de invernadero, 256 px). Las clases mixtas y el oídio (hongo) no se usan.
MAPA_TLID = {"0-Healthy": "sano", "1-Miner": "plaga", "6-WhiteFly": "plaga", "2-BacterialSpot": "bacteria"}


class Guardador:
    def __init__(self):
        self.vistos = set()
        self.n = {}

    def __call__(self, datos_o_img, clase, fuente, nombre):
        if isinstance(datos_o_img, bytes):
            h = hashlib.md5(datos_o_img).hexdigest()
            if h in self.vistos:        # descarta duplicados exactos
                return
            self.vistos.add(h)
            img = Image.open(io.BytesIO(datos_o_img))
        else:
            img = datos_o_img
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((LADO, LADO), Image.LANCZOS)
        destino = SALIDA / clase
        destino.mkdir(parents=True, exist_ok=True)
        img.save(destino / f"{fuente}_{nombre}.jpg", quality=92)
        self.n.setdefault(clase, {}).setdefault(fuente, 0)
        self.n[clase][fuente] += 1


def hojas(guardar):
    externo = zipfile.ZipFile(RAIZ / "Tomato Leaf Disease Dataset.zip")
    interno = zipfile.ZipFile(io.BytesIO(externo.read("Tomato Leaf Disease Dataset/TomatoDataset.zip")))
    for ruta in interno.namelist():
        clase = MAPA_HOJAS.get(ruta.split("/")[1]) if not ruta.endswith("/") else None
        if clase:
            datos = interno.read(ruta)
            guardar(datos, clase, "hoja", hashlib.md5(datos).hexdigest()[:12])


def campo(guardar):
    zf = zipfile.ZipFile(RAIZ / "Tomato Disease Dataset.zip")
    for ruta in zf.namelist():
        if not ruta.lower().endswith(".jpg") or "/images/" not in ruta:
            continue
        clase = MAPA_CAMPO.get(ruta.split("/")[2])
        if not clase:
            continue
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(zf.read(ruta)))).convert("RGB")
        base = Path(ruta).stem
        guardar(img, clase, "campo", base)
        xml = ruta.replace("/images/", "/annotations/").rsplit(".", 1)[0] + ".xml"
        try:
            anot = zf.read(xml).decode()
        except KeyError:
            continue
        for i, (x1, y1, x2, y2) in enumerate(re.findall(
                r"<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>", anot)):
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            if (x2 - x1) >= 200 and (y2 - y1) >= 200:
                guardar(img.crop((x1, y1, x2, y2)), clase, "campo", f"{base}__recorte{i}")


def tom2024(guardar):
    ruta_zip = RAIZ / "TOM2024.zip"
    if not ruta_zip.exists():
        return
    zf = zipfile.ZipFile(ruta_zip)
    for ruta in zf.namelist():
        partes = ruta.split("/")
        if len(partes) < 6 or partes[2] != "CATA-English" or not partes[3].startswith("tomato") \
                or not ruta.lower().endswith(".jpg"):
            continue
        clase = MAPA_TOM.get(partes[4])
        if clase:
            guardar(zf.read(ruta), clase, "tom", Path(ruta).stem)


def tlid(guardar):
    ruta_zip = RAIZ / "Tomato Leaf Image Dataset (TLIDPTLID).zip"
    if not ruta_zip.exists():
        return
    zf = zipfile.ZipFile(ruta_zip)
    for ruta in zf.namelist():
        partes = ruta.split("/")
        if len(partes) < 5 or partes[2] != "TLID" or not ruta.lower().endswith(".jpg"):
            continue
        clase = MAPA_TLID.get(partes[3])
        if clase:
            guardar(zf.read(ruta), clase, "tlid", Path(ruta).stem)


def tuta(guardar):
    """Tuta absoluta (Zenodo 4305416, dataset_2). Sufijo _H = sana, _NH = con Tuta."""
    ruta_zip = RAIZ / "dataset_Tuta.zip"
    if not ruta_zip.exists():
        return
    zf = zipfile.ZipFile(ruta_zip)
    for ruta in zf.namelist():
        nombre = ruta.split("/")[-1]
        if ruta.startswith("__MACOSX") or not nombre.lower().endswith(".jpg"):
            continue
        m = re.match(r"(?:PENT_)?BLK_(\d+)_(\d{4})_PL(\d+)_\s*(N?H)\.jpg$", nombre, re.I)
        if not m:
            continue
        bloque, fecha, planta, etiqueta = m.groups()
        clase = "plaga" if etiqueta.upper() == "NH" else "sano"
        # misma planta fotografiada en distintas fechas -> mismo grupo
        guardar(zf.read(ruta), clase, "tuta", f"B{bloque}P{planta}{etiqueta.upper()}__{fecha}{'p' if nombre.upper().startswith('PENT') else ''}")


DESCARGAS = RAIZ / "descargas"   # lo baja entrenamiento/descargar_datasets.py


def carpeta_de_imagenes(guardar, carpeta: Path, clase, fuente):
    if not carpeta.exists():
        return
    for f in sorted(carpeta.iterdir()):
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            try:
                guardar(f.read_bytes(), clase, fuente, re.sub(r"[^\w-]", "", f.stem)[:40])
            except Exception:
                print("  no se pudo leer", f)


def bangladesh(guardar):
    """Mendeley jttrv2w27r: hojas de tomate en campo, Bangladesh."""
    base = DESCARGAS / "bangladesh"
    for carpeta, clase in (("Leaf Miner Flies", "plaga"), ("Healthy", "sano"), ("Bacterial Spot", "bacteria")):
        carpeta_de_imagenes(guardar, base / carpeta, clase, "bd")


def plantdoc(guardar):
    """PlantDoc: fotos de internet con fondos muy variados."""
    for parte in ("train", "test"):
        base = DESCARGAS / "plantdoc" / parte
        for carpeta, clase in (("Tomato leaf", "sano"), ("Tomato leaf bacterial spot", "bacteria"),
                               ("Tomato two spotted spider mites leaf", "plaga")):
            carpeta_de_imagenes(guardar, base / carpeta, clase, "pdoc")


def tuta_parte1(guardar):
    """Tuta absoluta, dataset_1 de Zenodo. La etiqueta sale de la carpeta del zip (H / NH). Si
    file_labels.csv (1 = sana, 2 = con Tuta) la contradice, la foto se descarta por dudosa."""
    csv = RAIZ / "file_labels.csv"
    etiquetas = {}
    if csv.exists():
        etiquetas = dict(l.strip().split(",")[:2] for l in csv.read_text(encoding="utf-8-sig").splitlines()[1:] if "," in l)
    descartadas = 0
    for nombre, de_carpeta in (("dataset_1_H.zip", "1"), ("dataset_1_NH.zip", "2")):
        ruta_zip = DESCARGAS / "tuta1" / nombre
        if not ruta_zip.exists():
            continue
        zf = zipfile.ZipFile(ruta_zip)
        for ruta in zf.namelist():
            archivo = ruta.split("/")[-1]
            if ruta.startswith("__MACOSX") or not archivo.lower().endswith((".jpg", ".jpeg")):
                continue
            if etiquetas.get(archivo, de_carpeta) != de_carpeta:
                descartadas += 1
                continue
            guardar(zf.read(ruta), "sano" if de_carpeta == "1" else "plaga", "tuta1", Path(archivo).stem)
    print("  tuta parte 1, descartadas por contradicción carpeta/CSV:", descartadas)


def acaros_y_pulgones(guardar):
    """Mendeley rbgx99ym6j: araña roja y pulgón. Mezcla fotos de café (RoCoLe) que se descartan con CLIP."""
    base = DESCARGAS / "acaros"
    rutas = [f for f in sorted(base.rglob("*")) if f.suffix.lower() in (".jpg", ".jpeg", ".png")
             and f.parent.name in ("ARoja2022", "Pulgon2022")]
    if not rutas:
        return
    import open_clip, torch
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    modelo, _, prepro = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    modelo = modelo.to(disp).eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    frases = {
        "cafe": ["a photo of a coffee plant leaf", "a photo of coffee leaves", "a close-up of a coffee leaf with mites"],
        "tomate": ["a photo of a tomato leaf", "a photo of a tomato plant", "a photo of a tomato leaf with mites",
                   "a photo of a tomato leaf with aphids"],
        "insecto": ["a macro photo of spider mites", "a macro photo of aphids", "a close-up photo of small insects on a leaf"],
        "otro": ["a photo of a flower", "a photo of a rose bush", "a photo of a citrus leaf", "a diagram", "text"],
    }
    grupos = [g for g, fs in frases.items() for _ in fs]
    with torch.no_grad():
        t = torch.nn.functional.normalize(modelo.encode_text(tok(sum(frases.values(), [])).to(disp)).float(), dim=-1)
    descartadas = {}
    for i in range(0, len(rutas), 64):
        lote = rutas[i:i + 64]
        imgs = []
        for f in lote:
            try:
                imgs.append(prepro(Image.open(f).convert("RGB")))
            except Exception:
                imgs.append(None)
        validos = [(f, im) for f, im in zip(lote, imgs) if im is not None]
        with torch.no_grad():
            e = torch.nn.functional.normalize(modelo.encode_image(torch.stack([im for _, im in validos]).to(disp)).float(), dim=-1)
            p = (100 * e @ t.T).softmax(-1).cpu()
        for (f, _), fila in zip(validos, p):
            por_grupo = {g: float(sum(v for v, gg in zip(fila, grupos) if gg == g)) for g in frases}
            ganador = max(por_grupo, key=por_grupo.get)
            if ganador in ("cafe", "otro"):
                descartadas[ganador] = descartadas.get(ganador, 0) + 1
                continue
            parte = f.parent.parent.name[:3]   # ent / val
            guardar(f.read_bytes(), "plaga", "acaro", f"{f.parent.name[:2]}{parte}{re.sub(r'[^\w-]', '', f.stem)[:32]}")
    print("  ácaros/pulgones descartadas:", descartadas)


def main():
    if SALIDA.exists():
        shutil.rmtree(SALIDA)
    guardar = Guardador()
    for paso in (hojas, campo, tom2024, tlid, tuta, bangladesh, plantdoc, tuta_parte1, acaros_y_pulgones):
        paso(guardar)
        print(paso.__name__, "listo", flush=True)
    for clase, fuentes in guardar.n.items():
        print(f"{clase:9s} total {sum(fuentes.values()):5d}  {fuentes}")


if __name__ == "__main__":
    main()
