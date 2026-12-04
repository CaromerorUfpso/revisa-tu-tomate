"""Análisis exploratorio de los datos de "Revisa tu tomate".

Lee data/procesado (ya preparado por preparar_datos.py), los zips originales y los
reportes del entrenamiento, y deja los resultados en eda/datos_eda.json.
"""
import base64, hashlib, io, json, random, re, zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageStat

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "procesado"
SALIDA = RAIZ / "eda"
CLASES = ["sano", "plaga", "bacteria"]
NOMBRE_FUENTE = {
    "hoja": "Tomato Leaf Disease (PlantVillage y otras)", "campo": "Tomato Disease (campo, Corea)",
    "tom": "TOM2024 (Burkina Faso)", "tlid": "TLID (Brasil, invernadero)", "tuta": "Tuta absoluta parte 2 (Tanzania)",
    "tuta1": "Tuta absoluta parte 1 (Tanzania)", "bd": "Bangladesh (hojas sobre papel)",
    "pdoc": "PlantDoc (internet)", "acaro": "Ácaros y pulgones (México)",
}
random.seed(0)


def fuente(p):
    return p.stem.split("_")[0]


def miniatura(img, lado=112):
    img = img.copy(); img.thumbnail((lado, lado))
    b = io.BytesIO(); img.save(b, "JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def dhash(img, n=8):
    g = np.asarray(img.convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    return int("".join("1" if v else "0" for v in (g[:, 1:] > g[:, :-1]).flatten()), 2)


def tamanos_originales():
    """Tamaño original de una muestra de cada fuente (antes de redimensionar)."""
    tam = defaultdict(list)

    def muestra(zf, rutas, clave, k=150):
        for r in random.sample(rutas, min(k, len(rutas))):
            try:
                im = Image.open(io.BytesIO(zf.read(r))); tam[clave].append(im.size)
            except Exception:
                pass
    externo = zipfile.ZipFile(RAIZ / "Tomato Leaf Disease Dataset.zip")
    interno = zipfile.ZipFile(io.BytesIO(externo.read("Tomato Leaf Disease Dataset/TomatoDataset.zip")))
    muestra(interno, [r for r in interno.namelist() if not r.endswith("/")], "hoja")
    zf = zipfile.ZipFile(RAIZ / "Tomato Disease Dataset.zip")
    muestra(zf, [r for r in zf.namelist() if "/images/" in r and r.lower().endswith(".jpg")], "campo", 40)
    zf = zipfile.ZipFile(RAIZ / "TOM2024.zip")
    muestra(zf, [r for r in zf.namelist() if "CATA-English/tomato" in r and r.lower().endswith(".jpg")], "tom")
    zf = zipfile.ZipFile(RAIZ / "Tomato Leaf Image Dataset (TLIDPTLID).zip")
    muestra(zf, [r for r in zf.namelist() if "/TLID/" in r and r.lower().endswith(".jpg")], "tlid")
    zf = zipfile.ZipFile(RAIZ / "dataset_Tuta.zip")
    muestra(zf, [r for r in zf.namelist() if r.startswith("dataset_2/") and r.lower().endswith(".jpg")], "tuta", 60)
    zf = zipfile.ZipFile(RAIZ / "descargas" / "tuta1" / "dataset_1_H.zip")
    muestra(zf, [r for r in zf.namelist() if r.lower().endswith((".jpg", ".jpeg")) and not r.startswith("__")], "tuta1", 60)
    for clave, carpeta in (("bd", "bangladesh"), ("pdoc", "plantdoc"), ("acaro", "acaros")):
        fs = [f for f in (RAIZ / "descargas" / carpeta).rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
        for f in random.sample(fs, min(150, len(fs))):
            try:
                tam[clave].append(Image.open(f).size)
            except Exception:
                pass
    return {k: {"mediana_ancho": int(np.median([w for w, _ in v])), "mediana_alto": int(np.median([h for _, h in v])),
                "min_lado": int(min(min(s) for s in v)), "max_lado": int(max(max(s) for s in v)), "n_muestra": len(v)}
            for k, v in tam.items()}


def duplicados_exactos():
    """Duplicados exactos (misma huella MD5) dentro de cada fuente original."""
    res = {}

    def contar(clave, datos_iter):
        h = Counter(hashlib.md5(d).hexdigest() for d in datos_iter)
        res[clave] = {"archivos": sum(h.values()), "duplicados": sum(v - 1 for v in h.values() if v > 1)}
    zf = zipfile.ZipFile(RAIZ / "Tomato Leaf Image Dataset (TLIDPTLID).zip")
    contar("tlid", (zf.read(r) for r in zf.namelist() if "/TLID/" in r and r.lower().endswith(".jpg")))
    zf = zipfile.ZipFile(RAIZ / "dataset_Tuta.zip")
    contar("tuta", (zf.read(r) for r in zf.namelist() if r.startswith("dataset_2/") and r.lower().endswith(".jpg")))
    externo = zipfile.ZipFile(RAIZ / "Tomato Leaf Disease Dataset.zip")
    interno = zipfile.ZipFile(io.BytesIO(externo.read("Tomato Leaf Disease Dataset/TomatoDataset.zip")))
    contar("hoja", (interno.read(r) for r in interno.namelist() if not r.endswith("/")))
    for clave, carpeta in (("bd", "bangladesh"), ("pdoc", "plantdoc"), ("acaro", "acaros")):
        contar(clave, (f.read_bytes() for f in (RAIZ / "descargas" / carpeta).rglob("*")
                       if f.suffix.lower() in (".jpg", ".jpeg", ".png")))
    return res


def main():
    SALIDA.mkdir(exist_ok=True)
    archivos = {c: sorted((DATOS / c).glob("*.jpg")) for c in CLASES}
    conteo = {c: dict(Counter(fuente(f) for f in fs)) for c, fs in archivos.items()}
    print("conteos listos", flush=True)

    # Color, brillo, tamaño procesado, casi-duplicados y miniaturas por clase y fuente
    color, muestras, casi_dup = {}, {}, {}
    for c, fs in archivos.items():
        por_fuente = defaultdict(list)
        for f in fs:
            por_fuente[fuente(f)].append(f)
        for s, lista in por_fuente.items():
            sel = random.sample(lista, min(250, len(lista)))
            brillo, sat, verde = [], [], []
            hashes = []
            for f in sel:
                im = Image.open(f).convert("RGB")
                hsv = np.asarray(im.convert("HSV").resize((96, 96)), dtype=np.float32)
                brillo.append(hsv[..., 2].mean() / 255); sat.append(hsv[..., 1].mean() / 255)
                h = hsv[..., 0] * 360 / 255
                verde.append(float(((h > 60) & (h < 170) & (hsv[..., 1] > 50)).mean()))
                hashes.append(dhash(im))
            color[f"{c}|{s}"] = {"brillo": float(np.mean(brillo)), "saturacion": float(np.mean(sat)),
                                 "pct_verde": float(np.mean(verde)), "brillo_desv": float(np.std(brillo))}
            # casi duplicados: pares con distancia de Hamming <= 4 dentro de la muestra
            cerca = sum(1 for i in range(len(hashes)) if any(bin(hashes[i] ^ hashes[j]).count("1") <= 4
                                                            for j in range(len(hashes)) if j != i))
            casi_dup[f"{c}|{s}"] = {"muestra": len(hashes), "con_gemela": cerca}
            muestras[f"{c}|{s}"] = [miniatura(Image.open(f).convert("RGB")) for f in random.sample(lista, min(6, len(lista)))]
    print("color y muestras listos", flush=True)

    tamanos = tamanos_originales()
    print("tamaños listos", flush=True)
    dups = duplicados_exactos()
    print("duplicados listos", flush=True)

    # Mapa de similitud visual: embeddings CLIP de una muestra, proyectados a 2D con t-SNE
    import open_clip, torch
    from sklearn.manifold import TSNE
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    modelo, _, prepro = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    modelo = modelo.to(disp).eval()
    puntos, etiquetas = [], []
    for c, fs in archivos.items():
        por_fuente = defaultdict(list)
        for f in fs:
            por_fuente[fuente(f)].append(f)
        for s, lista in por_fuente.items():
            for f in random.sample(lista, min(120, len(lista))):
                puntos.append(f); etiquetas.append((c, s))
    emb = []
    with torch.no_grad():
        for i in range(0, len(puntos), 128):
            x = torch.stack([prepro(Image.open(f).convert("RGB")) for f in puntos[i:i + 128]]).to(disp)
            emb.append(torch.nn.functional.normalize(modelo.encode_image(x).float(), dim=-1).cpu().numpy())
    emb = np.concatenate(emb)
    xy = TSNE(n_components=2, perplexity=35, init="pca", random_state=0).fit_transform(emb)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    mapa = [{"x": round(float(a), 4), "y": round(float(b), 4), "clase": c, "fuente": s} for (a, b), (c, s) in zip(xy, etiquetas)]
    print("mapa t-SNE listo", flush=True)

    # Resultados del entrenamiento
    reporte = (RAIZ / "entrenamiento" / "salida" / "reporte_validacion.txt").read_text(encoding="utf-8")
    por_fuente_val = [{"clase": c, "fuente": s, "acierto": float(a), "n": int(n)}
                      for c, s, a, n in re.findall(r"^\s+(\w+)\s+(\w+)\s+([\d.]+)\s+\(n=(\d+)\)", reporte, re.M)]
    matriz = [list(map(int, fila.split())) for fila in re.findall(r"\[\[?\s*([\d\s]+?)\]", reporte.split("Matriz de confusión")[1])]
    anterior = re.search(r"Modelo anterior.*?balanceada ([\d.]+)", reporte)
    metricas = {c: dict(zip(["precision", "recall", "f1", "n"], map(float, m)))
                for c, *m in re.findall(r"^\s+(sano|plaga|bacteria)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)", reporte.split("Modelo anterior")[0], re.M)}
    metricas_ant = {c: dict(zip(["precision", "recall", "f1", "n"], map(float, m)))
                    for c, *m in re.findall(r"^\s+(sano|plaga|bacteria)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)", reporte.split("Modelo anterior")[1], re.M)}
    cfg = json.loads((RAIZ / "entrenamiento" / "salida" / "config.json").read_text(encoding="utf-8"))

    datos = {
        "clases": CLASES, "nombre_fuente": NOMBRE_FUENTE, "conteo": conteo, "color": color, "casi_duplicados": casi_dup,
        "tamanos_originales": tamanos, "duplicados_exactos": dups, "muestras": muestras, "mapa": mapa,
        "descartes": {"cafe_clip": 199, "otro_clip": 72, "tuta1_contradiccion_csv": 47, "tuta_dudosas_excluidas_train": 86,
                      "tom2024_categoria_b_aumentada": "no usada"},
        "validacion": {"por_fuente": por_fuente_val, "matriz": matriz, "metricas": metricas, "metricas_anterior": metricas_ant,
                       "exactitud_balanceada": cfg["val_exactitud_balanceada"],
                       "exactitud_balanceada_anterior": float(anterior.group(1)) if anterior else None},
    }
    (SALIDA / "datos_eda.json").write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
    print("listo:", SALIDA / "datos_eda.json")


if __name__ == "__main__":
    main()
