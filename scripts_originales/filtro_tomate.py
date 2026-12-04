"""Filtro "¿hay un tomate en la foto?" con CLIP (red que relaciona imágenes y texto).

Combina dos señales:
 1. Zero-shot: compara la foto con frases de tomate y con frases de otras cosas.
 2. Parecido con las fotos de tomate de los datasets (vecino más cercano).
Aquí se calculan los textos y el banco de referencia, y se calibran los umbrales.
"""
import io, json, zipfile
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "entrenamiento" / "salida"
MODELO_CLIP, PESOS_CLIP = "ViT-B-32", "laion2b_s34b_b79k"

POSITIVOS = [
    "a photo of a tomato", "a photo of a red tomato", "a photo of a green tomato",
    "a photo of a tomato plant", "a photo of a tomato leaf", "a close-up of a tomato leaf",
    "a photo of a diseased tomato leaf", "a photo of a tomato leaf with spots",
    "a photo of a wilted tomato plant", "a photo of tomato plants in a greenhouse",
    "a photo of a rotten tomato", "a photo of tomatoes on the vine", "a photo of a tomato stem",
    "a photo of a tomato leaf with mites", "a photo of a yellowing tomato leaf",
    "a photo of a tomato leaf on a gray background",
]
NEGATIVOS = [
    "a photo of a person", "a selfie", "a photo of a face", "a photo of a hand",
    "a photo of a dog", "a photo of a cat", "a photo of a bird", "a photo of an animal",
    "a photo of a car", "a photo of a building", "a photo of a city street", "a photo of a room",
    "a photo of furniture", "a photo of a computer", "a photo of a phone", "a screenshot",
    "a photo of text", "a document", "a drawing", "a cartoon", "a logo", "an abstract wallpaper",
    "a photo of the sky", "a photo of the sea", "a photo of mountains", "a landscape",
    "a photo of a flower", "a photo of grass", "a photo of a tree", "a photo of a forest",
    "a photo of an apple", "a photo of an orange", "a photo of a strawberry", "a photo of a bell pepper",
    "a photo of a chili pepper", "a photo of a cherry", "a photo of a banana", "a photo of a potato",
    "a photo of a lettuce", "a photo of a cucumber", "a photo of food on a plate", "a photo of pizza",
    "a photo of a red ball", "a photo of a toy", "a photo of clothes", "a photo of shoes",
    "a photo of a maple leaf", "a photo of a grape leaf", "a photo of a houseplant",
    "a photo of a cannabis leaf", "a photo of a rose bush", "a black image", "a blurry photo",
]


def cargar_clip(dispositivo):
    modelo, _, prepro = open_clip.create_model_and_transforms(MODELO_CLIP, pretrained=PESOS_CLIP)
    return modelo.to(dispositivo).eval(), prepro, open_clip.get_tokenizer(MODELO_CLIP)


@torch.no_grad()
def embeber_imagenes(modelo, prepro, imagenes, dispositivo, lote=64):
    salida = []
    for i in range(0, len(imagenes), lote):
        x = torch.stack([prepro(im) for im in imagenes[i:i + lote]]).to(dispositivo)
        with torch.autocast(dispositivo, enabled=dispositivo == "cuda"):
            e = modelo.encode_image(x).float()
        salida.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(salida)


def todas_las_fotos_de_tomate():
    """Todas las imágenes de tomate (incluye hongos y virus, que también son tomate)."""
    fotos = []
    externo = zipfile.ZipFile(RAIZ / "Tomato Leaf Disease Dataset.zip")
    interno = zipfile.ZipFile(io.BytesIO(externo.read("Tomato Leaf Disease Dataset/TomatoDataset.zip")))
    for r in interno.namelist():
        if not r.endswith("/"):
            im = Image.open(io.BytesIO(interno.read(r))).convert("RGB"); im.thumbnail((336, 336)); fotos.append(im)
    zf = zipfile.ZipFile(RAIZ / "Tomato Disease Dataset.zip")
    for r in zf.namelist():
        if r.lower().endswith(".jpg"):
            im = Image.open(io.BytesIO(zf.read(r))); im.draft("RGB", (400, 400))
            im = im.convert("RGB"); im.thumbnail((336, 336)); fotos.append(im)
    # Datasets agregados después (TOM2024, TLID, Tuta), ya preparados en data/procesado.
    # Se toma una muestra de cada uno para que el banco no crezca demasiado.
    rng = np.random.default_rng(1)
    for prefijo in ("tom", "tlid", "tuta", "tuta1", "bd", "pdoc", "acaro"):
        rutas = sorted((RAIZ / "data" / "procesado").glob(f"*/{prefijo}_*.jpg"))
        for r in rng.permutation(rutas)[:1200]:
            im = Image.open(r).convert("RGB"); im.thumbnail((336, 336)); fotos.append(im)
    # Fotos de hongos y virus de TOM2024: también son tomate aunque no se diagnostiquen.
    tom = RAIZ / "TOM2024.zip"
    if tom.exists():
        zf = zipfile.ZipFile(tom)
        otras = [r for r in zf.namelist() if "/CATA-English/tomato_diseases/" in r and r.lower().endswith(".jpg")
                 and r.split("/")[4] in ("alternaria_d", "virosis_d", "tomato_late_blight_d", "Blossom_end_rot_d", "sunburn_d")]
        for r in rng.permutation(otras)[:800]:
            im = Image.open(io.BytesIO(zf.read(r))).convert("RGB"); im.thumbnail((336, 336)); fotos.append(im)
    return fotos


def puntuar(emb, textos, banco, escala=100.0):
    logits = escala * emb @ textos.T
    prob = logits.softmax(-1)[:, :len(POSITIVOS)].sum(-1)
    sim = (emb @ banco.T).topk(5, dim=-1).values.mean(-1)
    return prob, sim


def main():
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    modelo, prepro, tok = cargar_clip(dispositivo)
    with torch.no_grad():
        t = modelo.encode_text(tok(POSITIVOS + NEGATIVOS).to(dispositivo)).float()
        textos = torch.nn.functional.normalize(t, dim=-1).cpu()

    fotos = todas_las_fotos_de_tomate()
    print("fotos de tomate:", len(fotos))
    emb = embeber_imagenes(modelo, prepro, fotos, dispositivo)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(emb))
    ref, prueba = emb[idx[: int(0.8 * len(emb))]], emb[idx[int(0.8 * len(emb)):]]

    # negativos locales para comprobar: fondos de pantalla de Windows
    neg_rutas = [p for p in Path("C:/Windows/Web").rglob("*.jpg")]
    neg = [Image.open(p).convert("RGB") for p in neg_rutas]
    neg_emb = embeber_imagenes(modelo, prepro, neg, dispositivo)

    pp, ps = puntuar(prueba, textos, ref)
    np_, ns = puntuar(neg_emb, textos, ref)
    print(f"tomate  prob zero-shot p1={np.percentile(pp, 1):.3f} p5={np.percentile(pp, 5):.3f} | sim p1={np.percentile(ps, 1):.3f} p5={np.percentile(ps, 5):.3f}")
    print(f"no-tom  prob zero-shot max={np_.max():.3f} media={np_.mean():.3f} | sim max={ns.max():.3f} media={ns.mean():.3f}")

    # Es tomate si: prob zero-shot alta, o muy parecido a las fotos de referencia
    umbral_prob, umbral_sim = 0.5, float(np.percentile(ps, 2))
    acepta_pos = ((pp >= umbral_prob) | (ps >= umbral_sim)).float().mean()
    acepta_neg = ((np_ >= umbral_prob) | (ns >= umbral_sim)).float().mean()
    print(f"umbral sim={umbral_sim:.3f} -> tomates aceptados {acepta_pos:.3%}, no-tomates aceptados {acepta_neg:.3%}")

    SALIDA.mkdir(parents=True, exist_ok=True)
    torch.save({"textos": textos.half(), "banco": emb.half(), "n_pos": len(POSITIVOS),
                "umbral_prob": umbral_prob, "umbral_sim": umbral_sim,
                "modelo": MODELO_CLIP, "pesos": PESOS_CLIP}, SALIDA / "filtro_tomate.pt")


if __name__ == "__main__":
    main()
