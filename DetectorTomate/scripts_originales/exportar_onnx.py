"""Convierte los modelos entrenados a ONNX para que el servidor Node.js los use.

Genera en servidor/modelo/:
  clasificador.onnx   ConvNeXt (sano / plaga / bacteria)
  clip_imagen.onnx    codificador de imágenes de CLIP (filtro "¿es un tomate?")
  filtro_textos.bin   embeddings de las frases (float32)
  filtro_banco.bin    embeddings de las fotos de tomate de referencia (float32)
  config.json         clases, tamaños, normalización y umbrales
"""
import json
from pathlib import Path

import numpy as np
import open_clip
import timm
import torch

RAIZ = Path(__file__).resolve().parent
ENTRADA = RAIZ / "salida"
SALIDA = RAIZ.parent / "servidor" / "modelo"
SALIDA.mkdir(parents=True, exist_ok=True)


def exportar(modelo, ejemplo, ruta):
    torch.onnx.export(modelo, ejemplo, ruta, input_names=["entrada"], output_names=["salida"],
                      dynamic_axes={"entrada": {0: "lote"}, "salida": {0: "lote"}}, opset_version=17, dynamo=False)


def main():
    cfg = json.loads((ENTRADA / "config.json").read_text(encoding="utf-8"))
    clasif = timm.create_model(cfg["arquitectura"], pretrained=False, num_classes=len(cfg["clases"]))
    clasif.load_state_dict(torch.load(ENTRADA / "clasificador.pt", map_location="cpu"))
    clasif.eval()
    exportar(clasif, torch.randn(1, 3, cfg["tam"], cfg["tam"]), SALIDA / "clasificador.onnx")

    filtro = torch.load(ENTRADA / "filtro_tomate.pt", map_location="cpu")
    clip, _, prepro = open_clip.create_model_and_transforms(filtro["modelo"], pretrained=filtro["pesos"])
    clip.eval()

    class CodificadorImagen(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return torch.nn.functional.normalize(self.m.encode_image(x), dim=-1)

    tam_clip = clip.visual.image_size[0] if isinstance(clip.visual.image_size, (tuple, list)) else clip.visual.image_size
    exportar(CodificadorImagen(clip), torch.randn(1, 3, tam_clip, tam_clip), SALIDA / "clip_imagen.onnx")

    textos = filtro["textos"].float().numpy()
    banco = filtro["banco"].float().numpy()
    textos.astype(np.float32).tofile(SALIDA / "filtro_textos.bin")
    banco.astype(np.float32).tofile(SALIDA / "filtro_banco.bin")

    norm = next(t for t in prepro.transforms if t.__class__.__name__ == "Normalize")
    (SALIDA / "config.json").write_text(json.dumps({
        "clasificador": {"clases": cfg["clases"], "tam": cfg["tam"], "media": cfg["media"], "desv": cfg["desv"],
                         "val_exactitud_balanceada": cfg["val_exactitud_balanceada"]},
        "filtro": {"tam": tam_clip, "media": list(norm.mean), "desv": list(norm.std),
                   "dim": int(textos.shape[1]), "n_textos": int(textos.shape[0]), "n_positivos": filtro["n_pos"],
                   "n_banco": int(banco.shape[0]), "umbral_prob": filtro["umbral_prob"], "umbral_sim": filtro["umbral_sim"]},
    }, indent=2), encoding="utf-8")
    print("Exportado en", SALIDA)


if __name__ == "__main__":
    main()
