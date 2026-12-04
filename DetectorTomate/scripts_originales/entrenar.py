"""Entrena el clasificador sano / plaga / bacteria.

Modelo: ConvNeXt-Tiny preentrenado en ImageNet-22k (transfer learning).
- Activación GELU (interna de ConvNeXt) y Softmax en la salida.
- Optimizador AdamW con decaimiento de pesos, warmup + coseno.
- Pérdida entropía cruzada con label smoothing.
- Muestreo balanceado por clase (hay muchas más imágenes de bacteria).
- Aumentos fuertes (recortes, giros, color) para que el modelo generalice a fotos reales.
- Mixed precision (AMP) en GPU y EMA de pesos para un modelo final más estable.

Uso:
  python entrenar.py                 entrena desde los pesos de ImageNet (30 épocas)
  python entrenar.py --afinar        parte del modelo actual y lo afina (máx. 10 épocas)
  python entrenar.py --reanudar      continúa un entrenamiento interrumpido
Se detiene solo si la validación no mejora en --paciencia épocas seguidas.
"""
import argparse, copy, json, random, re, time
from collections import Counter
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "procesado"
SALIDA = RAIZ / "entrenamiento" / "salida"
CLASES = ["sano", "plaga", "bacteria"]
TAM = 288
EPOCAS = 30
LOTE = 24
MUESTRAS_POR_EPOCA = 4800
SEMILLA = 42
PUNTO_CONTROL = SALIDA / "punto_control.pt"
# Fotos de Tuta cuya etiqueta contradice lo que se ve (p. ej. "con Tuta" sin daño visible).
# Se excluyen del entrenamiento, pero se mantienen en la validación.
DUDOSAS = RAIZ / "entrenamiento" / "tuta_dudosas.json"

random.seed(SEMILLA); np.random.seed(SEMILLA); torch.manual_seed(SEMILLA)
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"


def grupo(p: Path):
    # Lo que va después de "__" es una variante (recorte, fecha) de la misma foto o planta.
    return p.stem.split("__")[0]


def fuente(p: Path):
    return p.stem.split("_")[0]


FUENTES_V2 = {"hoja", "campo", "tom", "tlid", "tuta"}   # las del modelo del 2026-09-25


def dividir(val_frac=0.15):
    # Primero las fuentes del modelo anterior, con el mismo orden aleatorio de antes, para que
    # su partición no cambie; después las fuentes nuevas. Así ninguna foto que el modelo anterior
    # vio al entrenar cae en la validación, y la comparación entre ambos es justa.
    train, val = [], []
    for nuevas in (False, True):
        t, v = _dividir(val_frac, lambda f: (fuente(f) in FUENTES_V2) != nuevas)
        train += t; val += v
    return train, val


def _dividir(val_frac, incluir):
    train, val = [], []
    for ci, c in enumerate(CLASES):
        grupos = {}
        for f in sorted((DATOS / c).glob("*.jpg")):
            if not incluir(f):
                continue
            grupos.setdefault(grupo(f), []).append((f, ci))
        claves = sorted(grupos)
        random.shuffle(claves)
        corte = int(len(claves) * val_frac)
        for k in claves[:corte]:
            # en validación solo la imagen original (sin recortes)
            val += [x for x in grupos[k] if "__recorte" not in x[0].name]
        for k in claves[corte:]:
            train += grupos[k]
    return train, val


MEDIA, DESV = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
tf_train = T.Compose([
    T.RandomResizedCrop(TAM, scale=(0.35, 1.0), ratio=(0.75, 1.33)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(25),
    T.ColorJitter(0.35, 0.35, 0.3, 0.04),
    T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.25),
    T.RandomGrayscale(0.03),
    T.ToTensor(), T.Normalize(MEDIA, DESV),
    T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])
tf_val = T.Compose([T.Resize(TAM), T.CenterCrop(TAM), T.ToTensor(), T.Normalize(MEDIA, DESV)])


class Imagenes(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, y = self.items[i]
        return self.tf(Image.open(f).convert("RGB")), y


def evaluar(modelo, cargador):
    modelo.eval()
    ys, ps = [], []
    with torch.no_grad(), torch.autocast(dispositivo, enabled=dispositivo == "cuda"):
        for x, y in cargador:
            x = x.to(dispositivo)
            # TTA: promedio con la imagen volteada
            p = modelo(x).softmax(1) + modelo(torch.flip(x, [3])).softmax(1)
            ps.append(p.argmax(1).cpu()); ys.append(y)
    ys, ps = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    # exactitud balanceada: promedio del acierto de cada clase
    recall = [(ps[ys == c] == c).mean() for c in range(len(CLASES))]
    return float(np.mean(recall)), ys, ps


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--afinar", action="store_true")
    args.add_argument("--reanudar", action="store_true")
    args.add_argument("--paciencia", type=int, default=4)
    args = args.parse_args()
    epocas = 10 if args.afinar else EPOCAS
    lr = 5e-5 if args.afinar else 2e-4

    train, val = dividir()
    dudosas = set(json.loads(DUDOSAS.read_text(encoding="utf-8"))) if DUDOSAS.exists() else set()
    es_dudosa = lambda f: f"{f.parent.name}/{f.name}" in dudosas
    antes = len(train)
    train = [(f, y) for f, y in train if not es_dudosa(f)]
    print(f"excluidas del entrenamiento por etiqueta dudosa: {antes - len(train)}")
    print("train", Counter(CLASES[y] for _, y in train), "| val", Counter(CLASES[y] for _, y in val))

    # Cada clase pesa lo mismo y, dentro de cada clase, cada dataset de origen pesa lo mismo.
    cuenta = Counter((y, fuente(f)) for f, y in train)
    fuentes_por_clase = Counter(y for y, _ in cuenta)
    pesos = [1.0 / (fuentes_por_clase[y] * cuenta[(y, fuente(f))]) for f, y in train]
    muestreador = WeightedRandomSampler(pesos, num_samples=MUESTRAS_POR_EPOCA, replacement=True)
    dl_train = DataLoader(Imagenes(train, tf_train), batch_size=LOTE, sampler=muestreador,
                          num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
    dl_val = DataLoader(Imagenes(val, tf_val), batch_size=32, num_workers=2)

    modelo = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=not args.afinar,
                               num_classes=len(CLASES), drop_path_rate=0.2).to(dispositivo)
    if args.afinar:
        modelo.load_state_dict(torch.load(SALIDA / "clasificador.pt", map_location=dispositivo))
    ema = copy.deepcopy(modelo).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=0.05)
    pasos = epocas * len(dl_train)
    calentamiento = (1 if args.afinar else 2) * len(dl_train)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / calentamiento if s < calentamiento
                                              else 0.5 * (1 + np.cos(np.pi * (s - calentamiento) / (pasos - calentamiento))))
    criterio = nn.CrossEntropyLoss(label_smoothing=0.1)
    escalador = torch.amp.GradScaler(enabled=dispositivo == "cuda")

    mejor, mejor_estado, inicio, sin_mejora = -1, None, 0, 0
    if args.reanudar and PUNTO_CONTROL.exists():
        pc = torch.load(PUNTO_CONTROL, map_location=dispositivo, weights_only=False)
        modelo.load_state_dict(pc["modelo"]); ema.load_state_dict(pc["ema"])
        opt.load_state_dict(pc["opt"]); sched.load_state_dict(pc["sched"]); escalador.load_state_dict(pc["escalador"])
        mejor, mejor_estado, inicio, sin_mejora = pc["mejor"], pc["mejor_estado"], pc["epoca"], pc["sin_mejora"]
        print(f"reanudando desde la época {inicio + 1}")

    for ep in range(inicio, epocas):
        modelo.train()
        total = 0
        for x, y in dl_train:
            x, y = x.to(dispositivo, non_blocking=True), y.to(dispositivo, non_blocking=True)
            with torch.autocast(dispositivo, enabled=dispositivo == "cuda"):
                perdida = criterio(modelo(x), y)
            opt.zero_grad(set_to_none=True)
            escalador.scale(perdida).backward()
            escalador.unscale_(opt)
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            escalador.step(opt); escalador.update(); sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.state_dict().values(), modelo.state_dict().values()):
                    if pe.dtype.is_floating_point:
                        pe.mul_(0.998).add_(pm.detach(), alpha=0.002)
                    else:
                        pe.copy_(pm)
            total += perdida.item()
        acc, _, _ = evaluar(ema, dl_val)
        print(f"época {ep + 1:2d}/{epocas}  pérdida {total / len(dl_train):.4f}  val exactitud balanceada {acc:.4f}", flush=True)
        if acc > mejor:
            mejor, mejor_estado, sin_mejora = acc, copy.deepcopy(ema.state_dict()), 0
        else:
            sin_mejora += 1
        SALIDA.mkdir(parents=True, exist_ok=True)
        torch.save({"modelo": modelo.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "escalador": escalador.state_dict(), "epoca": ep + 1,
                    "mejor": mejor, "mejor_estado": mejor_estado, "sin_mejora": sin_mejora}, PUNTO_CONTROL)
        if sin_mejora >= args.paciencia:
            print(f"sin mejora en {args.paciencia} épocas: se detiene", flush=True)
            break

    ema.load_state_dict(mejor_estado)
    acc, ys, ps = evaluar(ema, dl_val)
    reporte = classification_report(ys, ps, target_names=CLASES, digits=4)
    fuentes_val = np.array([fuente(f) for f, _ in val])
    por_fuente = "\nAcierto por clase y fuente:\n" + "\n".join(
        f"  {CLASES[c]:9s} {s:6s} {(ps[(ys == c) & (fuentes_val == s)] == c).mean():.4f}  (n={((ys == c) & (fuentes_val == s)).sum()})"
        for c in range(len(CLASES)) for s in sorted(set(fuentes_val[ys == c])))
    reporte += por_fuente
    limpia = np.array([not es_dudosa(f) for f, _ in val])
    bal_limpia = lambda y, p: np.mean([(p[limpia & (y == c)] == c).mean() for c in range(len(CLASES))])
    reporte += f"\n\nExactitud balanceada sin las {int((~limpia).sum())} fotos de etiqueta dudosa: {bal_limpia(ys, ps):.4f}\n"
    print(reporte); print(confusion_matrix(ys, ps))

    # Comparación con el modelo anterior sobre la misma validación
    anterior = SALIDA / "clasificador.pt"
    if anterior.exists():
        viejo = timm.create_model("convnext_tiny", pretrained=False, num_classes=len(CLASES)).to(dispositivo)
        viejo.load_state_dict(torch.load(anterior, map_location=dispositivo))
        acc_v, ys_v, ps_v = evaluar(viejo, dl_val)
        comp = (f"\nModelo anterior en esta misma validación: exactitud balanceada {acc_v:.4f}"
                f" (sin dudosas: {bal_limpia(ys_v, ps_v):.4f})\n" + classification_report(ys_v, ps_v, target_names=CLASES, digits=4))
        print(comp); reporte += comp
        respaldo = SALIDA / ("anterior_" + time.strftime("%Y%m%d_%H%M"))
        respaldo.mkdir(parents=True, exist_ok=True)
        for f in ("clasificador.pt", "config.json", "reporte_validacion.txt"):
            if (SALIDA / f).exists():
                (SALIDA / f).replace(respaldo / f)

    SALIDA.mkdir(parents=True, exist_ok=True)
    torch.save(ema.state_dict(), SALIDA / "clasificador.pt")
    (SALIDA / "config.json").write_text(json.dumps({
        "arquitectura": "convnext_tiny", "clases": CLASES, "tam": TAM,
        "media": MEDIA, "desv": DESV, "val_exactitud_balanceada": acc,
    }, indent=2), encoding="utf-8")
    (SALIDA / "reporte_validacion.txt").write_text(
        reporte + "\nMatriz de confusión (filas=real, columnas=predicho, orden " + str(CLASES) + ")\n"
        + str(confusion_matrix(ys, ps)), encoding="utf-8")
    PUNTO_CONTROL.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
