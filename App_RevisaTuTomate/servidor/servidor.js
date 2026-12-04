// Servidor local de "Revisa tu tomate".
// 1. CLIP decide si en la foto hay un tomate (planta, hoja o fruto).
// 2. Si lo hay, la red ConvNeXt dice si está sano, tiene plaga o tiene bacteria.
import express from "express";
import multer from "multer";
import sharp from "sharp";
import ort from "onnxruntime-node";
import { existsSync, readFileSync } from "node:fs";
import { networkInterfaces } from "node:os";
import { exec } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";

const DIR = path.dirname(fileURLToPath(import.meta.url));
const MODELO = path.join(DIR, "modelo");
const PUERTO = Number(process.env.PUERTO) || 5000;

const faltan = ["config.json", "clasificador.onnx", "clip_imagen.onnx", "filtro_textos.bin", "filtro_banco.bin"]
  .filter((f) => !existsSync(path.join(MODELO, f)));
if (faltan.length) {
  console.error("\n  No se encontró el modelo entrenado en la carpeta servidor\\modelo.");
  console.error(`  Faltan: ${faltan.join(", ")}`);
  console.error("  Primero hay que entrenar y exportar la red (ver LEEME.txt, sección 'Volver a entrenar').\n");
  process.exit(1);
}

const cfg = JSON.parse(readFileSync(path.join(MODELO, "config.json"), "utf8"));
const leerFloat32 = (archivo) => {
  const b = readFileSync(path.join(MODELO, archivo));
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};
const textos = leerFloat32("filtro_textos.bin");
const banco = leerFloat32("filtro_banco.bin");

const opciones = { graphOptimizationLevel: "all" };
const [clasificador, clip] = await Promise.all([
  ort.InferenceSession.create(path.join(MODELO, "clasificador.onnx"), opciones),
  ort.InferenceSession.create(path.join(MODELO, "clip_imagen.onnx"), opciones),
]);

// Redimensiona el lado corto a `tam`, recorta el centro y normaliza (formato NCHW).
async function aTensor(buffer, tam, media, desv, voltear = false) {
  let img = sharp(buffer).rotate().removeAlpha().resize(tam, tam, { fit: "cover", position: "centre" });
  if (voltear) img = img.flop();
  const { data } = await img.raw().toBuffer({ resolveWithObject: true });
  const plano = tam * tam;
  const t = new Float32Array(3 * plano);
  for (let i = 0; i < plano; i++) {
    for (let c = 0; c < 3; c++) t[c * plano + i] = (data[i * 3 + c] / 255 - media[c]) / desv[c];
  }
  return t;
}

const softmax = (v) => {
  const m = Math.max(...v);
  const e = v.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
};

async function esTomate(buffer) {
  const f = cfg.filtro;
  const x = await aTensor(buffer, f.tam, f.media, f.desv);
  const { salida } = await clip.run({ entrada: new ort.Tensor("float32", x, [1, 3, f.tam, f.tam]) });
  const e = salida.data;
  const d = f.dim;
  // 1) comparación con frases ("una foto de un tomate", "una foto de un perro", ...)
  const logits = [];
  for (let k = 0; k < f.n_textos; k++) {
    let s = 0;
    for (let j = 0; j < d; j++) s += e[j] * textos[k * d + j];
    logits.push(100 * s);
  }
  const probTomate = softmax(logits).slice(0, f.n_positivos).reduce((a, b) => a + b, 0);
  // 2) parecido con las fotos de tomate de los datasets (promedio de los 5 más parecidos)
  const top = [-1, -1, -1, -1, -1];
  for (let k = 0; k < f.n_banco; k++) {
    let s = 0;
    for (let j = 0; j < d; j++) s += e[j] * banco[k * d + j];
    if (s > top[4]) { top[4] = s; top.sort((a, b) => b - a); }
  }
  const parecido = top.reduce((a, b) => a + b, 0) / 5;
  return { tomate: probTomate >= f.umbral_prob || parecido >= f.umbral_sim, probTomate, parecido };
}

async function diagnosticar(buffer) {
  const c = cfg.clasificador;
  const tensores = await Promise.all([false, true].map((v) => aTensor(buffer, c.tam, c.media, c.desv, v)));
  const lote = new Float32Array(2 * tensores[0].length);
  lote.set(tensores[0], 0);
  lote.set(tensores[1], tensores[0].length);
  const { salida } = await clasificador.run({ entrada: new ort.Tensor("float32", lote, [2, 3, c.tam, c.tam]) });
  const n = c.clases.length;
  const p1 = softmax(Array.from(salida.data.slice(0, n)));
  const p2 = softmax(Array.from(salida.data.slice(n, 2 * n)));
  return Object.fromEntries(c.clases.map((clase, i) => [clase, Number(((p1[i] + p2[i]) / 2).toFixed(4))]));
}

const app = express();
const subida = multer({ storage: multer.memoryStorage(), limits: { fileSize: 25 * 1024 * 1024 } });

app.use(express.static(path.join(DIR, "public")));

app.post("/analizar", subida.single("foto"), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: "No llegó ninguna foto." });
  try {
    await sharp(req.file.buffer).metadata();
  } catch {
    return res.status(400).json({ error: "No pudimos abrir ese archivo. Intenta con una foto (JPG o PNG)." });
  }
  try {
    const filtro = await esTomate(req.file.buffer);
    if (!filtro.tomate) {
      return res.json({ resultado: "no_tomate", detalle: { prob_tomate: +filtro.probTomate.toFixed(3), parecido: +filtro.parecido.toFixed(3) } });
    }
    const probabilidades = await diagnosticar(req.file.buffer);
    const resultado = Object.keys(probabilidades).reduce((a, b) => (probabilidades[a] >= probabilidades[b] ? a : b));
    res.json({ resultado, confianza: probabilidades[resultado], probabilidades });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Ocurrió un problema al revisar la foto. Intenta otra vez." });
  }
});

app.use((err, _req, res, _next) => {
  if (err?.code === "LIMIT_FILE_SIZE") return res.status(400).json({ error: "La foto es muy pesada (máximo 25 MB)." });
  console.error(err);
  res.status(500).json({ error: "Ocurrió un problema. Intenta otra vez." });
});

app.listen(PUERTO, "0.0.0.0", () => {
  const url = `http://localhost:${PUERTO}`;
  const red = Object.values(networkInterfaces()).flat().find((i) => i && i.family === "IPv4" && !i.internal);
  console.log("\n  Revisa tu tomate está funcionando.");
  console.log(`  En este computador:  ${url}`);
  if (red) console.log(`  Desde un celular en la misma red wifi:  http://${red.address}:${PUERTO}`);
  console.log("\n  No cierres esta ventana mientras uses la aplicación.\n");
  if (!process.argv.includes("--sin-navegador")) {
    const abrir = process.platform === "win32" ? `start "" "${url}"` : process.platform === "darwin" ? `open ${url}` : `xdg-open ${url}`;
    exec(abrir);
  }
});
