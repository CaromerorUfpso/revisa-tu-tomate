# Revisa tu Tomate: detector de plagas y bacterias en tomate

Examen final de Redes Neuronales Artificiales, Ingeniería de Sistemas, UFPSO.

| Integrante | Código |
|---|---|
| Cristian Albeiro Romero Rincón | 0192261 |
| Luis Fernando Galindo Quintero | 0192178 |
| Brian Matheo Álvarez Pacheco | 0192219 |

Una red neuronal convolucional (ConvNeXt-Tiny con transfer learning) que recibe la foto de una hoja, planta o fruto de tomate y dice si está sana, si tiene una plaga o si tiene una bacteria. En el conjunto de prueba acierta el 93,1 % (exactitud balanceada). La línea base MLP llega a 71,5 %.

## Qué hay en este repositorio

```
revisa-tu-tomate/
├── README.md                  Este archivo
├── DetectorTomate/            Entrenamiento y evaluación (Google Colab)
│   ├── Detector_Tomate.ipynb  Cuaderno completo: datos, EDA, partición, MLP, ConvNeXt,
│   │                          curvas, evaluación en prueba, comparación y exportación a ONNX
│   ├── README.md              Instrucciones detalladas del cuaderno
│   ├── requirements.txt       Dependencias de Python
│   ├── datos/                 Datos procesados (datos_procesados.zip) y etiquetas dudosas
│   ├── modelo/                Modelos entrenados y resultados
│   └── scripts_originales/    Scripts con los que se prepararon los datos en local
└── App_RevisaTuTomate/        Aplicación web que usa el modelo
    ├── Iniciar.bat            Abre la aplicación con doble clic (Windows)
    ├── LEEME.txt              Instrucciones para el usuario final
    └── servidor/              Servidor Node.js, página web y modelos en ONNX
```

## Archivos pesados (en Google Drive)

GitHub no acepta archivos de más de 100 MB, así que los modelos entrenados, el zip de datos y los modelos ONNX de la aplicación no están en el repositorio. Están en la carpeta de entrega en Google Drive, con la misma estructura de carpetas:

Enlace a la carpeta completa:https://drive.google.com/drive/folders/1dHs7b0dyjx2Kow5smNzVQSEAneh28qJK?usp=sharing

| Archivo | Tamaño | Va en |
|---|---|---|
| `datos_procesados.zip` | 760 MB | `DetectorTomate/datos/` |
| `clasificador.pt` | 111 MB | `DetectorTomate/modelo/` |
| `clasificador.onnx` | 111 MB | `DetectorTomate/modelo/` y `App_RevisaTuTomate/servidor/modelo/` |
| `mlp.pt` | 26 MB | `DetectorTomate/modelo/` |
| `filtro_tomate.pt` | 11 MB | `DetectorTomate/modelo/` |
| `clip_imagen.onnx`, `filtro_banco.bin`, `filtro_textos.bin` | 374 MB | `App_RevisaTuTomate/servidor/modelo/` |

## Quién hizo qué

| Integrante | Parte | Archivos en el repositorio |
|---|---|---|
| Cristian Albeiro Romero Rincón | Modelo y entrenamiento | Cuaderno, README, requirements, `entrenar.py`, `exportar_onnx.py` |
| Luis Fernando Galindo Quintero | Datos | Scripts de descarga, preparación, filtro CLIP y EDA; etiquetas dudosas |
| Brian Matheo Álvarez Pacheco | Evaluación y aplicación | Reporte de prueba, historiales de entrenamiento y la aplicación web |

## Los modelos entrenados

Están en `DetectorTomate/modelo/`:

| Archivo | Qué es |
|---|---|
| `clasificador.pt` | Pesos de ConvNeXt-Tiny (PyTorch), el modelo final |
| `clasificador.onnx` | El mismo modelo exportado a ONNX, el que usa la app |
| `mlp.pt` | Pesos de la línea base MLP |
| `reporte_prueba.txt` | Métricas en prueba de los dos modelos, matriz de confusión y acierto por fuente |
| `historial.json`, `historial_mlp.json` | Pérdida y exactitud por época (curvas de aprendizaje) |
| `config.json` | Clases, tamaño de entrada y normalización |
| `filtro_tomate.pt` | Filtro CLIP que decide si una foto es de tomate (lo usa la app) |

## Cómo ejecutar el cuaderno (Google Colab)

1. Tenga la carpeta `DetectorTomate` en su Google Drive. Lo más simple es subirla a **Mi unidad**. Si se la compartieron, agregue un acceso directo en Mi unidad (clic derecho → Organizar → Añadir acceso directo), porque Colab no ve las carpetas de "Compartido conmigo". El cuaderno busca la carpeta solo, esté donde esté dentro de Mi unidad.
2. Abra `Detector_Tomate.ipynb` con Google Colaboratory.
3. Active la GPU: `Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU`.
4. Ejecute las celdas en orden (`Entorno de ejecución → Ejecutar todas`, o Mayús + Intro celda por celda si Colab lo pide).

Con `ENTRENAR = False` (como viene) el cuaderno carga los modelos entregados y los evalúa sobre el conjunto de prueba. Tarda unos 5 minutos, casi todo en descomprimir los datos. Para reentrenar todo desde cero se cambia a `ENTRENAR = True`; en una T4 tarda alrededor de una hora. Los detalles están en `DetectorTomate/README.md`.

## Cómo abrir la aplicación

1. Instale Node.js (versión LTS) desde https://nodejs.org si no lo tiene.
2. Haga doble clic en `App_RevisaTuTomate/Iniciar.bat`. La primera vez instala las dependencias, lo que tarda un par de minutos.
3. Se abre el navegador en `http://localhost:5000`. Suba una foto de tomate.

Para ver la pérdida económica estimada, llene los datos del cultivo (hectáreas, precio de la caja de 25 kg y porcentaje de plantas afectadas). La aplicación no necesita internet ni GPU.

## Datos

`DetectorTomate/datos/datos_procesados.zip` (760 MB) tiene las 19 770 imágenes ya procesadas, en carpetas `sano/`, `plaga/` y `bacteria/`. Vienen de 9 datasets públicos; la lista completa con sus identificadores está en `DetectorTomate/README.md` y en el documento. Los zips originales pesan unos 7 GB y no se incluyen; `scripts_originales/descargar_datasets.py` y `preparar_datos.py` permiten regenerar el zip desde ellos.
