# Revisa tu Tomate: detector de plagas y bacterias en tomate

Clasificador de imágenes que recibe una foto de una hoja, planta o fruto de tomate y dice si está **sana**, si tiene una **plaga** (*Tuta absoluta*, ácaros, minador, mosca blanca, pulgón, *Helicoverpa*) o si tiene una **bacteria** (mancha bacteriana por *Xanthomonas* o marchitez bacteriana por *Ralstonia solanacearum*).

- **Modelo:** ConvNeXt-Tiny preentrenado en ImageNet-22k y ajustado a 3 clases.
- **Línea base:** un perceptrón multicapa (MLP) entrenado con las mismas fotos.
- **Datos:** 19 770 imágenes de 9 datasets públicos, divididas 70/15/15 en entrenamiento, validación y prueba, sin fuga.
- **Resultado en prueba (2 731 fotos):** ConvNeXt 93,1 % de exactitud balanceada y F1 macro de 0,933. El MLP se queda en 71,5 % y 0,675.

---

## Contenido

```
DetectorTomate/
├── Detector_Tomate.ipynb        Cuaderno de Google Colab: datos, EDA, partición, MLP, ConvNeXt,
│                                entrenamiento, curvas, evaluación en prueba, comparación y ONNX
├── README.md                    Este archivo
├── requirements.txt             Dependencias
├── datos/
│   ├── datos_procesados.zip     Imágenes listas para entrenar (sano/, plaga/, bacteria/)
│   ├── tuta_dudosas.json        Fotos de Tuta con etiqueta dudosa (no se usan para entrenar)
│   └── file_labels.csv          Etiquetas originales del dataset Tuta parte 1
├── modelo/
│   ├── clasificador.pt          PESOS DEL MODELO FINAL (ConvNeXt-Tiny, PyTorch)
│   ├── clasificador.onnx        El mismo modelo en ONNX (lo usa la aplicación web)
│   ├── mlp.pt                   Pesos de la línea base MLP
│   ├── config.json              Clases, tamaño de entrada y normalización
│   ├── reporte_prueba.txt       Métricas en prueba de los dos modelos
│   ├── historial.json           Pérdida y exactitud por época de ConvNeXt
│   ├── historial_mlp.json       Pérdida y exactitud por época del MLP
│   └── filtro_tomate.pt         Filtro CLIP "¿es un tomate?" que usa la aplicación web
└── scripts_originales/          Scripts .py con los que se prepararon los datos en local
```

---

## Cómo ejecutarlo en Google Colab

1. **Subir la carpeta a Drive.** Sube la carpeta `DetectorTomate` completa a la raíz de **Mi unidad**. Debe quedar en `Mi unidad/DetectorTomate/`.
2. **Abrir el cuaderno.** En Drive, doble clic en `Detector_Tomate.ipynb` → **Abrir con → Google Colaboratory**.
3. **Activar la GPU.** `Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU → Guardar`.
4. **Ejecutar.** `Entorno de ejecución → Ejecutar todas`. Cuando lo pida, autoriza el acceso a Google Drive. Si el cuaderno está compartido, Colab puede pedir que las celdas se ejecuten una por una: en ese caso, Mayús + Intro desde la primera celda hasta la última.

Por defecto el cuaderno tiene `ENTRENAR = False`. Así carga `modelo/clasificador.pt` y `modelo/mlp.pt`, evalúa los dos sobre el conjunto de prueba y muestra las métricas, la matriz de confusión, las curvas guardadas, la comparación y ejemplos de errores. Tarda unos 5 minutos, casi todo en descomprimir los datos.

Si la carpeta quedó con otro nombre o en otra ubicación, cambia `CARPETA_DRIVE` en la celda de configuración. La celda "Sube una foto de tomate (opcional)" se queda esperando un archivo: sube una foto o dale "Cancel upload" para seguir.

### Reproducir el entrenamiento

1. En la celda de configuración cambia `ENTRENAR = False` por `ENTRENAR = True`.
2. Ejecuta todas las celdas.

Entrena el MLP (unos minutos) y después ConvNeXt desde los pesos de ImageNet, con la misma partición (semilla 42). En una T4 tarda alrededor de una hora. Al terminar guarda en `modelo/` los pesos nuevos, los historiales, `config.json` y `reporte_prueba.txt`.

Colab gratis puede desconectarse. En cada época se guarda `modelo/punto_control.pt` en Drive; si se corta, vuelve a ejecutar todo con `ENTRENAR = True` y continúa desde la última época guardada (`REANUDAR = True`).

Por el no determinismo de la GPU, las métricas pueden variar unas décimas respecto al modelo entregado.

### Cambios en vivo

Todos los hiperparámetros están en la celda de configuración: `LR`, `EPOCAS`, `PACIENCIA`, `LOTE`, `WEIGHT_DECAY`, `DROP_PATH`, `LABEL_SMOOTHING` para ConvNeXt, y `MLP_OCULTAS`, `MLP_DROPOUT`, `MLP_LR`, `MLP_EPOCAS` para el MLP. Para un cambio rápido en la sustentación conviene tocar el MLP (por ejemplo, `MLP_OCULTAS = (1024, 512, 256)` agrega una capa), porque reentrena en pocos minutos.

---

## Dependencias

Colab ya trae casi todo. El cuaderno instala solo lo que falta.

| Paquete | Uso |
|---|---|
| Python ≥ 3.10 | |
| torch ≥ 2.1, torchvision ≥ 0.16 | Red neuronal, transformaciones y aumento de datos |
| timm ≥ 0.9 | Arquitectura ConvNeXt-Tiny y pesos preentrenados |
| scikit-learn ≥ 1.3 | Reporte de clasificación, F1 y matriz de confusión |
| numpy, pandas, matplotlib, Pillow | Datos, tablas y gráficas |
| onnx, onnxruntime | Exportación del modelo para la aplicación web |

Para ejecutarlo fuera de Colab: `pip install -r requirements.txt`.

---

## Datos

### Fuentes

| Código | Dataset | Clases que aporta |
|---|---|---|
| tlid | TLID, Tomato Leaf Image Dataset (Brasil, invernadero) | sano, plaga, bacteria |
| tuta | *Tuta absoluta* parte 2, Zenodo 4305416 (Tanzania) | sano, plaga |
| tom | TOM2024, categoría A (Burkina Faso) | sano, plaga, bacteria |
| tuta1 | *Tuta absoluta* parte 1, Zenodo (Tanzania) | sano, plaga |
| acaro | Ácaros y pulgones, Mendeley rbgx99ym6j (México) | plaga |
| campo | Tomato Disease Dataset (campo, Corea) | bacteria |
| bd | Mendeley jttrv2w27r (Bangladesh) | sano, plaga, bacteria |
| hoja | Tomato Leaf Disease (estilo PlantVillage) | sano, plaga, bacteria |
| pdoc | PlantDoc (internet) | sano, plaga, bacteria |

| Clase | Imágenes |
|---|---|
| sano | 6 846 |
| plaga | 8 674 |
| bacteria | 4 250 |
| **Total** | **19 770** |

### Preprocesamiento

`datos_procesados.zip` es el resultado de `scripts_originales/preparar_datos.py`, que parte de los zips originales (unos 7 GB):

1. Mapeo de las categorías originales a sano, plaga o bacteria. Hongos y virus no se usan.
2. Eliminación de duplicados exactos por hash MD5.
3. Corrección de orientación EXIF y conversión a RGB.
4. Redimensionado a un lado máximo de 512 px y guardado en JPG con calidad 92.
5. Recortes de las cajas anotadas en las fotos de campo (mínimo 200 × 200 px).
6. Filtrado con CLIP de las fotos de café que venían mezcladas en el dataset de ácaros.
7. Descarte de 47 fotos de Tuta parte 1 cuya etiqueta contradice `file_labels.csv`.

Cada archivo se llama `<fuente>_<grupo>[__<variante>].jpg`. La fuente sirve para balancear y el grupo une los recortes de una misma foto y las fotos de una misma planta en distintas fechas.

Para regenerar el zip desde cero (en local, no en Colab):
```
python scripts_originales/descargar_datasets.py
python scripts_originales/preparar_datos.py
```
Los zips originales deben estar en la carpeta raíz del proyecto. Estos scripts son la versión local con la que se preparó el proyecto al inicio; el entrenamiento y la evaluación oficiales son los del cuaderno.

---

## Entrenamiento

| Parámetro | ConvNeXt-Tiny | MLP (línea base) |
|---|---|---|
| Entrada | 288 × 288 px, normalización de ImageNet | 64 × 64 px aplanados (12 288 valores) |
| Arquitectura | ConvNeXt-Tiny preentrenada, cabeza de 3 clases (27,8 M parámetros) | 12 288 → 512 → 256 → 3, BatchNorm, ReLU, dropout 0,3 (6,4 M parámetros) |
| Partición | 70 % entrenamiento / 15 % validación / 15 % prueba, por grupos, estratificada por clase y fuente, semilla 42 | La misma |
| Balance | Muestreo balanceado por clase y fuente, 4 800 muestras por época | Pesos por clase en la pérdida |
| Pérdida | Entropía cruzada con *label smoothing* 0,1 | Entropía cruzada |
| Optimizador | AdamW, lr 2·10⁻⁴, *weight decay* 0,05, calentamiento + coseno | Adam, lr 10⁻³, *weight decay* 10⁻⁴ |
| Lote | 24 | 256 |
| Épocas | Máximo 30, paciencia 5 | Máximo 40, paciencia 8 |
| Regularización | Aumento de datos, *drop path* 0,2, *weight decay*, EMA de pesos (0,998) | Dropout, BatchNorm, volteo horizontal |
| Otros | Precisión mixta, recorte de gradiente a 1,0, TTA con volteo | |

| Conjunto | Sano | Plaga | Bacteria | Total |
|---|---|---|---|---|
| Entrenamiento | 4 722 | 6 143 | 2 937 | 13 802 |
| Validación | 1 050 | 1 228 | 431 | 2 709 |
| Prueba | 1 041 | 1 259 | 431 | 2 731 |

ConvNeXt entrenó las 30 épocas y su mejor época fue la 27. El MLP paró en la época 19 y se quedó con la 11.

## Resultados en prueba

| Modelo | Exactitud | Exactitud balanceada | F1 macro |
|---|---|---|---|
| MLP (línea base) | 0,6748 | 0,7149 | 0,6751 |
| **ConvNeXt-Tiny** | **0,9312** | **0,9312** | **0,9330** |

| Clase (ConvNeXt) | Precisión | Recall | F1 |
|---|---|---|---|
| Sano | 0,9075 | 0,9520 | 0,9292 |
| Plaga | 0,9443 | 0,9158 | 0,9298 |
| Bacteria | 0,9545 | 0,9258 | 0,9399 |

En validación ConvNeXt dio 0,9315 de exactitud balanceada, casi lo mismo que en prueba. Sin las fotos de etiqueta dudosa, la exactitud balanceada en prueba es 0,9397. La matriz de confusión y el acierto por fuente están en `modelo/reporte_prueba.txt`.

---

## Cargar el modelo en otro código

```python
import timm, torch
modelo = timm.create_model("convnext_tiny", pretrained=False, num_classes=3)
modelo.load_state_dict(torch.load("modelo/clasificador.pt", map_location="cpu"))
modelo.eval()
# Entrada: imagen RGB redimensionada a 288 px, recorte central 288×288,
# normalizada con media (0.485, 0.456, 0.406) y desviación (0.229, 0.224, 0.225).
# Salida: 3 valores en el orden ["sano", "plaga", "bacteria"]; aplicar softmax.
```

El resultado es orientativo. Si la planta está muy afectada, consulta a un agrónomo.
