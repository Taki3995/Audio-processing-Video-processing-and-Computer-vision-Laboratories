# Guía de estudio — Laboratorio 5: detección de objetos con Faster R-CNN

Esta guía recorre el notebook [LS5_AVCV_2026_2027.ipynb](./LS5_AVCV_2026_2027.ipynb), sus celdas de código y las funciones auxiliares de [engine.py](./engine.py), [external.py](./external.py) y [utils.py](./utils.py). También explica cómo encajan el conjunto de datos, los pesos guardados y la versión modificada `torchvision_05`.

> **Alcance del material:** en `Lab 5` no hay un PDF separado; el notebook contiene la teoría y la práctica. El ZIP `myVOC4.zip` contiene imágenes, máscaras por instancia, máscaras semánticas y mapas de clases. La carpeta `torchvision_05` es una copia modificada de TorchVision; aquí se explican sus interfaces relevantes para el laboratorio, no cada archivo de esa biblioteca.

---

## 1. Qué hace el laboratorio

El objetivo es detectar los objetos de cuatro categorías en una imagen y devolver, para cada detección:

1. **Dónde está**: una caja delimitadora (*bounding box*) expresada como `(x_min, y_min, x_max, y_max)`.
2. **Qué es**: una etiqueta `bottle`, `chair`, `dining_table` o `sofa`.
3. **Con qué confianza**: una puntuación entre 0 y 1.

Se usa **Faster R-CNN**, un detector de dos etapas:

1. Un **backbone ResNet-50 + FPN** convierte la imagen en mapas de características.
2. La **RPN** (*Region Proposal Network*) genera cajas candidatas (*proposals*) y ajusta sus coordenadas. El objetivo conceptual de esta etapa es encontrar objetos sin decidir todavía su categoría.
3. **RoI pooling / RoIAlign** extrae para cada propuesta una representación de tamaño fijo.
4. El **RoI head** clasifica cada propuesta y vuelve a ajustar la caja para cada clase.
5. Se filtran detecciones débiles y duplicadas mediante umbral de puntuación y NMS.

Durante el entrenamiento el modelo aprende simultáneamente cuatro objetivos:

| Clave del modelo | Qué penaliza |
|---|---|
| `loss_objectness` | Que la RPN no distinga anclas con objeto de anclas de fondo |
| `loss_rpn_box_reg` | Que la regresión de la RPN no acerque las propuestas al objeto |
| `loss_classifier` | Que el clasificador RoI asigne una categoría incorrecta |
| `loss_box_reg` | Que la regresión final de las cajas por clase sea incorrecta |

El notebook contiene dos formas de evaluar. La evaluación llamada **Objectness-RPN** ignora la categoría al comparar las detecciones con la verdad-terreno. La **multiclase** exige además que coincida la categoría. Hay una precisión importante de implementación: la función local evalúa las salidas finales del detector (ya pasaron por los RoI heads), no expone directamente las puntuaciones crudas de objectness de la RPN. Por ello, “RPN” describe la interpretación didáctica de la métrica, pero no es una medición aislada de las salidas internas de la RPN.

---

## 2. Conceptos que hay que dominar

### 2.1 Cajas, coordenadas y etiquetas

Una caja se representa como:

```text
[x_min, y_min, x_max, y_max]
```

`x` crece hacia la derecha y `y` hacia abajo. En el conjunto de datos estas coordenadas están en píxeles de la imagen original. El código de detección de TorchVision redimensiona internamente las imágenes y reescala después las cajas predichas para devolverlas al tamaño original.

El índice de clase es:

| Índice | Nombre |
|---:|---|
| 0 | background |
| 1 | bottle |
| 2 | chair |
| 3 | dining_table |
| 4 | sofa |

La clase `background` es necesaria para que el clasificador pueda rechazar propuestas que no corresponden a una de las cuatro clases de objetos. No es una categoría anotada como objeto en las imágenes.

### 2.2 IoU (Intersection over Union)

Para una caja predicha \(B_p\) y una caja real \(B_g\):

\[
IoU(B_p,B_g)=\frac{|B_p\cap B_g|}{|B_p\cup B_g|}
\]

Su valor está entre 0 y 1:

- `0`: no se solapan.
- `1`: las cajas coinciden exactamente.

El umbral `th_iou` decide qué solapamiento mínimo cuenta como detección correcta. **No cambia las cajas del modelo**; cambia el criterio con el que se juzgan.

### 2.3 Precision, recall y F1

\[
Precision=\frac{TP}{TP+FP},\qquad Recall=\frac{TP}{TP+FN}
\]

- **TP** (*true positive*): detección correcta.
- **FP** (*false positive*): predicción que no corresponde a una instancia real correctamente detectada.
- **FN** (*false negative*): instancia real que no se detectó correctamente.

\[
F1=2\frac{Precision\cdot Recall}{Precision+Recall}
\]

F1 es la media armónica: cae cuando una de las dos medidas es baja. `th_score` modifica qué predicciones se aceptan. Subirlo suele subir precision y bajar recall; bajarlo suele hacer lo contrario.

### 2.4 Anclas (*anchors*) y regresión

En cada posición de un mapa de características, la RPN considera varias cajas de referencia. Cada una tiene una **escala** y una **relación de aspecto**. En este modelo se usan escalas `(32, 64, 128, 256, 512)` y relaciones de aspecto `(0.5, 1.0, 2.0)` en los niveles de FPN correspondientes.

Una ancla es una hipótesis inicial, no la detección final. La regresión predice desplazamientos para moverla y cambiar su tamaño. En la visualización del laboratorio:

- azul: ancla asociada a la predicción;
- rojo: caja final ajustada;
- verde: caja de verdad-terreno.

IoU se usa tanto para asignar etiquetas a anclas durante el entrenamiento como para evaluar predicciones; son dos usos distintos del mismo concepto.

### 2.5 RoI pooling / RoIAlign y FPN

Una propuesta puede tener cualquier tamaño. El RoI head necesita una entrada de tamaño fijo; `MultiScaleRoIAlign` extrae y adapta características de cada propuesta a una cuadrícula `7 × 7`. El tensor conserva 256 canales en esta configuración, así que antes del clasificador hay una representación `7 × 7 × 256`, no una imagen RGB pequeña.

FPN (*Feature Pyramid Network*) combina:

- un camino **bottom-up**: ResNet reduce resolución y crea representaciones cada vez más semánticas;
- un camino **top-down** con conexiones laterales: recupera mapas de mayor resolución mezclándolos con características de capas inferiores.

Esto permite localizar objetos pequeños en niveles de resolución alta y objetos grandes en niveles más profundos. La imagen de entrada al modelo se normaliza y redimensiona internamente; el conjunto PASCAL VOC de este laboratorio tiene imágenes cuyo lado más largo es de hasta unos 500 píxeles, mientras que el transform de Faster R-CNN busca normalmente un lado corto de 800 píxeles y limita el largo a 1333.

---

## 3. Datos y archivos del laboratorio

El ZIP contiene:

- `train/images`: 234 imágenes;
- `train/instances`: 291 máscaras binarias, una por instancia;
- `train/classes` y `train/masks`: mapas auxiliares;
- `test/images`: 68 imágenes;
- `test/instances`: 130 máscaras binarias.

Conteos de instancias confirmados en las máscaras:

| Clase | ID | Entrenamiento | Test |
|---|---:|---:|---:|
| bottle | 1 | 90 | 36 |
| chair | 2 | 125 | 52 |
| dining_table | 3 | 36 | 15 |
| sofa | 4 | 40 | 27 |

El loader del notebook calcula las cajas desde las máscaras de instancia. Las máscaras semánticas y los mapas `classes` no se usan en la llamada de entrenamiento que aparece en este notebook.

La carpeta `baseline_results` guarda checkpoints de varias épocas, `best_model.pth`, un `log.csv` y visualizaciones. La salida almacenada del notebook muestra que las seis épocas se **cargaron desde checkpoints existentes**; por tanto, esa ejecución no volvió a entrenar el modelo. El `log.csv` de la carpeta contiene solo la cabecera. Los resultados de evaluación que sí aparecen guardados en las salidas del notebook se resumen más adelante.

---

## 4. Recorrido del notebook, celda por celda

Las referencias “línea” que siguen se refieren a las líneas de la celda, no a las del archivo JSON del notebook.

### Celdas 0–9: preparación del entorno

**Celda 0**

- `%matplotlib inline`: directiva de IPython para mostrar figuras Matplotlib dentro del notebook.
- `code_path='.'`: indica que la carpeta de trabajo actual es la raíz del código y, más adelante, dónde buscar o guardar resultados.

**Celdas 1–5, 7 y 9 (Markdown)**

Presentan título, objetivos, referencias, evaluación y configuración de Colab. Son instrucciones, no código. La celda 5 indica que el material se esperaba dentro de una carpeta de trabajo llamada `objdetection`; el código local de este workspace usa `code_path='.'`.

**Celda 6 (código, actualmente entre comillas triples)**

- `#uncomment...`: comentario que indica que el bloque solo se activa en Google Colab.
- `''' ... '''`: convierte todo lo que sigue hasta las comillas triples finales en una cadena sin asignar; por ello Python no ejecuta las instrucciones.
- `from google.colab import drive`: en Colab permitiría montar Google Drive.
- `import os, sys` y `from shutil import copyfile`: cargarían utilidades para consultar directorios, añadir rutas de importación y copiar archivos.
- `drive.mount(...)`: solicitaría acceso al Drive.
- `os.getcwd()`: mostraría el directorio actual.
- `code_path = 'YOUR_PATH'`: marcador que habría que reemplazar por la ruta real.
- `sys.path.append(code_path)`: permitiría importar módulos desde esa ruta.
- `copyfile(...)`: copiaría el ZIP al directorio de trabajo.
- `warnings.filterwarnings("ignore")`: ocultaría warnings. Puede hacer la salida más limpia, pero al depurar conviene no esconderlos.

**Celda 8 (código entre comillas triples)**

El bloque importaría `zipfile`, abriría `myVOC4.zip` en modo lectura y extraería su contenido en el directorio actual. Está protegido para ejecutarse solo una vez. En este workspace el dataset ya está extraído; no hace falta volver a extraerlo.

**Celda 9 (Markdown)**

Recomienda una GPU. El notebook selecciona automáticamente CUDA si está disponible.

### Celdas 10–20: teoría

**Celdas 10–14, 17 y 19** son encabezados y orientación.

**Celda 12** define detección: localizar cada objeto mediante cuatro coordenadas y asignarle una clase. Las coordenadas normalizadas `[0,1]` son una convención posible; en este loader se usan coordenadas de píxel.

**Celda 15** explica el flujo de Faster R-CNN:

- la CNN *backbone* extrae características;
- la RPN produce anclas clasificadas como positivas/negativas y regresa sus cajas;
- RoI pooling convierte cada región a tamaño fijo;
- el clasificador asigna clase y la segunda regresión refina la caja.

**Celda 16** desarrolla FPN y la detección multiescala. La idea de examen es que no se ejecuta una CNN completa sobre versiones de imagen repetidas: se aprovechan mapas intermedios de distintas resoluciones.

**Celda 18** define precision, recall, IoU, F1 y el punto de operación `th_score`. Conviene no confundir:

- `th_score`: filtro de confianza de las predicciones;
- `th_iou`: requisito de solapamiento para declarar un acierto.

**Celda 20** enumera las 20 clases originales de PASCAL VOC y delimita el subconjunto Indoor de cuatro categorías usado aquí.

### Celdas 21–31: imports, hiperparámetros y red

**Celda 23 — imports y reproducibilidad, línea por línea**

- `import os`: rutas, directorios y recorrido de archivos.
- `import numpy as np`: arrays y operaciones numéricas.
- `import torch`: tensores, redes y optimización.
- `import torch.utils.data`: `Dataset`/`DataLoader`.
- `from PIL import Image, ImageFile, ImageDraw`: abrir imágenes, tolerar imágenes truncadas y dibujar; `ImageDraw` se importa pero no se usa en el flujo principal.
- `import cv2`: OpenCV, usado para guardar visualizaciones.
- `import random`: generador pseudoaleatorio estándar.
- `import matplotlib.pyplot as plt`: gráficos.
- `import pdb`: depurador; no se usa en la ejecución normal.
- `manualSeed = 999`: semilla manual.
- `print(...)`: informa la semilla elegida.
- `random.seed(...)`: fija la semilla del módulo `random`.
- `torch.manual_seed(...)`: fija la semilla de PyTorch.
- `torch.backends.cudnn.enabled = False`: deshabilita cuDNN. Puede reducir ciertas variaciones, pero no garantiza por sí solo reproducibilidad total y puede reducir rendimiento.

**Celda 25 — parámetros**

- `data_dir = "myVOC4"`: raíz del dataset.
- `num_workers=2`: procesos auxiliares del `DataLoader`; ponerlo a `0` facilita depurar errores de carga.
- `batch_size = 1`: un ejemplo por batch. Es coherente con los helpers de evaluación, que acceden a `inputs[0]`, `targets[0]` y `paths[0]`.
- `num_classes=5`: cuatro clases de objetos más background.
- `class_names=[...]`: tabla que relaciona ID numérico y etiqueta; su orden debe coincidir con los IDs de las máscaras.
- `num_epochs = 6`: épocas previstas.
- `step_size=5`: intervalo del scheduler externo para bajar el learning rate.
- `lr=0.001`: learning rate inicial.
- `torch.cuda.is_available()`: consulta disponibilidad de GPU.
- `torch.device(...)`: selecciona `cuda:0` o CPU.
- `print(device)`: muestra la selección.

**Celda 27 — API de detección**

- `import torchvision_05`: versión local modificada de TorchVision.
- `AnchorGenerator`: genera las cajas de referencia en las pirámides.
- `FastRCNNPredictor`: cabeza final de clasificación y regresión.
- `FasterRCNN`: clase detector (importada, no instanciada directamente).
- `resnet_fpn_backbone`: helper de backbone FPN (importado, no llamado explícitamente en esta celda).
- `F` de `torchvision.transforms.functional`: conversión de imagen/tensor, usada luego en el loader y visualizaciones.

**Celda 29 — `get_model_detection(num_classes)`**

- La definición recibe el número de clases, que incluye background.
- `fasterrcnn_resnet50_fpn(pretrained=True)` crea Faster R-CNN con ResNet-50 + FPN y pesos preentrenados en COCO.
- `model.roi_heads.box_predictor.cls_score.in_features` lee cuántas características recibe la capa clasificadora ya existente.
- `FastRCNNPredictor(in_features, num_classes)` crea una cabeza final compatible con las cinco clases del laboratorio.
- La asignación a `model.roi_heads.box_predictor` reemplaza la cabeza COCO original, no el backbone preentrenado.
- `return model` entrega el modelo adaptado.

**Celda 31**

- `model_ft = get_model_detection(num_classes)`: construye el detector.
- `print(model_ft)`: imprime arquitectura y submódulos.
- `model_ft.to(device)`: mueve parámetros/buffers al dispositivo elegido.

Al leer el modelo impreso, reconoce `transform` como normalización/redimensionamiento/padding; `backbone` como ResNet-50 más FPN; `rpn` como cabeza convolucional que puntúa y regresa anchors; y `roi_heads` como RoI pooling, cabeza MLP y predictor final. En el modelo FPN de esta versión, las escalas se distribuyen por niveles (`32, 64, 128, 256, 512`) y cada nivel usa relaciones `0.5, 1, 2`; no es exactamente el ejemplo didáctico de nueve tamaños/formas puestos todos en una sola ubicación de feature map. El RoI pooler del modelo impreso entrega `7×7`, la cabeza transforma la representación a 1024 unidades y `FastRCNNPredictor` produce logits para cinco clases más regresiones de caja por clase.

### Celdas 32–35: dataset y DataLoaders

**Celda 33 — clase `myVOCDataset`**

`__init__(self, root, train)`:

- `self.root` y `self.train` guardan la configuración.
- La rama `if self.train` recorre con `os.walk(root)` y forma rutas de archivos `.jpg` bajo `train/images`; la rama `else` hace lo mismo para `test/images`.
- `os.path.join` construye rutas portables.
- El comentario dice que se ordenan los nombres, pero no hay una llamada a `sorted()`: el orden depende de `os.walk`. No afecta el emparejamiento interno porque las máscaras se buscan por nombre de imagen, pero el índice `image_id` no es una identidad estable entre órdenes distintos.

`__getitem__(self, idx)`:

- `img_path = self.imgs[idx]`: selecciona la ruta.
- `ImageFile.LOAD_TRUNCATED_IMAGES = True`: permite a PIL intentar cargar JPEG truncados.
- `Image.open(...).convert("RGB")`: carga y asegura tres canales.
- `file = ...split(os.path.sep)[-1]`: obtiene el nombre base del JPEG.
- La comprensión de lista de `self.masks` recorre la carpeta `instances` correspondiente y selecciona archivos cuyo prefijo coincide con el nombre de la imagen sin `.jpg`. Cada máscara representa una instancia.
- Si no hay máscaras: crea una máscara vacía y un vector `labels` de longitud cero; `num_objs=0`. La máscara vacía no se usa después.
- Si hay máscaras: reserva un array `(n_objetos, alto, ancho)` de `uint8` y un vector de etiquetas `int64`.
- El bucle carga cada PNG de máscara como array y extrae el ID de clase del sufijo del nombre (`..._ID.png`).
- `num_objs = len(mask)` y `masks = np.asarray(mask)` guardan la cantidad y consolidan el array.
- `boxes = []`: acumulador de cajas.
- Para cada máscara, `np.where(masks[i])` devuelve índices de píxeles no cero: primero filas `y`, después columnas `x`.
- `np.min/np.max` encuentra extremos; se asignan columnas a `xmin/xmax`, filas a `ymin/ymax`.
- `W=xmax-xmin`, `H=ymax-ymin`: dimensiones de la caja.
- Si el ancho o alto es cero se elimina la etiqueta; si no, se agrega `[xmin,ymin,xmax,ymax]`.
- Nota de robustez: borrar una etiqueta en esta rama no elimina la máscara y puede desalinear listas si apareciera una máscara degenerada. En los datos revisados las instancias normales tienen área; es una particularidad a reconocer, no una operación general recomendable.
- `torch.as_tensor(boxes, dtype=torch.float32)`: convierte coordenadas a formato requerido por TorchVision.
- `num_objs = boxes.size(0)`: recalcula instancias válidas.
- `torch.as_tensor(labels, dtype=torch.int64)`: convierte IDs al tipo de etiquetas esperado.
- `image_id = torch.tensor([idx])`: guarda índice del ejemplo.
- El cálculo de `area` produce el área `(xmax-xmin)*(ymax-ymin)` por caja; para el caso sin cajas crea `[0.]`.
- `target` reúne `boxes`, `labels`, `image_id` y `area`. El detector espera cajas `float32` y etiquetas `int64`; en este flujo `image_id` y `area` son metadatos y no participan directamente en la pérdida.
- `F.to_tensor(img)`: transforma imagen PIL RGB a tensor `C×H×W`, valores flotantes en `[0,1]`. La normalización media/desviación de ImageNet la hace el transform del modelo, no este loader.
- `return img, target, img_path`: además de imagen y anotaciones se devuelve la ruta, útil para guardar resultados.

`__len__(self)` devuelve cuántas imágenes hay en el split.

**Celda 35 — carga de los conjuntos**

- `import utils`: importa el helper local.
- Las dos instancias del dataset seleccionan train y test.
- `DataLoader(..., shuffle=True, ...)`: baraja train en cada iteración; en test `shuffle=False` conserva el orden.
- `batch_size`, `num_workers`: usan los parámetros definidos antes.
- `collate_fn=utils.collate_fn`: importante para detección. Las imágenes pueden tener tamaños y números de cajas distintos; se agrupan como tuplas/listas sin intentar apilarlas en un único tensor rectangular.

### Celdas 36–37: métrica de evaluación

**Celda 36 (Markdown)** documenta la interfaz de la función: modelo, loader, nombres, umbrales, carpeta, opciones de guardado y modo verbose; devuelve las métricas, matriz de confusión y anchors asociados a las detecciones.

**Celda 37 — `test_detection_model(...)`, lectura secuencial de sus líneas**

**Líneas 1–14, imports, firma y parámetros**

- **1:** importa precision/recall/F-score, matriz de confusión y display; `average_precision_score` se importa pero no se usa aquí.
- **2:** importa `LabelBinarizer`, que tampoco se usa en este notebook.
- **4–5:** comentario y helper local para calcular IoU.
- **7:** define la función y sus parámetros. `th_score` filtra detecciones; `th_iou` decide coincidencia espacial; los flags controlan guardado y verbosity. `batch_size` tiene valor por defecto 1, pero no se usa en el cuerpo.
- **8:** inicia cronómetro.
- **9:** comentario que introduce cortes de escala.
- **10:** umbrales de tamaño para `np.digitize`, para colocar anchors en categorías de visualización.
- **11:** nombres de las cinco categorías de tamaño.
- **12–13:** límites de redimensionamiento que se usarán al interpretar anchors.
- **14:** `model.eval()` activa inferencia y evita comportamiento de entrenamiento.

**Líneas 16–28, estado inicial**

- **17:** `ret` empieza contando cero detecciones aceptadas.
- **18:** `rel` reserva un contador por clase foreground para GT existentes.
- **19:** `ret_rel` reserva aciertos espaciales por clase.
- **22–24:** `y_true`, `y_pred` y `y_score` comienzan como arrays enteros vacíos; `y_score` no se usa más adelante.
- **25:** inicializa `batch_counter`; se incrementa luego pero no interviene en los resultados.
- **26–27:** arrays vacíos para guardar anclas y etiquetas de las detecciones aceptadas.
- **28:** imprime que comienza la evaluación.

**Líneas 29–48, lote y verdad-terreno**

- **29:** `torch.no_grad()` evita gradientes y reduce memoria durante la evaluación.
- **31:** recorre lotes del `dataloader`; cada elemento contiene imagen, target y ruta.
- **32:** incrementa contador de lotes, sin uso posterior.
- **33:** mueve imágenes al dispositivo. La variable `device` es global del notebook; no es argumento de esta función.
- **34:** mueve cada tensor de cada target al mismo dispositivo.
- **36:** toma `H,W` de la primera imagen (`[0]`).
- **37:** escala para llevar el lado menor a 800.
- **38–39:** si esa escala haría que el lado mayor exceda 1333, sustituye el factor por el límite del lado largo.
- **41:** comprueba si hay cajas en el primer target.
- **42:** si no hay GT, crea una matriz de cajas vacía de forma `(0,4)`.
- **44–45:** si sí hay, convierte cajas y etiquetas a NumPy en CPU.
- **47–48:** para cada ID foreground suma cuántos GT pertenecen a esa clase; resta uno al índice porque los contadores empiezan en clase 1, no background 0.

**Líneas 49–75, inferencia y umbral de confianza**

- **49:** comentario; los resultados reales de `model(inputs)` incluyen cajas, scores, etiquetas y, por la modificación local, anchors.
- **50:** ejecuta el modelo.
- **51–54:** para `scores`, `boxes`, `labels` y `anchors`, corta el grafo con `detach()` y mueve el tensor a CPU.
- **56:** comprueba si la salida está vacía.
- **57–58:** si lo está, crea cajas y etiquetas vacías con dimensiones/tipos esperados.
- **60:** convierte scores a una lista Python.
- **61:** solo continúa si el primer score supera el umbral; esto presupone que los scores vienen ordenados de mayor a menor.
- **62:** encuentra el índice final cuyo score cumple el umbral. La forma de usar `list.index` presupone scores no repetidos para obtener el último índice correctamente; scores duplicados pueden hacer que el recorte sea anterior al esperado.
- **63:** transforma IDs de clase en nombres para dibujar etiquetas.
- **64:** conserva los IDs numéricos de clases.
- **65–66:** convierte las cajas a listas de cuatro coordenadas y recorta hasta `pred_t` inclusive.
- **67–68:** hace lo mismo para los anchors asociados a esas propuestas.
- **69:** concatena los anchors aceptados al acumulador global.
- **70–71:** recorta nombres e IDs al mismo número de predicciones.
- **72:** concatena IDs aceptados en `total_labels`.
- **73–75:** si ningún score supera el umbral, deja cajas y etiquetas vacías.

**Líneas 78–108, emparejar predicciones con objetos**

- **79:** suma cuántas predicciones pasan el filtro de score.
- **80:** crea indicador cero por predicción; se pondrá en 1 cuando se asigne una predicción a GT.
- **83:** recorre cada caja real.
- **84:** agrega la clase GT a `y_true`.
- **85:** solo busca IoU si hay predicciones.
- **86:** reserva un IoU por predicción.
- **88–89:** calcula IoU de cada predicción con el GT actual.
- **90–91:** encuentra el IoU máximo y su posición (`pos`).
- **92–93:** si no existen predicciones, el IoU máximo es cero.
- **94:** considera coincidencia solo si el IoU es estrictamente mayor que `th_iou`.
- **95:** suma un acierto espacial para la clase GT.
- **96:** agrega a `y_pred` la clase asignada a la caja de IoU máximo; no exige aquí que sea la clase GT.
- **97:** marca dicha predicción como asignada.
- **98–99:** si no hay coincidencia espacial, añade clase 0 (background) como predicción para ese objeto: un falso negativo.
- **100–101:** código comentado; no produce efecto.
- **104–105:** recorre predicciones y selecciona las no asignadas.
- **106:** les asigna `y_true=0`, representando una predicción falsa sobre fondo.
- **107:** conserva su clase predicha, para que la matriz clasifique el tipo de FP.

Esta estrategia no impone una asociación global uno-a-uno: dos GT pueden elegir la misma predicción de máximo IoU y sumar dos veces a `ret_rel`. Es una simplificación didáctica, no la evaluación oficial VOC/COCO.

**Líneas 110–143, guardar imágenes opcionales**

- **111:** activa la primera modalidad solo si se piden imágenes y resultados completos.
- **112:** extrae el nombre de archivo desde la ruta.
- **113–115:** decide carpeta completa y la crea si no existe.
- **116:** convierte tensor de imagen de vuelta a imagen PIL y NumPy.
- **117:** recorre cajas predichas.
- **118:** dibuja cada caja predicha en rojo.
- **119:** escribe nombre de clase junto a la predicción.
- **120:** recorre GT.
- **121:** dibuja cajas reales en verde.
- **122:** escribe etiqueta real.
- **123–124:** crea ruta y guarda imagen; RGB se convierte a BGR porque OpenCV escribe ese orden de canales.
- **125:** rama alternativa: se pidieron visualizaciones, pero separadas por tamaño de anchor.
- **126–129:** obtiene nombre, carpeta `instances_pred` y la crea.
- **130:** recorre cada predicción aceptada.
- **131:** calcula escala geométrica del anchor y la clasifica usando los cortes de las líneas 10–11.
- **132:** hace una copia de la imagen para dibujar.
- **133:** dibuja caja regresada roja.
- **134:** dibuja anchor azul tras dividir coordenadas por `scale_factor`.
- **135:** etiqueta la predicción.
- **136–138:** dibuja todas las cajas GT verdes y sus clases.
- **139–140:** crea subcarpeta con la escala asignada.
- **141–142:** genera nombre y escribe imagen.
- **143:** pide a CUDA liberar caché no utilizada; no modifica pesos ni resultado.

**Líneas 145–185, cálculo e impresión de métricas**

- **146–149:** si hay predicciones calcula precision espacial como aciertos/total predicho; si no, usa cero.
- **150:** crea un recall por clase.
- **151:** itera por clases.
- **152–153:** si hay GT de esa clase, divide aciertos de clase por número real de instancias.
- **154–155:** si no hay GT, asigna recall cero.
- **157–160:** evita división por cero y calcula F1 con precision global y **media aritmética de recalls por clase**.
- **162:** calcula precision/recall/F-score por clase foreground; el vector devuelto incluye varias medidas, aunque el código usa los índices `[0]` y `[1]` como precision y recall.
- **163:** calcula las mismas medidas con promedio macro para clases foreground.
- **165:** genera matriz de confusión con las etiquetas que aparezcan, incluyendo background si está presente.
- **166–167:** calcula y muestra duración.
- **168:** imprime F1, precision y recall espacial.
- **169–172:** si `VERBOSE`, imprime conteo de aciertos/reales por clase.
- **173–176:** calcula el F1 multiclase como media armónica de precision macro y recall macro, o cero si ambos suman cero. No es necesariamente igual a la media de F1 por clase.
- **177:** imprime métricas multiclase globales.
- **178–184:** si `VERBOSE`, calcula e imprime F1, precision y recall por cada clase; si precision y recall suman cero, F1 es cero.
- **185:** devuelve la tupla de ocho resultados. Recordar los índices usados luego: matriz en `results[3]`, métricas globales en `[4]`, métricas por clase en `[5]`, anchors en `[6]` y etiquetas en `[7]`.

**Detalles que pueden preguntar sobre esta función**

- La puntuación filtrada proviene de `pred[0]['scores']` de los resultados finales. En la copia local `torchvision_05`, el RoI head aplica softmax a logits por clase, elimina background y devuelve puntuaciones de clase. No son las probabilidades crudas de la RPN.
- Las cajas devueltas por el transform se reescalan a la imagen original; las anclas que se guardan desde la modificación de TorchVision no necesariamente pasan por el mismo postproceso. Por eso el código calcula el factor al graficarlas.
- `batch_size` es un parámetro de la firma pero no se consulta; el código usa `[0]` explícitamente.
- El cálculo de IoU del notebook local usa `+1` en anchura y altura (convención de coordenadas inclusivas), mientras que las cajas de TorchVision suelen interpretarse como coordenadas continuas con anchura `x2-x1`. Es una pequeña diferencia que afecta casos límite.
- Se usa `>` y no `>=` en ambos umbrales.

### Celdas 38–43: entrenamiento, validación e inferencia

**Celda 38 (Markdown)** explica las épocas, las pérdidas, la selección del mejor checkpoint y la F1. La documentación menciona “AP-score”, pero el código selecciona por `f1_score`; no calcula Average Precision para elegir el modelo.

**Celda 39 — configuración y bucle de entrenamiento**

- `import csv`, imports desde `engine.py` e `import time`: CSV, funciones de época y reloj (el import local `time` no se usa en esta celda).
- `result_dir = ...`: fija `baseline_results`; `os.makedirs` solo crea la carpeta si falta.
- `weights=[1,1,1,1]`: pesos de las cuatro pérdidas en el orden que entrega el modelo.
- `params = [...]`: selecciona parámetros entrenables (`requires_grad`).
- `torch.optim.SGD(...)`: SGD con learning rate, momentum 0.9 y weight decay 0.0005.
- `StepLR(... step_size=5, gamma=0.1)`: al llegar al intervalo indicado reduce el learning rate a una décima parte.
- El bloque CSV borra el log anterior si existe, abre uno nuevo y escribe los nombres de columnas. Con los checkpoints ya presentes, la salida muestra que se omitieron las épocas de entrenamiento; por eso el archivo actual solo conserva la cabecera.
- `best_f1=-0.0001`: permite que la primera F1 evaluada supere el valor inicial si se entrena desde cero.
- `for epoch in range(num_epochs)`: recorre seis épocas, numeradas internamente de 0 a 5.
- Si **no** existe el checkpoint de esa época: `train_one_epoch` entrena; `lr_scheduler.step()` actualiza scheduler externo; `eval_one_epoch` calcula pérdidas de validación; `coord_writer.writerow(...)` registra pérdidas; `test_detection_model(...)` mide F1 con ambos umbrales a 0.5.
- `state` guarda época, pesos del modelo, estado del optimizador y estado del scheduler.
- `torch.save(... faster-rcnn-epochN.pth)`: guarda checkpoint de la época.
- Si supera `best_f1`, guarda `best_model.pth` y actualiza la mejor F1.
- Si el checkpoint ya existe, carga scheduler, modelo y optimizador desde él. **No vuelve a entrenar esa época ni calcula sus métricas**. Si todos existen, como en la ejecución guardada, el CSV no se rellena con resultados de época.
- `csv_file.close()`: cierra el archivo tras el bucle.

**Celda 40 (Markdown)** recuerda cerrar el CSV si se interrumpe manualmente. **Celda 41 (código)** contiene `# csv_file.close()`; como está comentada, al ejecutarla tal cual no hace nada. Si se detuvo el entrenamiento mientras el archivo sigue abierto en el kernel, se descomenta/ejecuta para cerrarlo correctamente.

**Celda 43 — inferencia**

- `torch.load(...['state_dict'])`: carga los pesos del mejor modelo. El `.format(num_epochs-1)` no cambia el nombre porque `best_model.pth` no tiene `{}`.
- `model_ft.load_state_dict(...)`: restaura los pesos en el modelo ya creado.
- `test_detection_model(..., 0.5, 0.5, ..., VERBOSE=True)`: evalúa el test con `th_score=0.5` y `th_iou=0.5`, sin guardar imágenes; devuelve todas las métricas en `results`.

### Celdas 44–60: experimentos de evaluación

**Celdas 44–55 (Markdown)** piden interpretar resultados, matriz de confusión y efecto de los umbrales.

**Celda 49**

- `cm=results[3]`: selecciona la matriz de confusión de la cuarta posición de la tupla.
- `ConfusionMatrixDisplay(...)`: asocia filas/columnas con los nombres de clase.
- `disp.plot()`: dibuja la matriz absoluta.

**Celda 52**

- Copia la matriz de resultados.
- Divide cada fila por su suma, conservando dimensiones con `keepdims=True`.
- Así cada fila representa proporciones condicionadas a la clase verdadera; las filas sin instancias requerirían tratamiento especial para evitar división por cero.
- La matriz normalizada facilita comparar clases con diferente cantidad de instancias.

**Celda 56 — barrido de `th_score`**

Repite tres veces la evaluación con `th_iou=0.5`, variando `th_score` entre 0.3, 0.5 y 0.7. `SAVE_OPT=True`, `SAVE_FULL=False` guarda imágenes organizadas por tamaño de ancla. Cada comando `!mv` (sintaxis de shell de Jupyter) renombra la carpeta generada para no sobrescribir la anterior.

Resultados guardados:

| `th_score` | RPN F1 | RPN precision / recall | Multiclase F1 | Multiclase precision / recall |
|---:|---:|---:|---:|---:|
| 0.3 | 0.5528 | 0.4244 / 0.7926 | 0.4924 | 0.3890 / 0.6708 |
| 0.5 | **0.6434** | 0.6214 / 0.6670 | **0.5780** | 0.5802 / 0.5759 |
| 0.7 | 0.6111 | 0.7582 / 0.5118 | 0.5458 | 0.6758 / 0.4577 |

Interpretación: 0.3 acepta muchas cajas: aumenta recall, pero entran falsos positivos y baja precision. 0.7 rechaza más falsos positivos, sube precision, pero también elimina detecciones verdaderas y cae recall. Para este modelo, este test y F1 macro, 0.5 es el mejor de los tres valores evaluados; no es un umbral universal.

**Celda 59 — barrido de `th_iou`**

Mantiene `th_score=0.5`, prueba `th_iou` 0.3, 0.5 y 0.7 y archiva de la misma manera las visualizaciones.

| `th_iou` | RPN F1 | RPN precision / recall | Multiclase F1 | Multiclase precision / recall |
|---:|---:|---:|---:|---:|
| 0.3 | **0.7201** | 0.6929 / 0.7496 | **0.6227** | 0.6203 / 0.6252 |
| 0.5 | 0.6434 | 0.6214 / 0.6670 | 0.5780 | 0.5802 / 0.5759 |
| 0.7 | 0.4577 | 0.4429 / 0.4736 | 0.4304 | 0.4386 / 0.4225 |

Aquí las predicciones no cambian: cambia qué IoU se acepta como acierto. Cuando una caja antes aceptada deja de cumplir el umbral, su objeto real pasa a FN y esa predicción queda sin asignar y cuenta como FP. Por eso pueden caer simultáneamente precision y recall al endurecer IoU. El 0.3 gana en estas métricas, pero permite localizaciones bastante aproximadas; un resultado mejor en una métrica no significa necesariamente un estándar espacial más estricto o más útil.

**Celdas 47, 50, 53, 57 y 60 (respuestas/análisis guardados)**

- Baseline: la salida registra RPN F1 `0.6434` y multiclase F1 `0.5780`. La clasificación añade una condición semántica a la localización, por lo que los errores de clase reducen métricas. Una propuesta mal localizada tampoco puede recuperarse en la segunda etapa.
- Matriz absoluta: `chair` tiene más TP absolutos (31) y también más FN absolutos (21), en buena parte porque es la clase con más ejemplos. Los números absolutos deben interpretarse junto al tamaño de cada clase.
- Background: sus TP diagonales son 0 por construcción de esta métrica. La fila `y_true=0` se crea para detecciones no asignadas y esas predicciones tienen etiqueta foreground; no hay una anotación de cada región de fondo para producir verdaderos negativos.
- Normalización por filas: muestra distribución de resultados por clase real. `sofa`/`chair` presentan confusión visual, y `dining_table` pierde recall principalmente por objetos no detectados, según el análisis escrito en el notebook.
- El valor óptimo depende de datos, calibración y coste relativo de FP/FN. No se debe memorizar 0.5 como respuesta universal.

### Celdas 61–70: distribución de cajas y anclas

**Celda 62 — estadísticas geométricas de las cajas reales**

- Importa `matplotlib` y `get_gt_anchors` desde `external.py`.
- Crea loaders para train y test con `num_workers=0`; evita procesos extra para el análisis.
- `ar_bins` define marcas para la relación de aspecto; `log_ar_bins=np.log(...)` transforma los valores para que razones menores y mayores que 1 se representen de forma más equilibrada.
- `get_gt_anchors(data_loader_0)` devuelve relación `W/H`, etiquetas y tamaño \(\sqrt{W H}\) de cada GT escalada al tamaño que usa el detector.
- `np.log(ar)` prepara el eje horizontal en escala logarítmica.
- `plt.subplots(2,2,...)` crea cuatro paneles.
- `axes.flatten()` asigna cada panel a train aspect ratio, train size, test aspect ratio y test size.
- Cada llamada a `hist` dibuja una distribución por ID de clase; colores y `class_names[1:]` mantienen leyenda consistente sin background.
- `set_xticks` y `set_xticklabels` muestran las razones originales aunque las posiciones se expresen en logaritmo.
- `tight_layout()` evita solapamiento; `show()` presenta las gráficas.

**Celda 63 (Markdown)** introduce el cálculo de las anclas seleccionadas.

**Celda 64 — estadística de anclas predichas/seleccionadas**

- Carga `best_model.pth` y restaura pesos.
- Llama a `test_detection_model` y desempaqueta los dos últimos valores (`anchors`, `l_t`) de la tupla.
- En el bucle, cada ancla obtiene su clase predicha, tamaño \(\sqrt{W H}\) y relación de aspecto `W/H`.
- Define marcas de aspecto, su logaritmo y bordes para tamaños de ancla.
- Convierte las listas a NumPy para indexar por clase.
- Crea dos histogramas: aspecto y tamaño. `bins=3` divide la distribución de ratio en tres intervalos; `as_bins` fija bordes para tamaño.
- La leyenda y etiquetas representan clases que clasificó el detector, no anotaciones independientes de clase de las anclas.

**Celdas 65–68 (Markdown/respuesta)** comparan histogramas. La distribución de anclas es discreta por escalas/ratios predefinidos y suele reflejar el tamaño y forma de objetos que el modelo logra detectar. No es una equivalencia uno-a-uno entre forma del objeto y forma del anchor: la regresión puede corregir una ancla inicialmente distinta. El redimensionamiento ayuda a que el tamaño aparente de objetos sea compatible con los mapas de características y escalas fijas de ancla, sin deformar la relación de aspecto.

**Celdas 69–70** muestran y comentan ejemplos visuales. La caja azul es referencia, roja es regresión y verde es GT. Una caja puede ajustarse bien en posición y aun así recibir una clase equivocada; la localización y la clasificación son subproblemas relacionados pero distintos. Oclusiones, objetos pequeños, instancias juntas, truncado por bordes y NMS dificultan la detección.

### Celdas 71–74: RoI pooling

**Celda 71 (Markdown)** presenta la inspección de las características RoI.

**Celda 72**

- `import sys`: accede a módulos ya cargados.
- `del sys.modules['external']`: elimina la entrada de caché para que el siguiente import relea el archivo. Es una técnica de recarga manual; puede dar `KeyError` si `external` no estaba importado.
- `from external import visualize_roipooling`: importa el visualizador.
- La llamada usa umbral de score e IoU de 0.7 y activa guardado.

**Celdas 73–74 (Markdown/respuesta)** piden comparar recorte RGB y mapa RoI. El visualizador captura la salida del `box_roi_pool` mediante un *forward hook*. Después toma el máximo de los canales para formar una proyección espacial y la reescala a una imagen. Esta proyección puede sugerir siluetas y partes, pero no basta para deducir de forma fiable la categoría: se han colapsado 256 canales y una cuadrícula de 7×7 pierde detalle. El clasificador usa el tensor completo, no solo el mapa de máximos presentado.

---

## 5. Funciones de los módulos Python locales

### 5.1 `engine.py`

#### `train_one_epoch(model, optimizer, data_loader, device, weights, epoch, print_freq)`

1. `model.train()` activa el modo entrenamiento.
2. Crea `MetricLogger`, agrega un medidor de learning rate y prepara encabezado y acumuladores de pérdidas.
3. Solo en época 0 crea *warmup*: empieza con `warmup_factor=1/1000` y sube durante hasta 1000 iteraciones (o hasta `len(loader)-1`).
4. `metric_logger.log_every(...)` itera el loader y emite tiempos/estadísticas cada cierto número de lotes.
5. Convierte el lote de imágenes a una lista de tensores en el dispositivo y mueve cada tensor de cada target al mismo dispositivo.
6. `model(images, targets)` en modo train devuelve un diccionario de cuatro pérdidas, no detecciones.
7. `losses = sum(w*loss ...)` forma el valor que se retropropaga. El `zip` presupone que el orden de `loss_dict.values()` coincide con `weights`; aquí todos son 1, por lo que no cambia la suma.
8. `utils.reduce_dict` reduce pérdidas entre procesos si hay entrenamiento distribuido; `losses_reduced` suma las pérdidas sin ponderar para registrar.
9. `.item()` extrae un escalar Python; cada pérdida se acumula.
10. `math.isfinite` detecta NaN o infinito. Si ocurre, imprime información y termina con código de error.
11. `zero_grad()` limpia gradientes anteriores; `backward()` calcula gradientes del objetivo ponderado; `step()` actualiza parámetros.
12. Si está activo, el scheduler warmup avanza una iteración.
13. El logger registra pérdida sin ponderar y learning rate.
14. Al final divide acumulados por `len(dataset)/batch_size` y devuelve el diccionario con pérdidas medias.

**Punto fino:** el gradiente usa `losses` ponderada, pero los valores agregados/devueltos usan `losses_reduced`, la suma no ponderada. Con `[1,1,1,1]` coinciden; si se cambian pesos, el campo `total` de registro no representaría el objetivo de optimización ponderado.

#### `eval_one_epoch(...)`

- Crea logger, encabezado y contadores de pérdidas como train.
- Usa `torch.no_grad()` para desactivar gradientes.
- **Llama a `model.train()`**, no a `model.eval()`. Esto es deliberado en este patrón porque Faster R-CNN devuelve pérdidas solo al recibir `targets` en modo train. Como la arquitectura usa normalización congelada, el riesgo de actualizar estadísticas de BatchNorm se limita, pero el modo train sigue siendo distinto al de inferencia. Las métricas finales de detección se calculan aparte con `model.eval()`.
- Lleva imágenes/targets al dispositivo, ejecuta modelo con objetivos, suma/recoge pérdidas y detiene ejecución ante valores no finitos.
- No hace backward ni `optimizer.step()`.
- Promedia por número de lotes equivalente y devuelve las pérdidas de validación.

### 5.2 `external.py`

#### Constantes `min_size`, `max_size`

Repiten los límites de redimensionamiento usados por Faster R-CNN: mínimo 800, máximo 1333.

#### `bb_intersection_over_union(boxA, boxB)`

- Toma dos cajas `[x1,y1,x2,y2]`.
- `max` de límites izquierdos/superiores y `min` de derechos/inferiores encuentra la intersección.
- `max(0, ...)` fuerza área de intersección cero si no se solapan.
- Calcula áreas de ambas cajas.
- Devuelve área de intersección dividida por área de unión `A+B-intersección`.
- El `+1` implementa la convención de píxeles inclusivos; hay que recordar la diferencia con coordenadas continuas.

#### `get_gt_anchors(data_loader_0)`

El nombre habla de “anchors”, pero devuelve estadísticas geométricas de las cajas reales:

- inicializa listas para aspect ratio, clase y tamaño;
- recorre `(data,target,img_path)` de cada batch;
- obtiene alto/ancho de imagen;
- replica el factor de escala mínimo 800, con límite 1333;
- convierte cajas y etiquetas a NumPy;
- por caja agrega etiqueta, tamaño geométrico `sqrt(width*height)` y relación `width/height`;
- convierte listas a arrays y devuelve `(ar, labels, size_anchors)`.

En el notebook se aplica a train y test para comparar distribuciones, no para entrenar.

#### `hook_features` y `get_features_hook(name)`

- `hook_features` es un diccionario global que conserva la última característica observada.
- `get_features_hook(name)` devuelve una función *hook* compatible con PyTorch.
- Cuando se ejecuta el módulo enlazado, el hook recibe módulo, entradas y salida; guarda una copia desacoplada del grafo, movida a CPU y NumPy, bajo `name`.
- Esto permite observar el resultado interno de RoI pooling sin modificar el forward de la red.

#### `visualize_roipooling(...)`

1. `model.eval()` y crea directorio auxiliar si no existe.
2. Registra un hook en `model.roi_heads.box_roi_pool`.
3. Sin gradientes, recorre imágenes y targets, traslada tensores al dispositivo y extrae GT.
4. Ejecuta el modelo y pasa predicciones a CPU.
5. Filtra por `th_score` suponiendo scores en orden descendente, igual que la otra función de evaluación.
6. Lee las características guardadas por el hook. La operación `np.max(features, axis=1)` colapsa el eje de canales y conserva una activación espacial por posición; luego indexa con `pred[0]['ids']` para seleccionar la región que originó cada detección.
7. Convierte la imagen a PIL/NumPy, prepara `roipool` y para cada predicción calcula IoU con GT.
8. Solo guarda el recorte si el IoU máximo supera `th_iou` **y** coincide la etiqueta.
9. Escribe recorte RGB y el mapa de activación reescalado a tamaño del recorte con interpolación nearest-neighbor.

La función está especializada para un batch de uno. Sus parámetros `batch_size` y `SAVE_OPT` aparecen en la firma, pero no controlan el flujo mostrado; el código crea el directorio y guarda los resultados cuando hay detecciones que cumplen las condiciones. La normalización del mapa divide por su máximo; si el máximo fuera cero habría una división problemática.

### 5.3 `utils.py`

Este archivo sigue el estilo de helpers de entrenamiento de detección de TorchVision.

#### `SmoothedValue`

- Mantiene un `deque` de ventana limitada para la tendencia reciente.
- Mantiene también `total` y `count` para promedio global.
- `update(value,n)` añade la observación y acumula suma ponderada por `n`.
- `median`, `avg`, `max`, `value` dan mediana/media de ventana, máximo y último valor; `global_avg` usa todo el historial.
- `__str__` usa el formato configurado.
- `synchronize_between_processes` suma count/total entre procesos distribuidos, pero no sincroniza la cola reciente; por eso la mediana local no se vuelve global.

#### `MetricLogger`

- `defaultdict(SmoothedValue)` crea medidor bajo demanda para cada nombre.
- `update(**kwargs)` convierte tensores escalares a `float` y actualiza cada medidor.
- `__getattr__` permite acceder, por ejemplo, a `logger.loss`; si no existe lanza `AttributeError`.
- `__str__` combina nombres y valores.
- `add_meter` instala un medidor con formato específico.
- `synchronize_between_processes` sincroniza cada medidor.
- `log_every(iterable, print_freq, header)` es un generador: mide espera de datos y tiempo de iteración, hace `yield` del elemento para que el entrenamiento lo procese y luego imprime ETA, estadísticas, tiempo y memoria CUDA (si está disponible).

#### Helpers usados directamente

- `collate_fn(batch)`: `tuple(zip(*batch))` transpone una lista de muestras a tres tuplas: imágenes, targets y paths. Evita apilar tensores incompatibles.
- `warmup_lr_scheduler(optimizer, warmup_iters, warmup_factor)`: crea una función lambda lineal que empieza en el factor pequeño y llega a 1; la envuelve en `LambdaLR`.
- `reduce_dict(input_dict, average=True)`: si no hay varios procesos devuelve el diccionario tal cual. En distribuido ordena claves, apila tensores, ejecuta `all_reduce` y opcionalmente promedia; devuelve un diccionario reducido.

#### Helpers distribuidos que no se usan en la ejecución normal del notebook

- `all_gather(data)`: serializa objetos Python y reúne la representación entre procesos GPU.
- `is_dist_avail_and_initialized()`: consulta disponibilidad e inicialización de `torch.distributed`.
- `get_world_size()` y `get_rank()`: número de procesos y rango del proceso actual, con valores 1 y 0 en modo local.
- `is_main_process()`: indica si el rango es cero.
- `save_on_master(...)`: guarda checkpoints solo desde el proceso principal.
- `setup_for_distributed(is_master)`: reemplaza el `print` global por una versión que solo imprime en el master, salvo que se fuerce.
- `init_distributed_mode(args)`: lee variables de entorno de Torch/SLURM, configura GPU, backend NCCL e inicializa el grupo distribuido. Este notebook no invoca esta función; no está entrenando en multi-GPU distribuido.
- `mkdir(path)`: crea directorios y solo ignora el error si ya existen.

---

## 6. Cómo leer las métricas y la matriz de confusión del notebook

La ejecución guardada del baseline da:

- Objectness-RPN: precision `0.6214`, recall medio por clase `0.6670`, F1 `0.6434`.
- Multiclase: precision macro `0.5802`, recall macro `0.5759`, F1 `0.5780`.

La multiclase añade la exigencia de acertar etiqueta. En el resultado mostrado, por ejemplo, la etapa de detección recupera 24/27 sofás según la métrica espacial, pero el recuento clasificado correctamente es menor. Los fallos de la primera etapa se propagan, y además la segunda etapa puede confundir categorías visualmente parecidas.

La matriz de confusión se construye de una forma particular:

- filas: `y_true`;
- columnas: `y_pred`;
- `0`: background.
- Un GT sin predicción válida se registra como `(clase_real, background)`.
- Una predicción no asignada se registra como `(background, clase_predicha)`.

Así se ven FN en la columna de background y FP en la fila de background. La diagonal de background es cero porque el código no crea pares `(background, background)`: no se enumeran todas las regiones verdaderas de fondo ni verdaderos negativos. La matriz no es por tanto una matriz de clasificación convencional sobre todos los píxeles o regiones.

La fila normalizada indica, para cada clase real, cómo se distribuyen aciertos, confusiones y misses. Para comparar rendimiento de clases con tamaños diferentes, mira proporciones/recall además de conteos brutos.

---

## 7. Preguntas típicas de examen y respuestas cortas

**¿Cuál es la diferencia entre `th_score` y `th_iou`?**

`th_score` filtra predicciones por confianza; `th_iou` fija cuánto debe solaparse la caja aceptada con el GT para considerarla correcta.

**¿Qué hace la RPN?**

Genera y ajusta propuestas usando anclas, evaluando si una región parece contener objeto; en Faster R-CNN estándar no asigna la clase final del objeto.

**¿Por qué hay cuatro pérdidas?**

Dos pertenecen a la RPN (objectness y regresión de proposal) y dos al RoI head (clasificación y regresión final de caja).

**¿Por qué RoIAlign produce tamaño fijo?**

Las propuestas tienen tamaños distintos, pero las capas densas siguientes requieren representaciones de dimensiones compatibles; el pooling/alineamiento adapta cada RoI, aquí a `7×7`.

**¿Qué resuelve FPN?**

La detección a distintas escalas: mezcla semántica de capas profundas con mayor resolución espacial de capas inferiores.

**¿Qué ocurre al subir `th_score`?**

Normalmente sube precision y baja recall: hay menos detecciones y se rechazan más falsos positivos, pero también se pueden perder objetos reales.

**¿Qué ocurre al subir `th_iou`?**

El criterio de localización se vuelve más estricto. Una misma caja puede pasar a ser FN para el GT y FP por quedar sin asignar.

**¿Por qué la F1 multiclase es menor que la de objectness?**

La detección espacial no garantiza categoría correcta. La matriz de confusión separa errores de clasificación y errores espaciales.

**¿Por qué background no tiene verdadero positivo en diagonal?**

El evaluador solo añade `y_true=0` para predicciones falsas/no asignadas y `y_pred` conserva una clase de objeto. No genera muestras de verdaderos negativos de background.

**¿Qué representa un anchor?**

Una caja geométrica inicial propuesta en una ubicación de feature map. No equivale al objeto; el modelo la filtra y regresa.

**¿Qué hace el loader con máscaras?**

Abre la máscara binaria por instancia, obtiene píxeles no cero, calcula sus extremos como caja y lee la clase del nombre del archivo.

**¿Qué diferencia hay entre `model.train()` y `model.eval()` aquí?**

En inferencia se usa `eval()` para obtener predicciones. La función de pérdida de validación deja el modelo en `train()` y usa `no_grad()` para pedir pérdidas con targets, pero sin actualizar gradientes.

---

## 8. Cosas del código que conviene no memorizar como si fueran ideales

1. El comentario del dataset dice que ordena las imágenes; no las ordena explícitamente.
2. `eval_one_epoch` calcula pérdidas en modo `train()` dentro de `no_grad()`; no es la misma ruta que la inferencia.
3. `train_one_epoch` retropropaga suma ponderada, pero acumula una suma de pérdidas no ponderada. Solo coinciden exactamente porque los pesos actuales son todos uno.
4. La función de evaluación es de batch 1 aunque tenga argumento `batch_size`.
5. El emparejamiento de predicciones y GT usa la mejor IoU de cada GT sin una asignación global estrictamente uno-a-uno.
6. La etiqueta de clase se exige en la métrica multiclase, pero no para el contador espacial llamado RPN.
7. El cálculo local de IoU suma 1 a dimensiones, a diferencia de la convención continua habitual de TorchVision.
8. El notebook importa algunas cosas que no utiliza (`LabelBinarizer`, `y_score`, `batch_counter`, entre otras).
9. La selección de mejor modelo utiliza F1, aunque el comentario mencione AP.
10. La celda de entrenamiento omite épocas cuyos checkpoints ya existen. En la ejecución almacenada se cargan los seis checkpoints y no se vuelve a entrenar.

La idea al estudiar es separar **la teoría del detector**, **la interfaz de TorchVision**, **la lógica concreta de las funciones del laboratorio** y **las limitaciones de esta evaluación**. Esa distinción ayuda a responder con precisión aunque el código tenga simplificaciones.
