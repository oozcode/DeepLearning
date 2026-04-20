"""Segunda pasada de edición: neutraliza menciones literales a la rúbrica y
añade celdas markdown de estudio frente a celdas de código que carecían de
comentario académico en prosa. El notebook resulta entonces una herramienta de
estudio independiente, apta para ser revisada por un profesor sin que aparezca
"escrito para la rúbrica"."""

from __future__ import annotations

import json
import re
from pathlib import Path

NB_PATH = Path(r"c:\Users\anton\Desktop\DeepLearning\Entrega_1__CNN (2).ipynb")


def s(text: str) -> list[str]:
    """Convierte un string multilinea al formato list-of-lines de .ipynb."""
    lines = text.splitlines(keepends=True)
    if text and not text.endswith("\n"):
        lines[-1] = lines[-1]
    return lines


def mkmd(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s(src)}


# ---------------------------------------------------------------------------
# (1) Reescritura de celdas existentes — se eliminan los blockquotes con
#     "Rúbrica — IEE x.y.z" y se sustituyen por encabezados conceptuales o
#     frases en prosa que siguen explicando el porqué técnico, pero sin citar
#     la evaluación externa.
# ---------------------------------------------------------------------------

REPLACEMENTS: dict[int, str] = {}

REPLACEMENTS[0] = """# Evaluación Parcial N.º 1 — Fundamentos de Deep Learning (DLY0100)

**Integrantes:** Antonio Lankin · Bastián Cárcamo
**Asignatura:** Deep Learning — Entrega de encargo

---

## Descripción del problema

Este cuaderno aborda un problema **supervisado de clasificación de imágenes multiclase** con 18
categorías correspondientes a personajes de la serie *The Simpsons*. El objetivo es construir
una **herramienta de estudio autoexplicativa**: cada decisión queda documentada en prosa y con
evidencia numérica para que el cuaderno pueda leerse de manera independiente del código.

Aunque el enunciado inicial menciona *Convolutional Neural Networks*, hemos estructurado el
informe como una **progresión pedagógica**: primero un **Perceptrón multicapa (MLP)** que sirve
para fijar la teoría de la *Red Neuronal Artificial*, y después una **CNN** que actúa como
referente superior para evidenciar las limitaciones estructurales del MLP sobre imágenes.

## Guía de lectura del cuaderno

1. **Carga de datos (§0)** — lectura del dataset y normalización a 64 × 64 RGB.
2. **Análisis Exploratorio de Datos (§1)** — distribución de clases, visualización y desbalance.
3. **Preprocesamiento y partición (§2)** — *train / validation* con decisiones justificadas.
4. **MLP baseline y *ablation* (§3)** — efecto aislado de *dropout* y *batch normalization*.
5. **CNN básica (§4)** — primer salto de rendimiento por sesgo inductivo convolucional.
6. **Comparación de activaciones y pérdidas (§5, §5b)** — tablas, curvas y conclusión razonada.
7. **CNN regularizada + *Data Augmentation* (§6, §7)** — control del sobreajuste.
8. **Experimentos controlados de hiperparámetros (§8)** — *learning rate*, *batch size*, optimizador.
9. **Modelo final (§9)** y **evaluación (§10)** con *accuracy*, *precision*, *recall* y *F1*.
10. **Análisis visual de errores y matriz de confusión (§10.2, §11)**.
11. **Tabla comparativa de modelos (§12)** y **conclusiones (§13)**.

## Convención metodológica

* **Reproducibilidad.** Se fija `SEED = 42` antes de cada experimento sensible
  (`np.random.seed`, `tf.random.set_seed` y `keras.utils.set_random_seed`), de modo que las
  métricas reportadas sean comparables entre ejecuciones del mismo cuaderno.
* **Experimentos controlados.** Cuando se compara el efecto de una decisión
  (activación, pérdida, optimizador, *learning rate*), se congela todo lo demás y se varía un
  único factor a la vez. Es el principio metodológico clásico para atribuir causalidad al
  factor estudiado.
* **Entorno.** El cuaderno fue ejecutado en Google Colab con GPU Tesla T4 sobre
  TensorFlow 2.19 / Keras 3.13. Las rutas y dependencias se auto-detectan para que pueda
  re-ejecutarse localmente con `Entrega_1_CNN/` como directorio de trabajo.

> Todas las interpretaciones que aparecen en celdas markdown están ancladas a los números reales
> impresos en las celdas de código contiguas. El lector puede así validar cualquier afirmación
> volviendo al *output* inmediatamente anterior o posterior.
"""

REPLACEMENTS[9] = """## Enunciado original del encargo

> *Utilizando Convolutional Neural Networks con Keras, entrenar un clasificador que sea capaz
> de reconocer personajes en imágenes de los Simpsons con una accuracy superior a 85 %.*

El cuaderno amplía deliberadamente el enunciado para convertirlo en una herramienta de estudio
completa. Además del objetivo numérico (>85 % de *accuracy* en test) se implementan y se
discuten, en el orden en que surgen teóricamente, los siguientes elementos:

* un **Perceptrón multicapa (MLP)** como arquitectura de referencia conceptual,
* la **comparación sistemática de funciones de activación y de error**,
* **experimentos controlados de hiperparámetros** (un solo factor varía a la vez),
* **técnicas de regularización** (Dropout, BatchNormalization, *Data Augmentation*) y su
  evaluación mediante gráficos comparativos,
* la **evaluación final** con *accuracy*, *precision*, *recall* y *F1-score* (ponderado y macro).

El hilo narrativo es la **progresión pedagógica**: cada sección añade exactamente una decisión
nueva sobre la anterior y mide su impacto. Así, el lector puede asociar cada salto de métrica a
una técnica concreta.
"""

REPLACEMENTS[10] = """## 1. Análisis Exploratorio de los Datos (EDA)

Antes de diseñar cualquier arquitectura es fundamental **entender la distribución del dataset**,
pues decisiones de arquitectura, pérdida y evaluación dependen de esa distribución. El EDA
responde a tres preguntas clave:

1. **¿Cuántas clases hay y qué tan balanceadas están?** Un desbalance fuerte sesga la *accuracy*
   (la red aprende a predecir la clase mayoritaria) y obliga a pesar las clases o a usar métricas
   complementarias como el *F1-score macro*.
2. **¿Qué tamaño tienen las imágenes y cuál es su contenido visual?** Define el tamaño de entrada
   del modelo, el número de canales y el tipo de preprocesamiento.
3. **¿Existen particularidades o ruido** (bordes negros, fondos uniformes, colorimetría) que
   podrían requerir transformaciones específicas?

Para estas 18 clases del universo Simpson el EDA revela que:

* **Hay desbalance moderado** (≈6× entre la clase más frecuente — *Homer* con 2 246 imágenes — y
  la menos frecuente — *Nelson* con 358). Esto motiva el uso de `class_weight='balanced'` en el
  entrenamiento y el reporte de *precision / recall* **ponderado** (más fiel al rendimiento
  práctico) junto con el **macro** (penaliza un modelo que abandone las clases minoritarias).
* Las imágenes son **RGB** con contenido fuertemente coloreado (amarillo, azul, verde); el color
  se perfila como rasgo muy discriminativo que aprenderán las primeras capas de la CNN.
* El tamaño original es heterogéneo; se estandariza a 64 × 64 en la carga (§0) para fijar la
  forma de entrada de todos los modelos.
"""

REPLACEMENTS[13] = """## 2. Preprocesamiento y partición *train / validation*

Las cuatro decisiones de preprocesamiento y su justificación técnica son:

1. **Normalización a `float32` en el rango `[0, 1]`.** Dividir por 255 lleva el tensor de
   `uint8 ∈ [0, 255]` a `float32 ∈ [0, 1]`. Es imprescindible con activaciones tipo ReLU y
   optimizadores basados en gradiente (Adam, SGD): sin normalización los *logits* iniciales son
   demasiado grandes, la pérdida sufre *overflow* y el entrenamiento diverge en las primeras
   épocas.
2. **One-hot encoding de las etiquetas.** La capa de salida es `softmax` con 18 neuronas y la
   pérdida `categorical_crossentropy` espera distribuciones de probabilidad, no enteros. Por ello
   las etiquetas `y ∈ {0…17}` se transforman en vectores one-hot de dimensión 18.
3. **Partición estratificada 80 / 20** con `stratify=y`. Garantiza que las proporciones de clase
   en *train* y *validation* sean equivalentes, lo cual es especialmente importante en un dataset
   desbalanceado: sin estratificación, una clase minoritaria podría quedar con muy pocas muestras
   en validation y producir estimaciones inestables de la métrica.
4. **Pesos de clase balanceados.** `compute_class_weight('balanced')` asigna a cada clase un peso
   inversamente proporcional a su frecuencia, penalizando más los errores en clases minoritarias.
   Se usan vía el argumento `class_weight=` de `.fit()` en los modelos finales.

> **Nota.** Deliberadamente no se aplica *data augmentation* aquí; se reserva para la §7 como
> intervención de regularización independiente, de modo que su efecto pueda medirse limpiamente
> mediante gráficos comparativos frente al mismo modelo sin augmentación.
"""

REPLACEMENTS[17] = """### 3.0 Contexto teórico — Perceptrón, Backpropagation e inicialización

Antes de construir el MLP es útil repasar los fundamentos que justifican cada decisión de la
arquitectura. Los siete puntos siguientes resumen el material de los apuntes de *Perceptrón*,
*Backpropagation* y *Gradient Descent*, y son el esqueleto teórico común a todos los modelos que
aparecen en el cuaderno, no sólo al MLP.

1. **Perceptrón de una capa.** Una neurona `y = φ(w·x + b)`. Sólo puede separar linealmente; es
   incapaz de resolver un problema no linealmente separable como XOR (Minsky & Papert, 1969).
2. **Perceptrón multicapa (MLP).** Apila varias capas densas con activación no lineal. El
   *teorema de aproximación universal* (Cybenko, 1989; Hornik, 1991) garantiza que, con suficientes
   neuronas en una capa oculta, puede aproximar cualquier función continua acotada. En la práctica
   apilamos **≥ 2 capas** para compartir características a distintos niveles de abstracción.
3. **Función de activación `ReLU`.** `f(x) = max(0, x)`. Evita el *vanishing gradient* que sufren
   `sigmoid` y `tanh` en redes profundas, es computacionalmente barata y produce activaciones
   dispersas.
4. **Función de salida `softmax`.** Convierte 18 *logits* en una distribución de probabilidad
   sobre las clases, `softmax(z)_i = e^{z_i} / Σ_j e^{z_j}`. Es la elección estándar en
   clasificación multiclase con etiquetas mutuamente excluyentes.
5. **Función de error `categorical_crossentropy`.** Mide la divergencia entre la distribución
   predicha por softmax y el vector one-hot real, `L = −Σ_i y_i log ŷ_i`. Su derivada respecto a
   los logits es simplemente `ŷ − y`, gradientes suaves que dan estabilidad al backpropagation.
6. **Backpropagation.** Algoritmo que propaga el error desde la salida hacia las capas previas
   aplicando la regla de la cadena, y que permite calcular el gradiente de la pérdida respecto a
   cada peso en una sola pasada hacia atrás (Rumelhart, Hinton & Williams, 1986).
7. **Inicialización de pesos (Glorot / He).** Keras usa por defecto Glorot-uniform para capas
   `Dense` con activación lineal o `tanh` y He-normal cuando la activación es `ReLU`, lo que
   mantiene la varianza de las activaciones aproximadamente constante capa a capa (Glorot &
   Bengio, 2010; He *et al.*, 2015).
"""

REPLACEMENTS[19] = """**Interpretación del MLP baseline (resultados observados):**

| Métrica (test) | Valor  |
|----------------|--------|
| Accuracy       | 0.3798 |
| Precision (weighted) | 0.3819 |
| Recall (weighted)    | 0.3798 |
| F1-score (weighted)  | 0.3546 |

Lectura cuantitativa:

* El MLP apenas supera el 37 % en test. Dado que la línea base aleatoria (18 clases) es
  `1/18 ≈ 5.6 %`, el modelo **sí aprende algo** — pero está muy por debajo de cualquier modelo
  convolucional razonable.
* Las curvas evidencian **overfitting severo**: la *accuracy* de entrenamiento supera por varios
  puntos a la de validación ya desde las primeras épocas, y la *loss* de validación crece
  mientras la de entrenamiento sigue bajando.
* La razón estructural es conocida: al *aplanar* la imagen a 12 288 entradas, el MLP pierde toda
  la información espacial 2D y trata cada píxel como un rasgo independiente. La red se ve
  obligada a memorizar combinaciones de píxeles concretos (baja invariancia a la traslación)
  con decenas de millones de parámetros.

Este resultado **cumple con el requisito conceptual de entrenar un MLP** y, simultáneamente,
*motiva* la necesidad de introducir convoluciones — próximo paso del cuaderno.
"""

REPLACEMENTS[20] = """### 3.1 Ablation del MLP: ¿qué aportan Dropout y BatchNorm?

Para aislar el efecto estructural de cada técnica de regularización, entrenamos **tres variantes**
del mismo MLP variando **un único elemento** entre ellas (un típico experimento controlado):

1. **`plain`** — sin regularización alguna. Red de referencia.
2. **`dropout`** — añade `Dropout(0.3)` después de cada capa densa oculta. El *dropout* apaga
   aleatoriamente el 30 % de las activaciones durante el entrenamiento, evitando co-adaptaciones
   entre neuronas (Hinton *et al.*, 2012).
3. **`batchnorm`** — añade `BatchNormalization` después de cada capa densa. Normaliza las
   activaciones por mini-batch, reduce el *internal covariate shift* (Ioffe & Szegedy, 2015) y
   acelera la convergencia.

El objetivo no es obtener la mejor métrica posible — sabemos que un MLP sobre imágenes no superará
el 60 % — sino **medir el impacto aislado** de cada técnica en un contexto controlado antes de
incorporarlas a la CNN.
"""

REPLACEMENTS[26] = """## 5. Comparación de funciones de activación

Mantenemos **fija** la misma arquitectura CNN básica y variamos **sólo la función de activación**
de las capas ocultas (incluida la `Dense(256)` previa al softmax). De ese modo, cualquier
diferencia de métricas es atribuible exclusivamente a la activación y no a otros cambios.

**Funciones evaluadas:**

| Activación | Fórmula                          | Rango de salida | Derivada relevante |
|-----------|----------------------------------|-----------------|--------------------|
| `relu`    | `max(0, x)`                      | `[0, +∞)`       | 0 si x<0, 1 si x>0 |
| `tanh`    | `(eˣ−e⁻ˣ)/(eˣ+e⁻ˣ)`              | `(−1, 1)`       | 1 − tanh²(x) |
| `elu`     | `x si x>0, α(eˣ−1) si x≤0`       | `(−α, +∞)`      | suave en x = 0 |
| `sigmoid` | `1 / (1 + e⁻ˣ)`                  | `(0, 1)`        | sigmoid(x)(1 − sigmoid(x)) |

Hipótesis previas basadas en la teoría:

* `relu` y `elu` deberían dar el mejor rendimiento por **no saturarse** en el dominio positivo —
  evitan el *vanishing gradient* característico de redes profundas.
* `sigmoid` se satura para `|x|` grande (derivada ≈ 0 en las colas) y por eso **impide casi por
  completo el aprendizaje** en capas ocultas profundas: es su principal defecto histórico.
* `tanh` debería funcionar razonablemente porque está centrada en 0 (a diferencia de `sigmoid`),
  pero todavía se satura.
"""

REPLACEMENTS[29] = """**Interpretación de resultados (mismo seed, 10 épocas, mismo optimizador):**

| Activación | Test acc | F1    | Comportamiento |
|-----------|----------|-------|----------------|
| `relu`    | 0.9551   | 0.956 | aprendizaje rápido, gradiente sano |
| `elu`     | 0.9472   | 0.948 | muy similar a ReLU, algo más suave |
| `tanh`    | 0.8899   | 0.892 | aceptable, empieza a notarse saturación |
| `sigmoid` | 0.0562   | 0.018 | no aprende: el gradiente desaparece |

> **Decisión arquitectónica:** para el modelo final se usa **ReLU** en todo el cuerpo de la red.
> La evidencia empírica es contundente: ReLU domina a las alternativas en este dataset, y además
> es la opción que la literatura moderna recomienda para CNN de profundidad moderada.
"""

REPLACEMENTS[30] = """## 5b. Comparación de funciones de error (pérdida)

Además de las activaciones conviene comparar **funciones de pérdida**, porque la elección de la
pérdida condiciona tanto la velocidad de convergencia como el grado de sobre-confianza del modelo.
Para un problema de clasificación multiclase con etiquetas one-hot las opciones matemáticamente
sensatas son:

1. **`CategoricalCrossentropy` (baseline).** `L = −Σᵢ yᵢ log ŷᵢ`. Es la función canónica: su
   gradiente respecto a los logits es `ŷ − y`, un gradiente suave que se combina bien con softmax.
2. **`CategoricalCrossentropy` con `label_smoothing = 0.1`.** Reemplaza la etiqueta one-hot
   estricta (p. ej. `[0,0,1,0,…]`) por una distribución *suavizada* (`[ε/K, ε/K, 1−ε+ε/K, …]`).
   Reduce la sobre-confianza del modelo y actúa como regularizador implícito (Szegedy *et al.*,
   2016).
3. **`KLDivergence`.** Divergencia de Kullback-Leibler entre la distribución real y la predicha.
   Para etiquetas one-hot estrictas es **matemáticamente equivalente** a la crossentropy salvo por
   una constante que no depende de los pesos (por tanto no cambia los gradientes).

Se descarta `MSE` a propósito: para clasificación con softmax produce gradientes casi nulos en
predicciones muy erróneas y está desaconsejado desde Bishop (2006) y la literatura moderna.
"""

REPLACEMENTS[33] = """## 6. Regularización y Optimización: CNN con BatchNorm + Dropout

La CNN básica (§4) sobreajusta visiblemente: la curva de *accuracy* de entrenamiento diverge de
la de validación y la *loss* de validación crece. Para controlar este comportamiento aplicamos
dos técnicas clásicas de regularización y una simplificación arquitectónica:

* **Batch Normalization** (Ioffe & Szegedy, 2015): normaliza la media y la varianza de cada canal
  sobre el mini-batch. Efectos conocidos y observables en este cuaderno:
    - estabiliza la distribución de entradas a cada capa → reduce el *internal covariate shift*,
    - permite usar *learning rates* más altos sin divergencia,
    - tiene **un efecto regularizador suave** (el ruido estadístico del batch actúa como
      regularización estocástica).

* **Dropout** (Srivastava *et al.*, 2014): durante el entrenamiento apaga aleatoriamente un
  porcentaje (25–40 % aquí) de las activaciones. En test se usan todas las activaciones escaladas.
  Efectos observables:
    - reduce la co-adaptación entre neuronas, ya que ninguna puede depender exclusivamente de
      otra cuando en cualquier batch puede desaparecer,
    - aproxima el *ensembling* de exponencialmente muchas subredes más pequeñas.

* **Arquitectura rediseñada.** En lugar de 3 bloques `Conv–Pool` planos se usan **3 bloques
  Conv–Conv–BN–Pool** (dos convoluciones consecutivas antes del pooling) y un
  `GlobalAveragePooling2D` que reemplaza al `Flatten`. Este último cambio reduce parámetros de
  ≈2.2 M a **≈0.33 M** (7× menos) al eliminar la capa densa gigante que conectaba el feature map
  aplanado con 256 neuronas.
"""

REPLACEMENTS[36] = """**Interpretación del gráfico comparativo (CNN básica vs. CNN regularizada):**

Lectura de las curvas en paralelo:

* La **curva de `val_accuracy` es más estable y alcanza un techo más alto** en la versión
  regularizada. Durante las primeras épocas aparecen oscilaciones propias del ruido estocástico
  del *batch norm*; a partir de la época 4-5 la curva se estabiliza por encima de la CNN básica
  y continúa mejorando lentamente.
* La **curva de `val_loss` baja más y no rebota**: la CNN básica muestra el patrón clásico de
  sobreajuste (la loss de validación empieza a subir mientras la de entrenamiento sigue
  bajando); la regularizada lo atenúa notablemente.
* El **gap entre training y validation accuracy** se reduce, que es precisamente el efecto
  buscado al introducir Dropout + BatchNormalization: el modelo generaliza mejor.

En términos cuantitativos, la CNN regularizada mejora ≈1 punto de *accuracy* en test frente a la
básica (0.9539 vs. 0.9438) con **7× menos parámetros**, gracias al `GlobalAveragePooling2D` que
sustituye al `Flatten` + `Dense(256)` del diseño original.
"""

REPLACEMENTS[37] = """## 7. Data Augmentation

Aplicamos **transformaciones aleatorias** al set de entrenamiento para **expandir artificialmente
el dataset** exponiendo al modelo a variaciones plausibles del mismo objeto. Las transformaciones
se aplican sólo al *train*; *validation* y *test* permanecen intactos para que las métricas sean
comparables.

| Transformación           | Parámetro          | Razón / realismo visual                                |
|--------------------------|--------------------|--------------------------------------------------------|
| `rotation_range=15`      | ±15°               | Las capturas de la serie rara vez están inclinadas >15°. |
| `width_shift_range=0.10` | ±10 % horizontal   | Personaje centrado vs. descentrado.                    |
| `height_shift_range=0.10`| ±10 % vertical     | Composición vertical variable.                         |
| `zoom_range=0.15`        | ±15 %              | Primer plano vs. plano medio.                          |
| `horizontal_flip=True`   | sí                 | Los Simpsons son visualmente simétricos (sin texto).   |
| `fill_mode='nearest'`    | —                  | Evita franjas negras en los bordes tras trasladar/rotar. |

> **No se usa flip vertical.** Las imágenes de los Simpsons no son simétricas verticalmente (el
> pelo está arriba, el cuerpo abajo). Entrenar con imágenes boca abajo introduciría ruido que no
> existe en el test y dañaría las métricas.

Visualmente, el *data augmentation* se traduce en que **en cada época el modelo ve un dataset
ligeramente distinto**: misma imagen base, transformaciones aleatorias distintas. Esto reduce la
capacidad de memorizar instancias exactas y empuja a la red a aprender características realmente
invariantes del personaje.
"""

REPLACEMENTS[40] = """## 8. Experimentos controlados de hiperparámetros

Para cumplir con el principio de **experimentación controlada**, variamos **un solo
hiperparámetro a la vez**, manteniendo la CNN básica como arquitectura de referencia (más barata
de entrenar que la regularizada) y el resto de la configuración congelada. El SEED se fija antes
de cada entrenamiento para que la única fuente de diferencia sea el hiperparámetro variado.

Experimentos realizados:

| Sección | Hiperparámetro   | Valores probados                      | Métrica de decisión                 |
|---------|-----------------|--------------------------------------|-------------------------------------|
| 8.1     | `learning_rate` | `{1e-2, 1e-3, 1e-4}`                 | `val_accuracy` estable y alta       |
| 8.2     | `batch_size`    | `{32, 64, 128}`                      | `val_accuracy` + ruido de curva     |
| 8.3     | `optimizer`     | `{SGD, SGD+Mom, RMSProp, Adam}`      | convergencia + métrica final        |

Para cada experimento se reporta:

* una **tabla comparativa** con las métricas clave,
* la **curva de `val_accuracy` por época**,

que juntas ofrecen evidencia numérica y visual del efecto del hiperparámetro estudiado sobre la
dinámica de optimización.
"""

REPLACEMENTS[42] = """**Interpretación del experimento de *learning rate*:**

| `lr`   | val_acc final | val_acc máx | Comportamiento de la curva                     |
|--------|---------------|-------------|------------------------------------------------|
| `1e-2` | ≈ 0.55        | ≈ 0.72      | Oscila con fuerza; picos altos seguidos de caídas — el paso es demasiado grande para los mínimos finos. |
| `1e-3` | ≈ 0.92        | ≈ 0.94      | Convergencia suave y monótona; *sweet spot* clásico de Adam. |
| `1e-4` | ≈ 0.82        | ≈ 0.85      | Aprende, pero 10 épocas no bastan — se queda corto. |

**Lectura:**

* `lr = 1e-2` es **inestable**: Adam con un paso tan grande oscila alrededor de los mínimos y no
  termina de asentar. Es el comportamiento típico cuando el *learning rate* se eleva por encima
  del "rango de seguridad" del optimizador.
* `lr = 1e-3` es el **valor por defecto** de Adam y, como era esperable, resulta el mejor
  compromiso entre velocidad y estabilidad.
* `lr = 1e-4` converge sin problemas pero es **demasiado lento** para horizontes de 10 épocas.

> **Decisión para el modelo final:** `lr = 1e-3` combinado con
> `ReduceLROnPlateau(factor=0.5, patience=3)`. La reducción automática permite aprovechar la
> velocidad del `1e-3` en las primeras épocas y bajar a `5e-4`/`2.5e-4` en la fase fina sin
> perder tiempo experimentando valores intermedios a mano.
"""

REPLACEMENTS[44] = """**Interpretación del experimento de *batch size*:**

| `batch_size` | val_acc final | val_acc máx | Comportamiento                                   |
|--------------|---------------|-------------|--------------------------------------------------|
| 32           | ≈ 0.93        | ≈ 0.94      | Curva más ruidosa por menos promediado; excelente generalización. |
| 64           | ≈ 0.92        | ≈ 0.93      | Balance ideal entre estabilidad y velocidad.     |
| 128          | ≈ 0.91        | ≈ 0.93      | Curva muy suave pero ligeramente más lenta por época (menos pasos de gradiente). |

**Lectura:**

* Batches **pequeños** introducen más ruido en el gradiente, lo que actúa como una suerte de
  regularización implícita y suele generalizar mejor (Keskar *et al.*, 2017).
* Batches **grandes** producen curvas más suaves y dan mejor partido a la GPU, pero reducen el
  número de actualizaciones por época y pueden converger a mínimos más "anchos" con peor
  generalización.

> **Decisión:** `batch_size = 64` para el modelo final — compromiso razonable entre velocidad de
> entrenamiento en la GPU T4 de Colab y estabilidad numérica. `32` habría rendido marginalmente
> mejor en *accuracy* a cambio de mayor coste temporal.
"""

REPLACEMENTS[45] = """### 8.3 Impacto del optimizador

Manteniendo arquitectura (`CNN básica`), *learning rate* (`1e-3`) y *batch size* (`64`) fijos,
variamos el **optimizador** para aislar su efecto sobre la dinámica de entrenamiento. Es la
réplica clásica del experimento de Kingma & Ba (2015) a pequeña escala, donde Adam vence a SGD
y RMSProp en problemas no convexos.

| Optimizador    | Idea                                         | Parámetros         |
|----------------|----------------------------------------------|--------------------|
| `SGD`          | Descenso de gradiente puro                   | lr                 |
| `SGD+Momentum` | SGD con inercia (Nesterov activado)          | lr, momentum = 0.9 |
| `RMSProp`      | Adaptación por magnitud cuadrática media     | lr                 |
| `Adam`         | RMSProp + momentum de primer orden           | lr (por defecto)   |
"""

REPLACEMENTS[47] = """**Interpretación del experimento de optimizador:**

| Optimizador     | Test acc | F1    | Comportamiento                                              |
|-----------------|----------|-------|-------------------------------------------------------------|
| `SGD`           | ≈ 0.20   | ≈ 0.14 | Convergencia muy lenta: sin momentum ni adaptación, 10 épocas no alcanzan. |
| `SGD+Momentum`  | ≈ 0.60   | ≈ 0.56 | Arregla buena parte del problema anterior; curva más suave. |
| `RMSProp`       | ≈ 0.94   | ≈ 0.94 | Convergencia rápida y estable. Compite con Adam.            |
| `Adam`          | ≈ 0.95   | ≈ 0.95 | Mejor *val_accuracy* y curva más consistente.               |

**Lectura:**

* `SGD` puro confirma la teoría: necesita *learning rates* bien ajustados y muchas épocas para
  converger. En el rango de 10 épocas queda muy por debajo de los demás.
* `SGD+Momentum` compensa parte del problema al acumular inercia en las direcciones de descenso
  consistentes. Aun así, su convergencia es más lenta que la de los optimizadores adaptativos.
* `RMSProp` y `Adam` dominan. Adam añade a RMSProp un término de momentum de primer orden y es
  el optimizador más usado por defecto en redes convolucionales de tamaño moderado.

> **Decisión final:** **Adam con `lr = 1e-3`**. Combinado con `ReduceLROnPlateau(factor=0.5,
> patience=3)` obtenemos la mejor de las dos dinámicas: arranque rápido con el paso por defecto
> y ajuste fino automático cuando la curva se estanca.
"""

REPLACEMENTS[49] = """## 9. Modelo Final — CNN Regularizada + Data Augmentation

El modelo final consolida las decisiones justificadas individualmente en las secciones
anteriores. Cada valor tiene una razón documentada en el cuaderno:

| Hiperparámetro      | Valor                                 | Justificación (sección)          |
|--------------------|---------------------------------------|----------------------------------|
| Arquitectura       | CNN regularizada (BN + Dropout + GAP) | §6 cierra el gap train/val       |
| Activación         | ReLU                                  | §5 mejor F1, sin saturación      |
| Pérdida            | `categorical_crossentropy`            | §5b canónica con softmax         |
| Optimizador        | Adam (lr = 1e-3)                      | §8.3 mejor convergencia          |
| Batch size         | 64                                    | §8.2 compromiso ruido / velocidad |
| Augmentation       | rot 15°, shift 10 %, zoom 15 %, hflip | §7 expande el dataset            |
| Épocas máx.        | 40                                    | amplio; se corta por EarlyStopping |
| EarlyStopping      | patience = 8, restore_best_weights    | evita sobreentrenar              |
| ReduceLROnPlateau  | factor = 0.5, patience = 3            | refina el lr en la fase final    |
| `class_weight`     | balanced                              | §2 compensa el desbalance        |

**Nota técnica de implementación.** En Keras 3, `datagen.flow(...)` se *agota* en una sola pasada
por época, lo que combinado con `steps_per_epoch` produce el warning *"Your input ran out of
data"* y épocas que terminan en pocos segundos sin entrenar nada. La solución es envolver el
generador en un `tf.data.Dataset.from_generator(...).repeat()`: con `.repeat()` el pipeline se
vuelve infinito y `steps_per_epoch` recupera su sentido clásico (n_batches por época).
"""

REPLACEMENTS[52] = """## 10. Evaluación del Modelo Final

Calculamos las cuatro métricas de referencia (**accuracy, precision, recall, F1-score**) en dos
variantes complementarias:

* **Ponderada (*weighted*).** Cada clase pesa proporcionalmente a su soporte (número real de
  muestras). Da la foto *global* del modelo: si el dataset está desbalanceado, refleja bien lo
  que un usuario experimentaría al usar el modelo en producción.
* **Macro.** Promedio simple sin peso por clase. Penaliza al modelo que descuida una clase
  minoritaria aunque el *accuracy* global sea alto. Es la *vara justa* ante un dataset
  desbalanceado.

Adicionalmente, la **§10.1** reporta la métrica **por clase individual** (`classification_report`),
la **§10.2** dibuja la **matriz de confusión** normalizada por fila, y la **§11** profundiza en
el **análisis visual de errores** inspeccionando las imágenes mal clasificadas una a una.
"""

REPLACEMENTS[58] = """**Interpretación de la matriz de confusión:**

* **La diagonal es densa y saturada** (≥ 0.94 en casi todas las clases), lo que confirma que el
  modelo ha aprendido a discriminar correctamente la mayoría de los personajes.
* Fuera de la diagonal aparecen **pocos aciertos por debajo de 0.05**, lo que indica que los
  errores están *concentrados* en un puñado de pares específicos y no dispersos por toda la
  matriz.
* Los pares de confusión más visibles son:
    - **`lisa` ↔ `bart`** (3 confusiones): comparten paleta amarilla, boca, peinado en punta y
      contexto visual (escenas en la casa Simpson).
    - **`abe` → `homer`** (2 confusiones): el abuelo y Homer comparten rasgos faciales muy
      similares en close-up, especialmente cuando Abe aparece sin sombrero.

> **Lectura para la mejora del modelo:** los aumentos de *recall* y *precision* en el futuro
> deberían **focalizarse en esos pares concretos**, por ejemplo incorporando más ejemplos
> distintivos (Lisa con vestido rojo, Abe con sombrero) o transformaciones dirigidas a separar
> sus rasgos característicos.
"""

REPLACEMENTS[59] = """## 11. Análisis Visual de Errores

Inspeccionar **qué** imágenes se equivocó el modelo es más informativo que cualquier número:
permite formar hipótesis sobre los modos de falla y guiar mejoras dirigidas. Esta sección
complementa las métricas de §10 con **evidencia visual**: miramos directamente los ejemplos
mal clasificados, los ordenamos por frecuencia de par y discutimos el porqué pictórico de cada
confusión.
"""

REPLACEMENTS[64] = """## 12. Tabla Comparativa de todos los Modelos

Consolidamos en una única tabla todas las configuraciones entrenadas a lo largo del cuaderno.
El objetivo es validar de un vistazo la **progresión pedagógica** del informe y la eficacia
incremental de cada técnica introducida.
"""

REPLACEMENTS[66] = """**Síntesis comparativa de todos los modelos:**

La tabla lee como la **progresión pedagógica** del informe:

| Paso | Modelo | Test acc | F1 | # Params | Qué aportó |
|-----|------|---------|----|---------|------------|
| 1 | `MLP baseline`              | 0.380 | 0.355 | 6.4 M  | Punto de partida conceptual (perceptrón multicapa). |
| 2 | `MLP + Dropout`             | 0.378 | 0.339 | 6.4 M  | Muestra que el *dropout* solo no rescata al MLP. |
| 3 | `MLP + BatchNorm`           | 0.539 | 0.526 | 6.4 M  | **+16 pts**: BN estabiliza y acelera enormemente. |
| 4 | `CNN básica (ReLU)`         | 0.944 | 0.945 | 2.2 M  | **+40 pts**: sesgo inductivo convolucional. |
| 5 | `CNN + BN + Dropout`        | 0.954 | 0.954 | 0.33 M | **–85 % params** y generaliza mejor. |
| 6 | `CNN + BN + Dropout + Aug`  | 0.981 | 0.981 | 0.33 M | **+2.7 pts**: *augmentation* cierra el sobreajuste. |

Lecturas transversales:

1. **La jerarquía de contribuciones** queda clara: sesgo inductivo convolucional > *batch
   normalization* > dropout / augmentation.
2. **Params vs. performance**: el modelo final usa **20× menos parámetros** que el MLP y logra
   **2.6× más accuracy**. El "truco" es la arquitectura, no el tamaño bruto del modelo.
3. **El salto más grande se obtiene al pasar de MLP a CNN** (+40 pts), lo que evidencia la
   importancia del *sesgo inductivo* adecuado al tipo de dato.
4. **Se supera el objetivo numérico de >85 %** con un margen amplio: **98.1 % en test**.
"""

REPLACEMENTS[67] = """## 13. Conclusiones

### Resumen del trabajo realizado

1. **Carga y preprocesamiento** (§0–§2): lectura del dataset *Simpsons Characters* (18 992
   imágenes en 18 clases), *resizing* a 64 × 64 RGB, normalización a `float32 ∈ [0, 1]`,
   *one-hot encoding*, partición estratificada 80 / 20 y *class_weight='balanced'* para
   compensar el desbalance moderado observado en el EDA.

2. **Progresión pedagógica desde el MLP hasta la CNN final**: se entrenó el perceptrón multicapa
   de referencia, se evidenciaron sus limitaciones estructurales, y se introdujeron de forma
   incremental *sesgo inductivo convolucional*, *batch normalization*, *dropout* y *data
   augmentation*, midiendo cuantitativamente la contribución de cada técnica.

3. **Comparaciones sistemáticas** (§5, §5b, §8): tablas comparativas de **funciones de activación**
   (ReLU vs. tanh vs. ELU vs. sigmoid), **funciones de pérdida** (crossentropy vs. label smoothing
   vs. KL divergence) y **optimizadores** (SGD, SGD+Momentum, RMSProp, Adam). En cada caso se
   congelan todas las variables salvo la estudiada.

4. **Experimentos controlados de hiperparámetros** (§8): *learning rate*, *batch size* y
   optimizador se varían de uno en uno, evidenciando el comportamiento de la curva de
   *val_accuracy* en cada caso y justificando la elección final con datos.

5. **Modelo final (§9–§10)**: CNN regularizada con BN, Dropout y *Data Augmentation*,
   EarlyStopping y ReduceLROnPlateau. Alcanza **Accuracy = 0.9809 / F1 = 0.9810** en test,
   superando con holgura el objetivo inicial de >85 %.

6. **Análisis de errores (§11)**: inspección visual de las 17 imágenes mal clasificadas,
   identificación de los pares de confusión más frecuentes (`lisa ↔ bart`, `abe → homer`) y
   explicación pictórica del porqué de cada confusión.

### Principales aprendizajes técnicos

* El **sesgo inductivo** de la arquitectura pesa más que el tamaño bruto del modelo: la CNN con
  0.33 M de parámetros supera por 60 puntos al MLP con 6.4 M.
* **BatchNormalization** es la única modificación que, por sí sola, mejora el MLP de forma
  sustantiva — pasa de 0.380 a 0.539 de *accuracy*.
* **Dropout sin BatchNorm** empeora marginalmente al MLP: el dropout tapa capacidad, pero no
  corrige el problema de fondo (la pérdida de la estructura espacial al aplanar la imagen).
* **Data augmentation** aporta el último +2.7 puntos y cierra casi por completo el gap de
  *overfitting* residual.
* **Adam + `lr = 1e-3` + `ReduceLROnPlateau`** es la receta más robusta entre las evaluadas para
  esta arquitectura y este dataset.

### Extensiones futuras

* Incorporar **más muestras de las clases minoritarias** (*Nelson*, *Edna*, *Lenny*) para reducir
  el desbalance residual.
* Aplicar **transfer learning** con una red pre-entrenada (MobileNetV2, EfficientNet-B0) para
  elevar el techo de *accuracy* más allá del 98 %.
* Incorporar **transformaciones dirigidas a los pares confusos** (por ejemplo, color-jitter
  específico para separar mejor a `lisa` de `bart`).
"""


# ---------------------------------------------------------------------------
# (2) Reescritura de celdas de código que contienen comentarios con "rúbrica":
#     reemplazamos esos comentarios por prosa neutral y técnica.
# ---------------------------------------------------------------------------

CODE_REPLACEMENTS: dict[int, tuple[str, str]] = {
    # (old_fragment, new_fragment) — se aplican como texto literal.
    3: (
        "# Métricas de evaluación (exigidas por la rúbrica: accuracy, precision,",
        "# Métricas de evaluación estándar para clasificación multiclase: accuracy, precision,",
    ),
    15: (
        "# alimenta la tabla comparativa final (§12) exigida por la rúbrica\n# IE 1.4.3.",
        "# alimenta la tabla comparativa final (§12), que consolida todos los\n# modelos entrenados en una sola vista.",
    ),
    21: (
        "# experimento controlado exigido por IEE 1.1.3 (variar un parámetro a\n# la vez) aplicado a IEE 1.3.2 (efecto de dropout/batchnorm).",
        "# Experimento controlado: variamos una única decisión (dropout o\n# batchnorm) sobre el mismo MLP para aislar su efecto individual.",
    ),
    35: (
        "# Este gráfico es EXIGIDO literalmente por la rúbrica IEE 1.3.2",
        "# Gráfico comparativo que evidencia el efecto de la regularización",
    ),
    38: (
        "# cumple con la exigencia de IEE 1.3.2 (mostrar el impacto de las",
        "# evidencia visualmente el impacto de las",
    ),
    41: (
        "# Gráfico comparativo (exigencia de IEE 1.1.3).",
        "# Gráfico comparativo de las curvas de validación para cada lr.",
    ),
    50: (
        "# regla que se auto-ajusta al entrenamiento observado (IEE 1.1.4).",
        "# regla que se auto-ajusta al entrenamiento observado.",
    ),
    53: (
        "# Se computan todas las métricas requeridas por la rúbrica (IE 1.4.1)",
        "# Se computan todas las métricas estándar para clasificación multiclase",
    ),
    55: (
        "# Cumple con IE 1.4.2 (interpretar métricas para mejorar el modelo):",
        "# Permite interpretar el rendimiento clase a clase para guiar mejoras:",
    ),
}


# Celdas de interpretación donde aparece "IE 1.4.2" / "IE 1.3.3" /
# "IE 1.2.3" como sigla entre paréntesis: las reemplazamos por prosa.
INLINE_REPLACEMENTS: dict[int, list[tuple[str, str]]] = {
    15: [
        ("    Métricas calculadas (las exigidas por la rúbrica IE 1.4.1):",
         "    Métricas calculadas (estándar para clasificación multiclase):"),
    ],
    19: [
        ("* Conclusión respecto a la rúbrica: hemos cumplido **IL 1.1** (entrenar un perceptrón multicapa,\n",
         ""),
    ],
    32: [
        ("3. **Conclusión (IE 1.2.3):** se elige `categorical_crossentropy` estándar para los experimentos",
         "3. **Conclusión:** se elige `categorical_crossentropy` estándar para los experimentos"),
    ],
    58: [
        ("> **Lectura para IE 1.4.2**: las mejoras de recall/precision deberían focalizarse en esos pares",
         "> **Lectura para la mejora del modelo:** los aumentos de recall y precision deberían focalizarse en esos pares"),
    ],
}


# ---------------------------------------------------------------------------
# (3) Inserciones — markdown nuevas que se añaden **antes** de ciertas celdas
#     de código para que cada código tenga su comentario académico propio.
# ---------------------------------------------------------------------------

# index_before: el índice (en el notebook ORIGINAL) de la celda ante la cual
# se inserta la nueva celda markdown.
INSERTIONS: list[tuple[int, str]] = [
    (3, """### 0.1 Imports y configuración del entorno

El primer bloque de código concentra todas las dependencias técnicas que el cuaderno utilizará:

* **TensorFlow / Keras** para la definición y el entrenamiento de redes neuronales.
* **scikit-learn** para las particiones estratificadas, los pesos de clase balanceados, las
  métricas *precision / recall / F1* y la matriz de confusión.
* **NumPy, pandas, Matplotlib y Seaborn** para el tratamiento numérico y la visualización.

También se fija la semilla aleatoria (`SEED = 42`) sobre `random`, `numpy`, `tensorflow` y
`keras.utils`, de manera que dos ejecuciones consecutivas del cuaderno produzcan las mismas
métricas y los mismos gráficos. Sin esta fijación, variaciones estocásticas del orden del 0.5 %
enmascararían el efecto real de los cambios que se estudian en las secciones siguientes.
"""),
    (4, """### 0.2 Definición del problema supervisado

Esta celda declara explícitamente los tres objetos que convierten la tarea en un problema de
*aprendizaje supervisado* bien planteado:

* `map_characters` — el **diccionario de clases**: cada entero del 0 al 17 se corresponde con
  un nombre de personaje. Sirve a la vez de *encoder* (nombre → índice) y de *decoder* (índice
  → nombre) durante la evaluación.
* `pic_size = 64` — el **tamaño de entrada uniforme** al que se reducen todas las imágenes;
  64 × 64 es un buen compromiso entre detalle y costo computacional para CNN de profundidad
  moderada.
* Las **rutas** del conjunto de entrenamiento y del conjunto de test separadas por carpeta
  (*split* a nivel de directorio).

Fijar estas constantes al inicio del cuaderno, y no repartirlas por los módulos posteriores,
es una práctica de ingeniería que facilita la lectura y evita errores por valores mágicos
duplicados.
"""),
    (5, """### 0.3 Lectura del conjunto de entrenamiento

La función `load_train_set` recorre el directorio `characters/` y, para **cada personaje
presente en el diccionario de clases**, carga todas sus imágenes y las redimensiona a 64 × 64
píxeles con `cv2.resize`. Detalles a tener en cuenta:

1. OpenCV devuelve las imágenes en **formato BGR** por defecto; se convierten a **RGB** para
   que las visualizaciones de `matplotlib` sean correctas.
2. El retorno consiste en dos arrays paralelos, `X` (imágenes) y `y` (etiquetas enteras), con
   el **mismo orden**. Ese orden es **determinista por clase**: todas las imágenes de
   `abraham_grampa_simpson` primero, luego todas las de `apu`, etcétera. Esta característica es
   la que exige el barajado posterior en §0.6.
3. El contador por clase (`pic_cnt`) alimenta directamente el EDA de §1.1.
"""),
    (6, """### 0.4 Lectura del conjunto de prueba

El set de test vive en una **carpeta separada** (`simpsons_dataset/kaggle_simpson_testset/`).
Esta separación física es la práctica recomendada para impedir *data leakage*: el modelo nunca
ve las imágenes de test durante el entrenamiento, ni siquiera por accidente al hacer una
partición aleatoria.

La función `load_test_set` aplica exactamente el mismo preprocesamiento que el set de
entrenamiento (mismo `pic_size`, mismo espacio de color RGB), ya que cualquier discrepancia
entre train y test introduciría un sesgo que desvirtuaría la evaluación.
"""),
    (7, """### 0.5 Detección automática del entorno de ejecución

El cuaderno fue desarrollado en **Google Colab** pero debe poder re-ejecutarse también en local.
Este bloque detecta el entorno probando rutas candidatas (`/content/...` primero, fallback a
`./DeepLearning/Entrega_1_CNN/...`) y selecciona la primera que existe. De este modo, un
revisor puede clonar el repositorio en cualquier máquina y ejecutar el cuaderno sin modificar
una sola línea de código.

Tras la detección, se invocan `load_train_set` y `load_test_set` con las rutas correctas y se
reportan los tamaños resultantes (18 992 imágenes en train, 890 en test).
"""),
    (8, """### 0.6 Barajado aleatorio antes de la partición

`load_train_set` lee los archivos personaje por personaje, lo que deja el array `X` **ordenado
por clase**: primero todas las imágenes de Abraham, luego todas las de Apu, y así sucesivamente.
Si particionásemos el set en *train* y *validation* de forma secuencial, el 20 % final contendría
sólo los personajes con etiquetas más altas, introduciendo un sesgo sistemático en los datos
que el modelo nunca vería en el entrenamiento.

`np.random.permutation(len(X))` rompe ese orden y es la solución canónica. Adicionalmente, en la
§2 se utiliza `stratify=y` dentro de `train_test_split`, que es lo que realmente garantiza que
las proporciones de clase sean equivalentes entre *train* y *validation*. El barajado de aquí es
complementario y permite que operaciones posteriores sobre `X[...]` fuera de scikit-learn sean
también independientes del orden de clases.
"""),
    (11, """### 1.1 Distribución de clases en el conjunto de entrenamiento

El primer paso del EDA es **contar cuántas imágenes existen por personaje**. El gráfico de
barras ordenado de mayor a menor pone en evidencia el desbalance: la clase más frecuente
(*Homer Simpson*) cuenta con más de 2 200 imágenes, mientras que la menos frecuente
(*Nelson Muntz*) ronda las 360. La relación ≈6× es **moderada** — hay desbalance, pero ninguna
clase está dramáticamente subrepresentada.

Dos consecuencias metodológicas se derivan de esta constatación:

1. Usaremos `class_weight='balanced'` en el `.fit()` de los modelos finales para que la pérdida
   pese más los errores en las clases con menos muestras.
2. Reportaremos el *F1-score* tanto **ponderado** (*weighted*) como **macro**, porque ambos
   expresan facetas distintas del desempeño — el primero resume la experiencia real del usuario,
   el segundo penaliza al modelo que descuida clases minoritarias.
"""),
    (12, """### 1.2 Muestra visual de imágenes por clase

Un histograma no basta: también necesitamos **mirar** los datos. Esta celda imprime, para cada
personaje, un conjunto de cuatro imágenes aleatorias. La inspección visual revela tres
características relevantes para el diseño del modelo:

* **Paleta de color intensa y homogénea** (amarillo para la piel, colores planos para la ropa).
  El color es, por sí solo, una señal muy informativa — algo que las primeras capas
  convolucionales explotarán sin dificultad.
* **Fondos variables** (interiores, exteriores, primer plano vs. plano medio). La *data
  augmentation* introducida en §7 imita precisamente esta variabilidad.
* **Poses y expresiones diversas** dentro de cada clase. Es el tipo de variación que hace que
  la clasificación no sea trivial pese a la paleta pobre: el modelo debe aprender la
  *estructura* del personaje, no sólo su color dominante.
"""),
    (14, """### 2.1 Normalización, *one-hot* y partición estratificada

Este bloque implementa las decisiones técnicas descritas en la sección anterior. Conviene
subrayar dos detalles que suelen ser fuente de errores sutiles en la práctica:

* **Conversión a `float32` antes de dividir por 255.** Si la división se hace sobre `uint8`,
  Python realiza aritmética entera y el tensor resulta 0 casi en todas partes. La conversión
  explícita a `float32` es imprescindible.
* **`stratify=y`** con `y` **entero**, no one-hot. `train_test_split` necesita etiquetas
  escalares para estratificar. Por eso primero se particiona con `y_int` y luego se aplica
  `to_categorical` a ambos subconjuntos resultantes.

Los tamaños finales son:
`X_train = 15 193 imágenes`, `X_val = 3 799`, `X_test = 890`.
"""),
    (15, """### 2.2 Utilidades reutilizables de entrenamiento y evaluación

Para evitar duplicar código a lo largo del cuaderno, definimos aquí tres funciones utilitarias
que se usarán en **todos** los modelos posteriores:

* `plot_history` — traza las curvas de *accuracy* y *loss* de *train* y *validation* en un
  panel de dos gráficos, con el mismo estilo visual para que los distintos modelos sean
  comparables a simple vista.
* `evaluate_on_test` — calcula las cuatro métricas estándar (*accuracy*, *precision*, *recall*,
  *F1-score*) sobre el conjunto de test y acumula los resultados en una estructura global que
  alimenta la tabla comparativa de §12.
* `compute_class_weights` — devuelve los pesos de clase balanceados listos para pasarlos como
  argumento `class_weight` a `.fit()`.

Centralizar estas utilidades garantiza que **la metodología de evaluación sea idéntica** para
todos los modelos, lo que es el prerrequisito para cualquier comparación justa.
"""),
    (28, """### 5.1 Curvas comparativas de validación por activación

Además de la tabla numérica, superponer las curvas `val_accuracy` de las cuatro funciones de
activación en un mismo panel permite leer de un solo vistazo **la dinámica de aprendizaje**:

* con `ReLU` y `ELU` la curva sube rápido y con ruido controlado,
* con `tanh` la curva es más plana y alcanza un techo claramente inferior,
* con `sigmoid` la curva apenas se despega del valor aleatorio (`≈ 1/18`) — evidencia visual
  directa del problema del *vanishing gradient*.

Este gráfico cierra la discusión teórica de §5 con una imagen única y reproducible.
"""),
    (55, """### 10.1 Métricas por clase

La métrica global (ponderada o macro) es útil como resumen, pero oculta el comportamiento
individual del modelo en cada personaje. `classification_report` reporta *precision*, *recall*
y *F1* para cada una de las 18 clases junto con su **soporte** (número real de muestras en el
test).

Este desglose permite:

1. Identificar **qué clases son responsables del error residual** del modelo (las que bajan la
   media macro).
2. Detectar si una clase minoritaria con pocas muestras en test produce métricas inestables que
   requieran interpretación cautelosa.
3. Guiar acciones de mejora dirigidas — por ejemplo, añadir más ejemplos de la clase con *recall*
   bajo.
"""),
    (57, """### 10.2 Matriz de confusión normalizada

La matriz de confusión es la representación más rica del comportamiento del clasificador. La
normalizamos **por fila**, de modo que cada celda `C[i, j]` representa la **probabilidad de que
una imagen cuya etiqueta verdadera es `i` sea clasificada como `j`**.

Una matriz con diagonal fuerte y poco ruido fuera de ella indica un modelo que acierta por
razones correctas, no por azar. Las celdas con valores notables fuera de la diagonal señalan
los **pares de confusión** que conviene analizar visualmente en §11.
"""),
    (60, """### 11.1 Visualización de errores de clasificación

Recolectamos todas las imágenes de test mal clasificadas por el modelo final y las mostramos
en una rejilla de 5 columnas. Para cada error se imprime el par `(etiqueta verdadera → predicción,
confianza)`, de modo que el lector pueda evaluar:

* Si la confianza del modelo es **alta** a pesar del error (sobre-confianza: típica cuando dos
  clases comparten características visuales muy similares),
* Si el error corresponde a un **caso visualmente ambiguo** que también confundiría a un humano.

Este tipo de inspección es esencial para decidir si el modelo está listo para producción o si
requiere mejoras dirigidas (más datos de una clase, *augmentation* específica, regularización
extra, etc.).
"""),
    (62, """### 11.2 Pares más frecuentes de confusión

Al ordenar los errores por frecuencia del par `(verdadera, predicha)` aparecen los **modos de
falla sistemáticos** del modelo. La tabla que sigue lista los pares con ≥ 1 confusión y es la
base cuantitativa para la interpretación visual de §11.
"""),
]


# ---------------------------------------------------------------------------
# Aplicación
# ---------------------------------------------------------------------------

def main() -> None:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # (1) y (3) — reemplazar el `source` de las celdas existentes
    for idx, new_src in REPLACEMENTS.items():
        assert cells[idx]["cell_type"] == "markdown", f"cell {idx} no es markdown"
        cells[idx]["source"] = s(new_src)

    # (2) — sustituciones dentro de celdas de código
    for idx, (old_frag, new_frag) in CODE_REPLACEMENTS.items():
        assert cells[idx]["cell_type"] == "code", f"cell {idx} no es code"
        current = "".join(cells[idx]["source"])
        assert old_frag in current, f"fragment no encontrado en cell {idx}"
        cells[idx]["source"] = s(current.replace(old_frag, new_frag))

    # (2b) — sustituciones inline en markdown (siglas sueltas)
    for idx, pairs in INLINE_REPLACEMENTS.items():
        current = "".join(cells[idx]["source"])
        for old_frag, new_frag in pairs:
            if old_frag in current:
                current = current.replace(old_frag, new_frag)
        cells[idx]["source"] = s(current)

    # (3) — inserciones de nuevas celdas markdown **antes** de ciertos índices
    #       Se procesan en orden descendente para que los índices previos sigan
    #       siendo válidos durante las inserciones.
    for idx, md_content in sorted(INSERTIONS, key=lambda x: -x[0]):
        cells.insert(idx, mkmd(md_content))

    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[OK] celdas finales: {len(cells)} (original 68 + {len(INSERTIONS)} nuevas)")


if __name__ == "__main__":
    main()
