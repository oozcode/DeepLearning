"""
Transforma el notebook añadiendo explicaciones entre paréntesis
a cada concepto técnico en las celdas markdown y código.
"""
import json, re

INPUT  = "Entrega_1__CNN (2).ipynb.bak"
OUTPUT = "Entrega_1__CNN_explicado.ipynb"

# ── Diccionario de reemplazos para celdas markdown ───────────────────────────
# Clave: patrón regex  |  Valor: texto de reemplazo con explicación
# IMPORTANT: ordered from longest/most specific to shortest to avoid partial matches.
TERMS = [
    # Bibliotecas y frameworks
    (r'\bTensorFlow\b', 'TensorFlow (biblioteca de código abierto de Google para construir y entrenar redes neuronales)'),
    (r'\bKeras\b',      'Keras (API de alto nivel integrada en TensorFlow para definir redes neuronales de forma sencilla)'),
    (r'\bOpenCV\b',     'OpenCV (biblioteca de visión por computadora para leer, redimensionar y transformar imágenes)'),
    (r'\bopencv\b',     'opencv (biblioteca de visión por computadora para leer, redimensionar y transformar imágenes)'),
    (r'\bcv2\b',        'cv2 (módulo Python de OpenCV; se usa para leer y redimensionar imágenes)'),
    (r'\bsklearn\b',    'sklearn (Scikit-learn, biblioteca de Python para aprendizaje automático clásico y métricas)'),
    (r'\bpandas\b',     'pandas (biblioteca de Python para manipular tablas de datos en forma de DataFrames)'),
    (r'\bnumpy\b',      'numpy (biblioteca de Python para operaciones numéricas rápidas sobre arrays multidimensionales)'),
    (r'\bmatplotlib\b', 'matplotlib (biblioteca de Python para crear gráficos y visualizaciones)'),
    (r'\bImageDataGenerator\b', 'ImageDataGenerator (clase de Keras que aplica transformaciones aleatorias a imágenes durante el entrenamiento para aumentar la diversidad del dataset)'),

    # Arquitecturas y modelos
    (r'\bConvolutional Neural Networks?\b', 'Convolutional Neural Networks (Redes Neuronales Convolucionales; aprenden filtros locales que detectan bordes, texturas y formas en imágenes)'),
    (r'\bCNNs?\b', 'CNN (Red Neuronal Convolucional; aplica filtros deslizantes para detectar patrones espaciales en imágenes)'),
    (r'\bMLP\b',  'MLP (Perceptrón Multicapa; red neuronal de capas densas completamente conectadas sin estructura espacial)'),
    (r'\bPerceptrón Multicapa\b', 'Perceptrón Multicapa (red neuronal con varias capas de neuronas densas; cada neurona recibe todas las salidas de la capa anterior)'),
    (r'\bPerceptrón\b', 'Perceptrón (unidad básica de una red neuronal: calcula una suma ponderada de sus entradas, le suma un sesgo y aplica una función de activación)'),
    (r'\bperceptrón\b', 'perceptrón (unidad básica de una red neuronal: suma ponderada de entradas + sesgo + activación no lineal)'),
    (r'\bFully Connected\b', 'Fully Connected (capas densas donde cada neurona se conecta a todas las neuronas de la capa anterior)'),
    (r'\bMobileNetV2\b', 'MobileNetV2 (arquitectura CNN ligera y eficiente diseñada para dispositivos móviles, pre-entrenada en ImageNet)'),
    (r'\bEfficientNet[-_]?B0\b', 'EfficientNet-B0 (familia de CNN que escala anchura, profundidad y resolución de forma equilibrada; muy eficiente)'),
    (r'\bEfficientNet\b', 'EfficientNet (familia de CNN que escala anchura, profundidad y resolución de forma equilibrada)'),
    (r'\bFashion MNIST\b', 'Fashion MNIST (dataset de 70 000 imágenes de ropa en 10 categorías, resolución 28×28 píxeles; benchmark sencillo de clasificación)'),
    (r'\bImageNet\b', 'ImageNet (dataset masivo con 1,2 millones de imágenes en 1 000 categorías; estándar de referencia para pre-entrenamiento)'),
    (r'\bGoogle Colaboratory\b', 'Google Colaboratory (entorno gratuito en la nube de Google para ejecutar notebooks Jupyter con acceso a GPU/TPU)'),
    (r'\bColab\b', 'Colab (Google Colaboratory; plataforma en la nube que ofrece GPU gratuita para entrenar modelos)'),

    # Capas de la red
    (r'\bConv2D\b', 'Conv2D (capa convolucional 2D; aplica filtros de NxN que se deslizan sobre la imagen para detectar patrones locales)'),
    (r'\bMaxPooling2D\b', 'MaxPooling2D (capa de reducción; toma el valor máximo en cada ventana de NxN y reduce la resolución del mapa de características)'),
    (r'\bGlobalAveragePooling(?:2D)?\b', 'GlobalAveragePooling (capa que promedia espacialmente todo el mapa de características en un único valor por canal; reduce parámetros y overfitting)'),
    (r'\bFlatten\b', 'Flatten (capa que convierte el tensor 3D de la CNN en un vector 1D para alimentar capas densas)'),
    (r'\bDense\b',   'Dense (capa completamente conectada; cada neurona recibe todas las salidas de la capa anterior)'),
    (r'\bDropout\b', 'Dropout (técnica de regularización que apaga aleatoriamente un porcentaje de neuronas durante el entrenamiento para evitar que la red memorice el dataset)'),
    (r'\bBatchNorm(?:alization)?\b', 'BatchNormalization (normaliza las activaciones de cada mini-batch para estabilizar el entrenamiento y actuar como regularizador implícito)'),
    (r'\bBatch Normalization\b', 'Batch Normalization (normaliza las activaciones de cada mini-batch; acelera la convergencia y reduce el internal covariate shift)'),
    (r'\bBN\b', 'BN (Batch Normalization; normalización por batch que estabiliza el entrenamiento)'),

    # Funciones de activación
    (r'\bReLU\b',    'ReLU (Rectified Linear Unit; f(x)=max(0,x); no se satura en el lado positivo y produce gradientes sanos)'),
    (r'\btanh\b',    'tanh (tangente hiperbólica; salida en [-1, 1]; se satura en los extremos y puede causar vanishing gradient)'),
    (r'\bELU\b',     'ELU (Exponential Linear Unit; suaviza la parte negativa de ReLU evitando neuronas permanentemente inactivas)'),
    (r'\bSigmoid\b', 'Sigmoid (función logística; salida en [0, 1]; se satura en ambos extremos produciendo gradientes muy pequeños)'),
    (r'\bsigmoid\b', 'sigmoid (función logística; salida en [0, 1]; históricamente usada pero desaconsejada en capas ocultas por vanishing gradient)'),
    (r'\bSoftmax\b', 'Softmax (función de activación que convierte un vector de valores reales en una distribución de probabilidad que suma exactamente 1)'),
    (r'\bsoftmax\b', 'softmax (función de la capa de salida que convierte los logits en probabilidades normalizadas para clasificación multiclase)'),
    (r'\bactivación\b', 'activación (función no lineal aplicada a la suma ponderada de entradas de una neurona; sin ella todas las capas serían equivalentes a una sola capa lineal)'),
    (r'\bfunción de activación\b', 'función de activación (función no lineal aplicada a la salida de cada neurona; le da a la red capacidad de aprender relaciones complejas)'),
    (r'\bfunciones de activación\b', 'funciones de activación (funciones no lineales que determinan la salida de cada neurona; ejemplos: ReLU, tanh, sigmoid, softmax)'),
    (r'\bdead ReLU\b', 'dead ReLU (neuronas que siempre producen 0 porque su entrada es siempre negativa; no aprenden nada)'),

    # Optimizadores
    (r'\bAdam\b',    'Adam (optimizador adaptativo que combina Momentum y RMSProp; ajusta la tasa de aprendizaje por parámetro automáticamente)'),
    (r'\bSGD\b',     'SGD (Stochastic Gradient Descent; Descenso de Gradiente Estocástico; actualiza los pesos usando el gradiente calculado sobre un mini-batch)'),
    (r'\bRMSProp\b', 'RMSProp (optimizador que divide el gradiente por la raíz del promedio de cuadrados recientes, normalizando la tasa de aprendizaje por parámetro)'),
    (r'\bMomentum\b', 'Momentum (técnica que acumula la inercia del gradiente de pasos anteriores para reducir oscilaciones y cruzar mesetas más rápido)'),
    (r'\bNesterov\b', 'Nesterov (variante de Momentum que evalúa el gradiente en el punto proyectado, anticipando el movimiento; converge algo más rápido)'),
    (r'\boptimizador\b', 'optimizador (algoritmo que actualiza los pesos de la red usando los gradientes calculados por backpropagation)'),
    (r'\boptimizadores\b', 'optimizadores (algoritmos de actualización de pesos: SGD, Momentum, RMSProp, Adam, etc.)'),

    # Funciones de pérdida
    (r'\bcategorical_crossentropy\b', 'categorical_crossentropy (entropía cruzada categórica; mide cuánto difiere la distribución predicha de la etiqueta one-hot real; estándar para clasificación multiclase)'),
    (r'\bcross[-_]entropy\b', 'cross-entropy (entropía cruzada; función de pérdida que penaliza fuertemente las predicciones confiadas y erróneas)'),
    (r'\bKL[-_]?[Dd]ivergence\b', 'KL-Divergence (divergencia de Kullback-Leibler; mide la diferencia entre dos distribuciones de probabilidad; para one-hot es equivalente a cross-entropy salvo una constante)'),
    (r'\blabel[_ ]smoothing\b', 'label smoothing (suavizado de etiquetas; reemplaza los targets 1/0 por valores como 0.9/0.005 para evitar que la red sea demasiado confiada y mejore la calibración)'),
    (r'\bpérdida\b',    'pérdida (loss; función que cuantifica el error entre la predicción del modelo y la etiqueta real; el entrenamiento minimiza esta función)'),
    (r'\bfunción de error\b', 'función de error (loss function; mide la diferencia entre la predicción y el valor real; el gradiente de esta función guía el aprendizaje)'),
    (r'\bfunciones de error\b', 'funciones de error (loss functions; ejemplos: categorical_crossentropy, MSE, KL-divergence)'),
    (r'\blogits\b', 'logits (valores numéricos sin normalizar que produce la capa de salida antes de aplicar softmax)'),

    # Conceptos de entrenamiento
    (r'\bBackpropagation\b', 'Backpropagation (retropropagación del error; algoritmo que calcula los gradientes de la pérdida respecto a cada peso aplicando la regla de la cadena hacia atrás)'),
    (r'\bbackpropagation\b', 'backpropagation (retropropagación; calcula cuánto debe cambiar cada peso aplicando la regla de la cadena desde la salida hasta la entrada)'),
    (r'\bregla de la cadena\b', 'regla de la cadena (chain rule; fórmula del cálculo que permite derivar funciones compuestas; base matemática de backpropagation)'),
    (r'\bgradiente\b',   'gradiente (derivada parcial de la función de pérdida respecto a cada peso; indica la dirección y magnitud del cambio necesario para reducir el error)'),
    (r'\bgradientes\b',  'gradientes (derivadas parciales de la pérdida respecto a los pesos; usados por el optimizador para actualizar la red)'),
    (r'\bGradient Descent\b', 'Gradient Descent (Descenso de Gradiente; método iterativo que actualiza los pesos en la dirección opuesta al gradiente de la pérdida)'),
    (r'\bvanishing gradient\b', 'vanishing gradient (gradiente desvanecido; los gradientes se vuelven tan pequeños al propagarse hacia atrás que las primeras capas casi no aprenden)'),
    (r'\bexploding gradient\b', 'exploding gradient (gradiente explosivo; los gradientes crecen exponencialmente y hacen que los pesos se disparen)'),
    (r'\bVanishing/Exploding Gradient\b', 'Vanishing/Exploding Gradient (problemas de gradientes que se hacen extremadamente pequeños o grandes al propagarse por redes profundas)'),
    (r'\bHe initialization\b', 'He initialization (inicialización de pesos calibrada para capas ReLU; mantiene la varianza de las activaciones estable a lo largo de la red)'),
    (r'\bXavier\b', 'Xavier (también llamada Glorot; inicialización de pesos que balancea la varianza entre capas para evitar gradientes muy grandes o pequeños)'),
    (r'\bglorot_uniform\b', 'glorot_uniform (distribución uniforme de Xavier; inicialización por defecto en Keras para capas Dense; equilibra la varianza de activaciones y gradientes)'),
    (r'\binternal covariate shift\b', 'internal covariate shift (cambio en la distribución de las activaciones de una capa durante el entrenamiento a medida que cambian los pesos de capas anteriores; Batch Normalization lo mitiga)'),
    (r'\bépocas?\b', 'época (epoch; una pasada completa sobre todo el dataset de entrenamiento; el modelo actualiza sus pesos múltiples veces por época)'),
    (r'\bepochs?\b', 'epoch (época; una pasada completa sobre todo el dataset de entrenamiento)'),
    (r'\bbatch size\b', 'batch size (tamaño de mini-batch; número de muestras procesadas juntas antes de actualizar los pesos; afecta velocidad y calidad del entrenamiento)'),
    (r'\bmini-batch\b', 'mini-batch (subconjunto del dataset procesado en cada paso; balance entre la estabilidad de gradientes completos y la velocidad del gradiente estocástico)'),
    (r'\blearning rate\b', 'learning rate (tasa de aprendizaje; controla cuánto se desplazan los pesos en cada actualización; demasiado alto causa inestabilidad, demasiado bajo convergencia lenta)'),
    (r'\btasa de aprendizaje\b', 'tasa de aprendizaje (learning rate; parámetro que controla el tamaño del paso en cada actualización de los pesos)'),
    (r'\btasa adaptativa\b', 'tasa adaptativa (en optimizadores como Adam, cada parámetro tiene su propia tasa de aprendizaje que se ajusta automáticamente)'),
    (r'\bhiperparámetro\b',  'hiperparámetro (valor que se configura antes del entrenamiento y no se aprende automáticamente: lr, batch_size, dropout_rate, número de capas, etc.)'),
    (r'\bhiperparámetros\b', 'hiperparámetros (valores configurados antes de entrenar: learning rate, batch size, dropout, número de filtros, etc.)'),
    (r'\bpesos\b', 'pesos (parámetros aprendibles de la red neuronal, actualizados en cada paso de entrenamiento mediante backpropagation)'),
    (r'\bparámetros\b', 'parámetros (pesos y sesgos aprendibles de la red; se ajustan durante el entrenamiento para minimizar la función de pérdida)'),

    # Regularización y generalización
    (r'\bregularización\b',  'regularización (conjunto de técnicas para reducir el overfitting y mejorar la generalización: Dropout, BatchNorm, weight decay, data augmentation, etc.)'),
    (r'\boverfitting\b',     'overfitting (sobreajuste; cuando el modelo memoriza el conjunto de entrenamiento pero no generaliza bien a datos nuevos; gap grande entre train y val)'),
    (r'\bsobreajusta\b',     'sobreajusta (overfitting; el modelo aprende de memoria el train pero falla en datos nuevos)'),
    (r'\bsobreajustar\b',    'sobreajustar (overfitting; aprender demasiado bien el train perdiendo capacidad de generalizar)'),
    (r'\bunderfitting\b',    'underfitting (subajuste; el modelo no logra aprender ni los patrones del training set; accuracy baja en train y val)'),
    (r'\bgeneralización\b',  'generalización (capacidad del modelo de funcionar bien en datos nuevos no vistos durante el entrenamiento)'),
    (r'\bgeneralizar\b',     'generalizar (funcionar bien en datos nuevos, no solo en los del entrenamiento)'),
    (r'\bensemble\b',        'ensemble (técnica de combinar predicciones de varios modelos para mejorar la precisión y robustez; reduce la varianza)'),
    (r'\btemperature scaling\b', 'temperature scaling (técnica post-hoc que divide los logits por una temperatura aprendida para calibrar mejor las probabilidades de salida)'),
    (r'\bcalibración\b',     'calibración (cuán bien reflejan las probabilidades del modelo la verdadera frecuencia de aciertos; un modelo bien calibrado que dice 0.9 debería acertar el 90 % de las veces)'),

    # Data augmentation
    (r'\bData Augmentation\b', 'Data Augmentation (aumento de datos; técnica que genera variaciones artificiales de las imágenes de entrenamiento —rotaciones, zooms, flips— para obligar a la red a aprender rasgos invariantes)'),
    (r'\bdata augmentation\b', 'data augmentation (aumento de datos; aplica transformaciones aleatorias a las imágenes de train para multiplicar la diversidad del dataset y reducir overfitting)'),
    (r'\baugmentation\b',     'augmentation (aumento de datos; transformaciones aleatorias aplicadas a cada imagen durante el entrenamiento para que la red vea variaciones de cada muestra)'),
    (r'\binvariantes a la pose\b', 'invariantes a la pose (que no dependen de la posición o ángulo del personaje en la imagen)'),
    (r'\binvarianc(?:ia|e) (?:espacial|por traslación|a (?:la )?pose|a rotación)\b', 'invariancia espacial (propiedad de detectar un patrón independientemente de su posición, escala u orientación en la imagen)'),

    # Métricas
    (r'\baccuracy\b',  'accuracy (exactitud; porcentaje de predicciones correctas sobre el total de muestras)'),
    (r'\bexactitud\b', 'exactitud (accuracy; número de predicciones correctas dividido entre el total; útil pero engañosa con clases desbalanceadas)'),
    (r'\bprecision\b', 'precision (precisión; de todas las predicciones hechas como clase X, cuántas eran realmente clase X; TP / (TP+FP))'),
    (r'\bprecisión\b', 'precisión (precision; mide qué tan exactas son las predicciones positivas del modelo)'),
    (r'\brecall\b',    'recall (exhaustividad/sensibilidad; de todas las muestras reales de clase X, cuántas detectó el modelo; TP / (TP+FN))'),
    (r'\bF1[-_]?score\b', 'F1-score (media armónica de precision y recall; penaliza los modelos que sacrifican mucho una de las dos métricas; ideal con clases desbalanceadas)'),
    (r'\bF1\b',        'F1 (media armónica de precision y recall; balancea falsos positivos y falsos negativos)'),
    (r'\bmatriz de confusión\b', 'matriz de confusión (tabla cuadrada NxN que muestra cuántas muestras de cada clase real fueron predichas como cada clase; la diagonal son los aciertos)'),
    (r'\bconfusion matrix\b', 'confusion matrix (matriz de confusión; visualiza qué pares de clases se confunden entre sí)'),
    (r'\bsupport\b',   'support (número de muestras reales de cada clase en el conjunto de evaluación)'),
    (r'\btrue positive\b', 'true positive (verdadero positivo; la muestra es de clase X y el modelo predijo clase X correctamente)'),
    (r'\bfalsos positivos?\b', 'falsos positivos (FP; el modelo predijo clase X pero la muestra era de otra clase)'),
    (r'\bfalsos negativos?\b', 'falsos negativos (FN; la muestra era de clase X pero el modelo predijo otra clase)'),
    (r'\bmacro\b',     'macro (promedio que da el mismo peso a cada clase, independientemente de cuántas muestras tenga; sensible a clases con pocos ejemplos)'),
    (r'\bweighted\b',  'weighted (promedio ponderado por el número de muestras de cada clase; favorece las clases con más datos)'),

    # Datos y splits
    (r'\bdataset\b',   'dataset (conjunto de datos etiquetados usado para entrenar o evaluar el modelo)'),
    (r'\btraining set\b', 'training set (conjunto de entrenamiento; las muestras usadas para ajustar los pesos de la red)'),
    (r'\bvalidation set\b', 'validation set (conjunto de validación; muestras que el modelo no ve durante el entrenamiento, usadas para monitorear el overfitting y ajustar hiperparámetros)'),
    (r'\btest set\b',  'test set (conjunto de test; muestras reservadas hasta el final para evaluar el rendimiento real del modelo en datos nuevos)'),
    (r'\btrain(?:ing)?\b', 'training (entrenamiento; proceso de ajustar los pesos del modelo minimizando la función de pérdida sobre el dataset de entrenamiento)'),
    (r'\bvalidation\b', 'validation (validación; evaluación del modelo durante el entrenamiento sobre un subconjunto separado, para detectar overfitting)'),
    (r'\bEDA\b', 'EDA (Análisis Exploratorio de Datos; examinar estadísticas, distribuciones y ejemplos del dataset antes de construir cualquier modelo)'),
    (r'\bAnálisis Exploratorio de los Datos\b', 'Análisis Exploratorio de los Datos (EDA; inspección inicial del dataset para entender distribuciones, desbalanceos, valores atípicos y problemas de calidad)'),
    (r'\bnormalización\b', 'normalización (escalar los valores de píxeles de [0, 255] a [0, 1] para que todas las entradas tengan la misma escala y la red converja más rápido)'),
    (r'\bnormalizadas\b',  'normalizadas (con píxeles escalados a rango [0, 1] dividiendo entre 255)'),
    (r'\bone-hot encoding\b', 'one-hot encoding (codificación; representa cada etiqueta como un vector binario, por ejemplo clase 3 de 5 se convierte en [0, 0, 0, 1, 0])'),
    (r'\bone-hot\b',   'one-hot (representación de etiquetas como vector binario donde solo la clase correcta tiene valor 1 y el resto 0)'),
    (r'\bestratificación\b', 'estratificación (técnica de partición que mantiene la misma proporción de clases en train y validación para evitar que un split tenga demasiado de una clase)'),
    (r'\bestratificad[oa]\b', 'estratificada (partición que preserva la distribución de clases del dataset original en cada subconjunto)'),
    (r'\bclass weights\b', 'class weights (pesos de clase; valores inversos a la frecuencia de cada clase que se pasan al optimizador para que preste más atención a las clases minoritarias)'),
    (r'\bdesbalanceado\b', 'desbalanceado (dataset donde algunas clases tienen muchas más muestras que otras; puede hacer que el modelo ignore las clases minoritarias)'),
    (r'\bdesbalanceo\b',   'desbalanceo (diferencia grande en el número de muestras entre clases; Homer tiene 2246 imágenes mientras Nelson solo 358)'),
    (r'\bdesbalance\b',    'desbalance (situación en que las clases no están igualmente representadas en el dataset)'),
    (r'\bpartición\b',  'partición (división del dataset en subconjuntos: training, validation y test para evaluar el modelo correctamente)'),
    (r'\bsplit\b',      'split (partición; división del dataset en train/validation/test)'),
    (r'\bsplits\b',     'splits (particiones; divisiones del dataset en subconjuntos)'),
    (r'\bsobremuestreo\b', 'sobremuestreo (oversampling; duplicar o generar ejemplos sintéticos de las clases minoritarias para equilibrar el dataset)'),

    # Imagen y procesamiento
    (r'\bRGB\b', 'RGB (Red, Green, Blue; modelo de color con 3 canales que representa la intensidad de rojo, verde y azul en cada píxel)'),
    (r'\bBGR\b', 'BGR (Blue, Green, Red; orden de canales que usa OpenCV al leer imágenes, invertido respecto al estándar RGB; hay que reordenar antes de mostrar con matplotlib)'),
    (r'\bcanales?\b', 'canal (cada uno de los 3 planos de color de una imagen RGB/BGR; la CNN procesa los 3 canales juntos)'),
    (r'\bresize\b', 'resize (redimensionado; cambiar el tamaño de la imagen a las dimensiones fijas requeridas por la red, en este caso 64×64 píxeles)'),
    (r'\bpíxeles?\b', 'píxel (punto más pequeño de una imagen; tiene un valor de intensidad por canal, de 0 a 255 en uint8)'),
    (r'\bresolution\b', 'resolution (resolución; número de píxeles en ancho × alto de una imagen)'),
    (r'\bmapa(?:s)? de características\b', 'mapa de características (feature map; salida de una capa convolucional; cada canal del tensor activa zonas donde el filtro detectó un patrón)'),
    (r'\bfiltros?\b', 'filtro (kernel convolucional; pequeña matriz de pesos que se desliza sobre la imagen detectando un patrón específico como bordes, colores o texturas)'),

    # Transfer learning y técnicas avanzadas
    (r'\btransfer learning\b', 'transfer learning (aprendizaje por transferencia; reutilizar una CNN pre-entrenada en un gran dataset como punto de partida, adaptando solo las capas finales al nuevo problema)'),
    (r'\bwarm-up\b', 'warm-up (calentamiento del learning rate; empezar con una tasa muy pequeña las primeras épocas y aumentarla gradualmente para que BatchNorm se estabilice antes de dar pasos grandes)'),
    (r'\bk-fold\b', 'k-fold (validación cruzada de k iteraciones; divide el dataset en k partes y rota cuál actúa como validación; da una estimación más robusta del error)'),
    (r'\bfocal.loss\b', 'focal loss (función de pérdida que asigna más peso a los ejemplos difíciles y menos a los fáciles; especialmente útil con clases muy desbalanceadas)'),
    (r'\bablation\b', 'ablation (estudio de ablación; experimento que desactiva o elimina un componente a la vez para medir su contribución individual al rendimiento)'),

    # Callbacks
    (r'\bEarlyStopping\b', 'EarlyStopping (callback que detiene el entrenamiento automáticamente cuando la métrica de validación deja de mejorar durante un número de épocas, restaurando los mejores pesos)'),
    (r'\bReduceLROnPlateau\b', 'ReduceLROnPlateau (callback que reduce el learning rate por un factor cuando la pérdida de validación se estanca en una meseta, permitiendo un ajuste fino más preciso)'),
    (r'\bModelCheckpoint\b', 'ModelCheckpoint (callback que guarda automáticamente el mejor modelo observado durante el entrenamiento)'),
    (r'\bcallback\b',  'callback (función que Keras llama automáticamente al final de cada época o batch para ejecutar acciones: reducir lr, parar pronto, guardar el modelo, etc.)'),
    (r'\bcallbacks\b', 'callbacks (funciones automáticas que Keras ejecuta durante el entrenamiento: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, etc.)'),
    (r'\brestore_best_weights\b', 'restore_best_weights (parámetro de EarlyStopping que hace que al terminar se carguen los pesos del mejor punto observado, no los del último paso)'),

    # Conceptos estadísticos y matemáticos
    (r'\bvarianza\b', 'varianza (medida estadística de cuánto se dispersan los valores alrededor de la media; alta varianza en las predicciones indica inestabilidad del modelo)'),
    (r'\bsesgo\b', 'sesgo (bias; en redes neuronales, término constante sumado a la combinación lineal de entradas; en estadística, error sistemático del modelo)'),
    (r'\bsesgos\b', 'sesgos (biases; constantes aprendibles sumadas a la combinación lineal de entradas en cada neurona)'),
    (r'\bconvergencia\b', 'convergencia (proceso por el cual la función de pérdida disminuye y los pesos se estabilizan durante el entrenamiento)'),
    (r'\bmeseta\b', 'meseta (plateau; zona donde la función de pérdida apenas varía durante varias épocas; señal para reducir el learning rate)'),
    (r'\bautodiff\b', 'autodiff (diferenciación automática; mecanismo de TensorFlow que calcula gradientes exactos de forma automática sin necesidad de derivar manualmente)'),
    (r'\bdistribución de probabilidad\b', 'distribución de probabilidad (función que asigna probabilidades a cada clase posible; la salida softmax es una distribución de probabilidad)'),
    (r'\bmedia armónica\b', 'media armónica (tipo de promedio que penaliza fuertemente los valores extremos; F1 = 2·P·R / (P+R); mejor que la media aritmética cuando P y R difieren mucho)'),
    (r'\blog-verosimilitud\b', 'log-verosimilitud (log-likelihood; función a maximizar en el entrenamiento; maximizar la log-verosimilitud de los datos es equivalente a minimizar la cross-entropy)'),

    # Términos de arquitectura CNN
    (r'\bbloques? [Cc]onv\b', 'bloque Conv (unidad repetida de la CNN compuesta por Conv2D + activación + MaxPooling, que extrae rasgos de resolución decreciente)'),
    (r'\bprofundidad\b', 'profundidad (número de capas de la red neuronal; más profundidad permite aprender abstracciones más complejas pero aumenta el riesgo de vanishing gradient)'),
    (r'\bextractor de rasgos\b', 'extractor de rasgos (feature extractor; las capas convolucionales aprenden a detectar automáticamente bordes, texturas y partes del objeto)'),
    (r'\bextract(?:or|ores) de características\b', 'extractor de características (parte de la CNN que aprende representaciones automáticas de las imágenes, sin necesidad de ingeniería manual de features)'),
    (r'\btensor\b', 'tensor (generalización de matrices a múltiples dimensiones; una imagen es un tensor 3D: alto × ancho × canales)'),
    (r'\bRGB\b',  'RGB (Red, Green, Blue; modelo estándar de color con 3 canales)'),
    (r'\bkernel\b', 'kernel (filtro convolucional; pequeña matriz de pesos que se desliza sobre la imagen para extraer un patrón local)'),
    (r'\bfeature map\b', 'feature map (mapa de características; salida de una capa convolucional que muestra dónde activó un filtro en la imagen)'),
    (r'\bstride\b', 'stride (paso; número de píxeles que se desplaza el filtro en cada posición; stride=1 genera un mapa del mismo tamaño, stride=2 lo reduce a la mitad)'),
    (r'\bpadding\b', 'padding (relleno de ceros en los bordes de la imagen para que el filtro pueda aplicarse en las esquinas y la salida tenga las mismas dimensiones)'),
]

# ── Función de transformación para markdown (una sola pasada con placeholders) ─
def transform_markdown(text):
    """
    Reemplaza cada término por su explicación en una sola pasada usando
    placeholders para evitar que el texto de reemplazo sea re-procesado.
    """
    placeholders = {}   # ph_id -> texto final
    counter = [0]

    def make_placeholder(replacement):
        key = f"\x00PH{counter[0]}\x00"
        placeholders[key] = replacement
        counter[0] += 1
        return key

    # Primera pasada: reemplaza cada patrón por un placeholder
    for pattern, replacement in TERMS:
        full_pattern = pattern + r'(?!\s*\()'
        text = re.sub(full_pattern,
                      lambda m, r=replacement: make_placeholder(r),
                      text)

    # Segunda pasada: sustituye los placeholders por el texto real
    for key, value in placeholders.items():
        text = text.replace(key, value)

    return text

# ── Comentarios explicativos para celdas de código ───────────────────────────
# Diccionario: patrón en línea de código → comentario que se añade al final
CODE_COMMENTS = {
    r'^\s*import os\b':           '  # os: módulo para interactuar con el sistema de archivos y rutas del sistema operativo',
    r'^\s*import sys\b':          '  # sys: módulo para acceder al intérprete Python y sus parámetros (ej: sys.modules)',
    r'^\s*import glob\b':         '  # glob: permite buscar archivos con patrones tipo *.jpg en el sistema de archivos',
    r'^\s*import cv2\b':          '  # cv2: módulo OpenCV para leer, redimensionar y transformar imágenes',
    r'^\s*import numpy':          '  # numpy (np): biblioteca de cálculo numérico con arrays N-dimensionales',
    r'^\s*import pandas':         '  # pandas (pd): biblioteca para manipular tablas de datos (DataFrames)',
    r'^\s*import matplotlib':     '  # matplotlib: biblioteca de visualización; pyplot permite crear gráficos',
    r'^\s*import collections\b':  '  # collections: contiene Counter (contador de frecuencias) y otras estructuras',
    r'^\s*import tensorflow':     '  # TensorFlow (tf): biblioteca de deep learning de Google; motor de cómputo',
    r'^\s*import keras\b':        '  # Keras: API de alto nivel integrada en TensorFlow para construir modelos',
    r'.*Sequential\b':            '  # Sequential: modelo lineal de Keras donde las capas se apilan una tras otra',
    r'.*Dense\(':                 '  # Dense: capa completamente conectada; cada neurona recibe todas las entradas anteriores',
    r'.*Conv2D\(':                '  # Conv2D: capa convolucional 2D; aplica filtros NxN que detectan patrones locales',
    r'.*MaxPooling2D\(':          '  # MaxPooling2D: reduce la resolución tomando el valor máximo en cada ventana NxN',
    r'.*GlobalAveragePooling':    '  # GlobalAveragePooling: promedia todo el mapa de características a un solo valor por canal',
    r'.*Flatten\(':               '  # Flatten: convierte el tensor 3D en vector 1D para alimentar capas densas',
    r'.*Dropout\(':               '  # Dropout: apaga aleatoriamente neuronas durante train para reducir overfitting',
    r'.*BatchNormalization\(':    '  # BatchNormalization: normaliza activaciones por batch para estabilizar el entrenamiento',
    r'.*Adam\(':                  '  # Adam: optimizador adaptativo (Momentum + RMSProp); tasa de aprendizaje por parámetro',
    r'.*SGD\(':                   '  # SGD: Descenso de Gradiente Estocástico; actualiza pesos con el gradiente de un mini-batch',
    r'.*EarlyStopping\(':         '  # EarlyStopping: para el entrenamiento si val_loss no mejora; evita overfitting',
    r'.*ReduceLROnPlateau\(':     '  # ReduceLROnPlateau: reduce el lr cuando la pérdida se estanca en una meseta',
    r'.*ModelCheckpoint\(':       '  # ModelCheckpoint: guarda el mejor modelo durante el entrenamiento',
    r'.*activation=.relu.':       '  # relu: f(x)=max(0,x); no saturante en positivos; gradientes sanos',
    r'.*activation=.softmax.':    '  # softmax: convierte logits en distribución de probabilidad (suma 1); para la capa de salida',
    r'.*loss=.categorical_crossentropy.': '  # categorical_crossentropy: pérdida para multiclase con etiquetas one-hot',
    r'.*confusion_matrix\(':      '  # confusion_matrix: tabla NxN que muestra cuántas veces cada clase real fue predicha como cada clase',
    r'.*classification_report\(': '  # classification_report: calcula precision, recall y F1 por clase',
    r'.*train_test_split\(':      '  # train_test_split: divide el dataset en subconjuntos de entrenamiento y validación/test',
    r'.*ImageDataGenerator\(':    '  # ImageDataGenerator: genera mini-batches con transformaciones aleatorias para data augmentation',
    r'.*cv2\.resize\(':           '  # cv2.resize: redimensiona la imagen al tamaño fijo requerido por la red (IMG_SIZE x IMG_SIZE)',
    r'.*cv2\.imread\(':           '  # cv2.imread: lee una imagen del disco y la carga como array numpy en formato BGR',
    r'.*/ 255\.':                 '  # /255: normalización; convierte píxeles de [0,255] a [0,1] para mejor convergencia',
    r'.*astype.*float32':         '  # astype float32: convierte a punto flotante de 32 bits; necesario para operaciones de la GPU',
    r'.*to_categorical\(':        '  # to_categorical: convierte etiquetas enteras a one-hot encoding (ej: 3 → [0,0,0,1,0,...])',
    r'.*np\.random\.permutation': '  # permutation: genera una permutación aleatoria de índices para barajar los datos',
    r'.*model\.fit\(':            '  # model.fit: entrena el modelo; propaga hacia adelante, calcula pérdida y aplica backpropagation',
    r'.*model\.compile\(':        '  # model.compile: configura el modelo con optimizador, función de pérdida y métricas de evaluación',
    r'.*model\.predict\(':        '  # model.predict: genera predicciones (probabilidades softmax) para nuevas muestras',
    r'.*model\.evaluate\(':       '  # model.evaluate: calcula la pérdida y métricas sobre un conjunto de datos',
    r'.*rotation_range=':         '  # rotation_range: ángulo máximo (en grados) de rotación aleatoria aplicada a cada imagen',
    r'.*horizontal_flip=':        '  # horizontal_flip: volteo horizontal aleatorio; útil para personajes que pueden aparecer espejados',
    r'.*zoom_range=':             '  # zoom_range: rango de zoom aleatorio aplicado a la imagen para simular diferentes distancias',
    r'.*SEED\s*=':                '  # SEED: semilla fija para el generador de números aleatorios; garantiza reproducibilidad',
    r'.*np\.random\.seed':        '  # np.random.seed: fija la semilla de numpy para que los resultados sean reproducibles',
    r'.*tf\.random\.set_seed':    '  # tf.random.set_seed: fija la semilla de TensorFlow para reproducibilidad en la GPU',
    r'.*IMG_SIZE\s*=':            '  # IMG_SIZE: tamaño fijo al que se redimensionan todas las imágenes (64×64 píxeles)',
    r'.*MAP_CHARACTERS\s*=':      '  # MAP_CHARACTERS: diccionario que mapea índice entero → nombre de personaje',
    r'.*class_weight\b':          '  # class_weight: pesos inversamente proporcionales a la frecuencia de cada clase; compensa el desbalanceo',
    r'.*argmax\(':                '  # argmax: devuelve el índice de la clase con mayor probabilidad (la predicción del modelo)',
    r'.*plt\.subplots\(':         '  # plt.subplots: crea una figura con múltiples ejes para mostrar varios gráficos juntos',
    r'.*plt\.bar\(':              '  # plt.bar: gráfico de barras; aquí muestra la distribución de clases en el dataset',
    r'.*plt\.show\(':             '  # plt.show: renderiza y muestra la figura en pantalla',
}


def add_code_comments(source_lines):
    """Añade comentarios explicativos al final de líneas de código relevantes."""
    result = []
    for line in source_lines:
        stripped = line.rstrip('\n')
        matched = False
        for pattern, comment in CODE_COMMENTS.items():
            if re.search(pattern, stripped):
                # Solo añade si no hay ya un comentario en la línea
                if '#' not in stripped:
                    stripped = stripped + comment
                    matched = True
                    break
        result.append(stripped + ('\n' if line.endswith('\n') else ''))
    return result


# ── Procesamiento principal ──────────────────────────────────────────────────
with open(INPUT, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    src = cell['source']
    if isinstance(src, list):
        text = ''.join(src)
    else:
        text = src

    if cell['cell_type'] == 'markdown':
        text = transform_markdown(text)
        cell['source'] = [line + ('\n' if not line.endswith('\n') else '')
                          for line in text.splitlines()]
        # Corrige última línea (no debe terminar en \n extra)
        if cell['source']:
            cell['source'][-1] = cell['source'][-1].rstrip('\n')

    elif cell['cell_type'] == 'code':
        lines = text.splitlines(keepends=True)
        lines = add_code_comments(lines)
        cell['source'] = lines
        if cell['source']:
            cell['source'][-1] = cell['source'][-1].rstrip('\n')

with open(OUTPUT, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Notebook guardado en: {OUTPUT}")
