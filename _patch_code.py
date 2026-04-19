import json, io

PATH = r'c:/Users/anton/Desktop/DeepLearning/Entrega_1__CNN.ipynb'

with io.open(PATH, 'r', encoding='utf-8') as f:
    nb = json.load(f)

def set_cell(idx, src):
    nb['cells'][idx]['source'] = src.splitlines(keepends=True)
    # limpiar outputs para que el reviewer sepa que hay que re-ejecutar
    if nb['cells'][idx]['cell_type'] == 'code':
        nb['cells'][idx]['outputs'] = []
        nb['cells'][idx]['execution_count'] = None

# ------------------------------------------------------------------
# CELL 3 -> añadir LearningRateScheduler al import de callbacks
# ------------------------------------------------------------------
cell3 = ''.join(nb['cells'][3]['source'])
cell3 = cell3.replace(
    "from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint",
    "from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,\n                                        ModelCheckpoint, LearningRateScheduler)"
)
nb['cells'][3]['source'] = cell3.splitlines(keepends=True)

# ------------------------------------------------------------------
# CELL 15 -> añadir helper _conv_block al final de las utilidades
# ------------------------------------------------------------------
cell15_new = '''# Utilidades para reutilizar en todos los experimentos
RESULTS = []  # acumulador global de experimentos

def plot_history(history, title=""):
    """Grafica curvas de accuracy y loss de un history de Keras."""
    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(h['accuracy'],     label='train')
    axes[0].plot(h['val_accuracy'], label='val')
    axes[0].set_title(f"Accuracy - {title}");  axes[0].set_xlabel('epoch'); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(h['loss'],     label='train')
    axes[1].plot(h['val_loss'], label='val')
    axes[1].set_title(f"Loss - {title}");      axes[1].set_xlabel('epoch'); axes[1].legend(); axes[1].grid(alpha=.3)
    plt.tight_layout(); plt.show()


def evaluate_on_test(model, name, history=None, save=True):
    """Evalúa un modelo en el test set y devuelve/guarda las métricas clave."""
    y_pred_prob = model.predict(X_t_norm, verbose=0)
    y_pred      = y_pred_prob.argmax(axis=1)
    y_true      = y_t_cat.argmax(axis=1)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    val_acc = max(history.history['val_accuracy']) if history is not None else None
    row = {
        'Modelo'   : name,
        'Val acc'  : round(val_acc, 4) if val_acc is not None else None,
        'Test acc' : round(acc, 4),
        'Precision': round(prec, 4),
        'Recall'   : round(rec, 4),
        'F1-score' : round(f1, 4),
        '# Params' : model.count_params(),
    }
    if save:
        RESULTS.append(row)
    print(f"[{name}] Test acc={acc:.4f} | Prec={prec:.4f} | Recall={rec:.4f} | F1={f1:.4f}")
    return row, y_pred, y_pred_prob


# ------------------------------------------------------------------
# Helper de construcción de bloques convolucionales. Evita duplicar
# la misma estructura Conv-(BN)-Activation-Pool-(Dropout) en cada
# variante de CNN. Las arquitecturas de `build_cnn_basic` y
# `build_cnn_regularized` son exactamente equivalentes a las
# versiones expandidas previas (mismo orden de capas, mismos params).
# ------------------------------------------------------------------
def conv_block(filters, activation='relu', use_bn=False,
               n_convs=1, pool=True, dropout=0.0, input_shape=None):
    """Devuelve una lista de capas: n_convs × Conv2D [+ BN] + (MaxPool) + (Dropout)."""
    block = []
    for i in range(n_convs):
        kwargs = dict(filters=filters, kernel_size=(3, 3), padding='same')
        if use_bn:
            # Con BN ponemos la activación después de la normalización
            if i == 0 and input_shape is not None:
                block.append(Conv2D(**kwargs, input_shape=input_shape))
            else:
                block.append(Conv2D(**kwargs))
            block.append(BatchNormalization())
            block.append(Activation(activation))
        else:
            if i == 0 and input_shape is not None:
                block.append(Conv2D(**kwargs, activation=activation, input_shape=input_shape))
            else:
                block.append(Conv2D(**kwargs, activation=activation))
    if pool:
        block.append(MaxPooling2D((2, 2)))
    if dropout > 0:
        block.append(Dropout(dropout))
    return block
'''
set_cell(15, cell15_new)

# ------------------------------------------------------------------
# CELL 19 -> build_cnn_basic usando conv_block
# ------------------------------------------------------------------
cell19_new = '''def build_cnn_basic(activation='relu'):
    """CNN base sin regularización, parametrizada por la función de activación.
    Estructura equivalente a la versión expandida previa:
    3 bloques [Conv + Pool] con 32/64/128 filtros → Flatten → Dense(256) → softmax.
    """
    layers_seq = []
    layers_seq += conv_block(32,  activation, n_convs=1, pool=True,
                             input_shape=(IMG_SIZE, IMG_SIZE, 3))
    layers_seq += conv_block(64,  activation, n_convs=1, pool=True)
    layers_seq += conv_block(128, activation, n_convs=1, pool=True)
    layers_seq += [
        Flatten(),
        Dense(256, activation=activation),
        Dense(NUM_CLASSES, activation='softmax'),
    ]
    model = Sequential(layers_seq, name=f'CNN_basic_{activation}')
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

cnn_basic = build_cnn_basic('relu')
cnn_basic.summary()

hist_cnn_basic = cnn_basic.fit(X_train, y_train,
                               validation_data=(X_val, y_val),
                               epochs=15, batch_size=64, verbose=2)

plot_history(hist_cnn_basic, "CNN básica (ReLU)")
evaluate_on_test(cnn_basic, "CNN básica (ReLU)", hist_cnn_basic)
'''
set_cell(19, cell19_new)

# ------------------------------------------------------------------
# CELL 25 -> build_cnn_regularized usando conv_block
# ------------------------------------------------------------------
cell25_new = '''def build_cnn_regularized(dropout_rate=0.4):
    """CNN con BatchNorm + Dropout, bloques Conv-Conv-Pool duplicados.
    Equivalente a la versión expandida previa (mismas capas, mismo orden).
    """
    layers_seq = []
    layers_seq += conv_block(32,  'relu', use_bn=True, n_convs=2, pool=True,
                             dropout=0.25, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    layers_seq += conv_block(64,  'relu', use_bn=True, n_convs=2, pool=True, dropout=0.25)
    layers_seq += conv_block(128, 'relu', use_bn=True, n_convs=2, pool=True, dropout=0.30)
    layers_seq += [
        GlobalAveragePooling2D(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(dropout_rate),
        Dense(NUM_CLASSES, activation='softmax'),
    ]
    model = Sequential(layers_seq, name='CNN_regularized')
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

cnn_reg = build_cnn_regularized()
cnn_reg.summary()

hist_cnn_reg = cnn_reg.fit(X_train, y_train,
                           validation_data=(X_val, y_val),
                           epochs=20, batch_size=64, verbose=2)

plot_history(hist_cnn_reg, "CNN + BatchNorm + Dropout")
evaluate_on_test(cnn_reg, "CNN + BN + Dropout", hist_cnn_reg)
'''
set_cell(25, cell25_new)

# ------------------------------------------------------------------
# CELL 34 -> modelo final con warm-up de learning rate
# ------------------------------------------------------------------
cell34_new = '''tf.keras.utils.set_random_seed(SEED)

final_model = build_cnn_regularized(dropout_rate=0.4)
final_model.compile(optimizer=Adam(learning_rate=1e-3),
                    loss='categorical_crossentropy',
                    metrics=['accuracy'])

# ------------------------------------------------------------------
# Warm-up del learning rate:
# En el run anterior la val_accuracy arrancaba en 0.068 (ép. 1) y no
# se estabilizaba hasta la ép. 7. Con BN + Data Augmentation agresiva
# las estadísticas móviles de BatchNorm necesitan algunas épocas para
# converger; un lr pequeño durante el warm-up evita oscilaciones
# grandes en ese periodo. Después del warm-up dejamos que
# ReduceLROnPlateau gestione la bajada adaptativa.
# ------------------------------------------------------------------
WARMUP_EPOCHS = 3
WARMUP_LR     = 1e-4
BASE_LR       = 1e-3

def warmup_schedule(epoch, current_lr):
    if epoch < WARMUP_EPOCHS:
        return WARMUP_LR
    if epoch == WARMUP_EPOCHS:
        return BASE_LR
    return current_lr   # a partir de aquí manda ReduceLROnPlateau

# Callbacks
callbacks = [
    LearningRateScheduler(warmup_schedule, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1),
]

EPOCHS = 40
BATCH  = 64

# Envolvemos el generador en un tf.data.Dataset con .repeat() para que
# el iterador NO se agote entre épocas. Antes, con `datagen.flow(...)`
# + `steps_per_epoch`, las épocas pares terminaban en ~3s con el
# warning "Your input ran out of data": en Keras 3 el generador de
# ImageDataGenerator se consume en una sola pasada. Con `.repeat()`
# el pipeline es infinito y `steps_per_epoch` vuelve a funcionar.
STEPS_PER_EPOCH = len(X_train) // BATCH

train_ds = tf.data.Dataset.from_generator(
    lambda: datagen.flow(X_train, y_train, batch_size=BATCH, seed=SEED),
    output_signature=(
        tf.TensorSpec(shape=(None, IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(None, NUM_CLASSES),           dtype=tf.float32),
    ),
).repeat().prefetch(tf.data.AUTOTUNE)

hist_final = final_model.fit(
    train_ds,
    validation_data=(X_val, y_val),
    steps_per_epoch=STEPS_PER_EPOCH,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=2,
)

plot_history(hist_final, "Modelo final (CNN + BN + Dropout + Augmentation + Warm-up)")
'''
set_cell(34, cell34_new)

with io.open(PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("OK - patches aplicados a celdas 3, 15, 19, 25, 34")
