import json, io

PATH = r'c:/Users/anton/Desktop/DeepLearning/Entrega_1__CNN.ipynb'

with io.open(PATH, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Reemplazamos el helper para preservar el orden original Conv(activation) -> BN
# (así la arquitectura refactorizada es literalmente equivalente al notebook
# original, que es lo que habíamos prometido.)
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
# la misma estructura Conv-(BN)-Pool-(Dropout) en cada variante de CNN.
# Para preservar la equivalencia con el código original, mantenemos
# la activación DENTRO del Conv2D (Conv+act inline → BN), en lugar del
# orden más moderno (Conv → BN → Act).
# ------------------------------------------------------------------
def conv_block(filters, activation='relu', use_bn=False,
               n_convs=1, pool=True, dropout=0.0, input_shape=None):
    """Devuelve una lista de capas: n_convs × Conv2D[activation] [+ BN] + (MaxPool) + (Dropout)."""
    block = []
    for i in range(n_convs):
        kwargs = dict(filters=filters, kernel_size=(3, 3),
                      padding='same', activation=activation)
        if i == 0 and input_shape is not None:
            block.append(Conv2D(**kwargs, input_shape=input_shape))
        else:
            block.append(Conv2D(**kwargs))
        if use_bn:
            block.append(BatchNormalization())
    if pool:
        block.append(MaxPooling2D((2, 2)))
    if dropout > 0:
        block.append(Dropout(dropout))
    return block
'''
nb['cells'][15]['source'] = cell15_new.splitlines(keepends=True)
nb['cells'][15]['outputs'] = []
nb['cells'][15]['execution_count'] = None

with io.open(PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("OK - helper conv_block corregido para preservar orden Conv(act) -> BN")
