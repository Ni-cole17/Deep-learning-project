import os
import wfdb
import numpy as np
import pandas as pd
from glob import glob
from scipy.signal import butter, filtfilt, resample
from sklearn.model_selection import train_test_split
from pyts.image import GramianAngularField, MarkovTransitionField, RecurrencePlot
from imblearn.over_sampling import BorderlineSMOTE
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
from tensorflow.keras.utils import to_categorical
from scipy.fftpack import dct
from tqdm import tqdm
import matplotlib.pyplot as plt
from pyts.image import GramianAngularField, MarkovTransitionField, RecurrencePlot
import joblib
from sklearn.utils.class_weight import compute_class_weight
#__________________________________HYPERPARÂMETROS E FUNÇÕES______________________________________

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

SAMPLE_RATE_ORIG = 360  # MIT-BIH original
SAMPLE_RATE_TARGET = 224  # conforme o artigo
WINDOW_PRE = 144
WINDOW_POST = 180
WINDOW_LEN = WINDOW_PRE + WINDOW_POST  # 324
IMG_SIZE = 64  # tamanho da imagem de saída (pode escolher 64 ou 128). paper mostra imagens pequenas; 64 é razoável.
BATCH_SIZE = 128
EPOCHS = 80
DROPOUT = 0.5
NUM_CLASSES = 5  # N, S (SVEB), V (VEB), F, Q

IMG_SIZE = 64
BATCH_SIZE = 64

# Normalização usada nos transformadores
def normalize_series(s):
    s = np.array(s, dtype=np.float32)
    minv = s.min()
    maxv = s.max()
    if maxv - minv == 0:
        return np.zeros_like(s)
    return (s - minv) / (maxv - minv)

def bandpass_filter(sig, fs, lowcut=0.5, highcut=50.0, order=3): 
  nyq = 0.5 * fs 
  low = lowcut / nyq 
  high = highcut / nyq 
  b, a = butter(order, [low, high], btype='band') 
  return filtfilt(b, a, sig)

#__________________________________DADOS E DATASET______________________________________

# ---------------------------------
# CARREGAR BASE
# ---------------------------------
X_raw = joblib.load('/content/drive/MyDrive/ic1/database/multi-modal/X_raw.pkl')
y_raw = joblib.load('/content/drive/MyDrive/ic1/database/multi-modal/y_raw.pkl')

X_raw = np.array(X_raw, dtype=object)  # evitar problemas
y_raw = np.array(y_raw)

print("Total beats:", len(X_raw))

# ---------------------------------
# ENCODER DE LABELS
# ---------------------------------
le = LabelEncoder()
y_enc = le.fit_transform(y_raw)
print("Classes:", le.classes_)

# ---------------------------------
# TRANSFORMERS
# ---------------------------------
IMG_SIZE = 64
BATCH_SIZE = 64
AUTOTUNE = tf.data.AUTOTUNE
SAMPLE_RATE_ORIG = 360

gaf = GramianAngularField(image_size=IMG_SIZE, method='summation')
mtf = MarkovTransitionField(image_size=IMG_SIZE, n_bins=8)
rp  = RecurrencePlot(dimension=1, time_delay=1)

def bandpass_filter(sig, fs, low=0.5, high=50.0, order=3):
    nyq = 0.5 * fs
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, sig)

def normalize_series(s):
    s = np.array(s, dtype=np.float32)
    mn, mx = s.min(), s.max()
    if mx - mn == 0: return np.zeros_like(s)
    return (s - mn) / (mx - mn)

# ---------------------------------
# FUNÇÃO HEAVY PYTHON → np.array(H,W,3)
# ---------------------------------
def make_image_np(s):
    s = bandpass_filter(s, SAMPLE_RATE_ORIG)
    s_norm = normalize_series(s)
    s_resh = s_norm.reshape(1, -1)

    # RP/GAF/MTF
    try: gaf_img = gaf.fit_transform(s_resh)[0]
    except:
        phi = np.arccos(2*s_norm - 1 + 1e-8)
        gaf_img = np.cos(phi[:,None] + phi[None,:])

    try: mtf_img = mtf.fit_transform(s_resh)[0]
    except: mtf_img = np.outer(s_norm, s_norm)

    try: rp_img = rp.fit_transform(s_resh)[0]
    except:
        mat = np.abs(np.subtract.outer(s_norm, s_norm))
        eps = np.percentile(mat, 30)
        rp_img = (mat <= eps).astype(float)

    # resize
    rp_img  = np.resize(rp_img,  (IMG_SIZE, IMG_SIZE))
    gaf_img = np.resize(gaf_img, (IMG_SIZE, IMG_SIZE))
    mtf_img = np.resize(mtf_img, (IMG_SIZE, IMG_SIZE))

    # normalize channels
    def norm01(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-8)

    rp_img  = norm01(rp_img)
    gaf_img = norm01(gaf_img)
    mtf_img = norm01(mtf_img)

    stacked = np.stack([rp_img, gaf_img, mtf_img], axis=-1).astype(np.float32)
    return stacked


# ---------------------------------
# TF.DATA CORRETO E OTIMIZADO
# ---------------------------------

# 1. CRIAR INDICES
n = len(X_raw)
indices = np.arange(n)

# Shuffle global
rng = np.random.default_rng(42)
rng.shuffle(indices)

# Split
train_size = int(0.8 * n)
train_idx  = indices[:train_size]
test_idx   = indices[train_size:]

# 2. CREATE DATASETS OF INDICES (leve)
train_ds = tf.data.Dataset.from_tensor_slices((train_idx, y_enc[train_idx]))
test_ds  = tf.data.Dataset.from_tensor_slices((test_idx, y_enc[test_idx]))

# 3. MAP PESADO COM PY_FUNCTION
def tf_map_fn(index, label):
    img, lbl = tf.py_function(
        func=lambda idx, lab: (make_image_np(X_raw[int(idx.numpy())]), np.int32(lab)),
        inp=[index, label],
        Tout=[tf.float32, tf.int32]
    )

    img.set_shape([IMG_SIZE, IMG_SIZE, 3])
    lbl.set_shape([])
    return img, lbl

train_ds = train_ds.map(tf_map_fn, num_parallel_calls=AUTOTUNE)
test_ds  = test_ds.map(tf_map_fn,  num_parallel_calls=AUTOTUNE)

# 4. SHUFFLE SÓ NO TREINO
train_ds = train_ds.shuffle(5000)

# 5. BATCH + PREFETCH
train_ds = train_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
test_ds  = test_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

print("Pipeline OK — testando primeiro batch...")
x, y = next(iter(train_ds))
print(x.shape, y.shape)

#__________________________________MODELO______________________________________

unique_labels, counts = np.unique(y_enc, return_counts=True)
print(dict(zip(unique_labels, counts)))

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_enc),
    y=y_enc
)

# dicionário compatível com Keras
class_weights = {cls: w for cls, w in zip(np.unique(y_enc), class_weights)}
print("Pesos das classes:", class_weights)

# === 12) Implementação da camada FCA (Keras Layer) ===
class FCALayer(layers.Layer):
    def __init__(self, reduction=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction

    def build(self, input_shape):
        channels = input_shape[-1]
        self.fc1 = layers.Dense(channels // self.reduction, activation="relu")
        self.fc2 = layers.Dense(channels, activation="sigmoid")
        super().build(input_shape)

    def call(self, x):
        # (batch, h, w, c)
        # reshape to apply DCT to frequency of channels
        batch, h, w, c = tf.unstack(tf.shape(x))
        x_flat = tf.reshape(x, (batch, h * w, c))  # (batch, h*w, c)

        # ✅ apply DCT only on channels (last dim)
        freq = tf.signal.dct(x_flat, type=2, norm='ortho')  # (batch, h*w, c)

        # global average pooling across spatial dimension (h*w)
        freq_stat = tf.reduce_mean(freq, axis=1)  # (batch, c)

        attn = self.fc1(freq_stat)
        attn = self.fc2(attn)

        attn = tf.reshape(attn, (-1, 1, 1, c))  # broadcasting
        return x * attn


# === 13) Model architecture (ResBlocks + FCA) ===
def conv_bn_relu(x, filters, kernel=3, strides=1):
    x = layers.Conv2D(filters, kernel_size=kernel, strides=strides, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    return x

def residual_block(x, filters):
    shortcut = x

    # Convoluções do caminho principal
    x = conv_bn_relu(x, filters)
    x = conv_bn_relu(x, filters)

    # ✅ Ajuste do atalho se o número de filtros mudar
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, kernel_size=1, strides=1, padding='same', use_bias=False)(shortcut)

    # FCA
    x = FCALayer()(x)

    # Soma
    x = layers.Add()([shortcut, x])
    return x


def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=5):
    inputs = layers.Input(shape=input_shape)
    x = conv_bn_relu(inputs, 64, kernel=7, strides=2)
    x = layers.MaxPooling2D(pool_size=3, strides=2, padding='same')(x)

    # series of ResBlocks - paper used 4 blocks (different numbers); we'll use [2,2,2,2] as a standard small ResNet
    filters = [64, 128, 256, 512]
    for f in filters:
        x = residual_block(x, f)
        x = layers.MaxPooling2D(pool_size=2, strides=2, padding='same')(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(DROPOUT)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(DROPOUT)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    return model

model = build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=5)
model.summary()


# === 14) Compile (Adam, label smoothing) ===
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=["accuracy"]
)

# === 15) Callbacks ===
checkpoint_path = "best_model.h5"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=12, restore_best_weights=True)
]

history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=80,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=2
)