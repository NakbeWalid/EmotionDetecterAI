import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model

# Réglages (modifiez si nécessaire)
DATA_DIR = './dataset'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
IMG_SIZE = (48, 48)
BATCH_SIZE = 32
SEED = 42
MODEL_PATH = './outputs/best_model.keras'  # ou 'modele_final.keras'

# 1) Crée le dataset validation (même split que lors du training)
val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    validation_split=0.25,
    subset='validation',
    seed=SEED,
    labels='inferred'
)

# 2) Prétraitement : resize (déjà fait), normalisation, grayscale->rgb
def preprocess(images, labels):
    images = tf.cast(images, tf.float32) / 255.0
    # if single channel -> convert to 3 channels
    if images.shape[-1] == 1:
        images = tf.image.grayscale_to_rgb(images)
    return images, labels

val_ds = val_ds.map(preprocess).prefetch(tf.data.AUTOTUNE)

# 3) Load model et évaluer
model = load_model(MODEL_PATH)
loss, acc = model.evaluate(val_ds)
print(f'Validation loss: {loss:.4f}  -  Validation accuracy: {acc:.4f}')