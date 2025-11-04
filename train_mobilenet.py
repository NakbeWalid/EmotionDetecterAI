"""
Training script for MoodCam using MobileNetV2 transfer learning.
- Detects dataset layout (train/*class*/) and uses tf.keras utilities
- Preprocessing: resize, rescale, grayscale->rgb
- Data augmentation applied only on train
- Train head (base frozen) then optional fine-tuning
- Saves best model and class_names.json into outputs/

Usage (PowerShell):
> python MoodCam\train_mobilenet.py

Notes:
- This script is designed to run locally or in Colab. Install packages from requirements.txt before running.
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger

# ---------------------------
# Config / hyper-parameters
# ---------------------------
DATA_DIR = os.environ.get('MOODCAM_DATA_DIR', './dataset')
OUTPUT_DIR = os.environ.get('MOODCAM_OUTPUT_DIR', './outputs')
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

IMG_SIZE = (48, 48)
BATCH_SIZE = 64
NUM_CLASSES = 7  # expected number of classes if using subfolders
SEED = 42

EPOCHS_HEAD = 8
EPOCHS_FINE = 12
FINE_TUNE_AT = 100  # set later depending on base_model depth

# ---------------------------
# Utilities
# ---------------------------

def detect_train_layout(train_dir):
    """Return True if train_dir contains class subfolders (one folder per class)."""
    if not os.path.exists(train_dir):
        return False
    entries = [e for e in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, e))]
    # filter out hidden folders
    entries = [e for e in entries if not e.startswith('.')]
    return len(entries) >= 2


def make_preprocessing_layers(img_size=IMG_SIZE):
    IMG_H, IMG_W = img_size
    return tf.keras.Sequential([
        layers.Resizing(IMG_H, IMG_W),
        layers.Rescaling(1.0 / 255.0),
        # many datasets are grayscale; ensure 3 channels for MobileNet
        layers.Lambda(lambda x: tf.image.grayscale_to_rgb(x) if x.shape[-1] == 1 else x)
    ])


def make_augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.08),
    ])


# ---------------------------
# Data loading
# ---------------------------

def build_datasets(data_dir, batch_size=BATCH_SIZE, img_size=IMG_SIZE, seed=SEED):
    train_dir = os.path.join(data_dir, 'train')
    if detect_train_layout(train_dir):
        print('Detected class subfolders in', train_dir)
        # Use image_dataset_from_directory with validation split
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels='inferred',
            label_mode='int',
            color_mode='grayscale',
            batch_size=batch_size,
            image_size=img_size,
            validation_split=0.25,
            subset='training',
            seed=seed,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels='inferred',
            label_mode='int',
            color_mode='grayscale',
            batch_size=batch_size,
            image_size=img_size,
            validation_split=0.25,
            subset='validation',
            seed=seed,
        )
        class_names = train_ds.class_names
        return train_ds, val_ds, class_names

    # Fallback: no subfolders -> try to create dataset from image files (assumes labels unavailable)
    print('No class subfolders found in', train_dir)
    # Check for alternative structures (CSV, single folder with labelled filenames) - not implemented here
    raise RuntimeError(f"Train directory {train_dir} does not contain class subfolders.\n" \
                       "Please arrange data as train/<class_name>/*.jpg or adapt the script to your dataset.")


# ---------------------------
# Prepare tf.data pipelines
# ---------------------------

def prepare(ds, preprocessing, augmentation=None, training=False, autotune=tf.data.AUTOTUNE):
    if training and augmentation is not None:
        ds = ds.map(lambda x, y: (preprocessing(x), y), num_parallel_calls=autotune)
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=autotune)
        ds = ds.shuffle(1024, seed=SEED)
    else:
        # for validation/test
        ds = ds.map(lambda x, y: (preprocessing(x), y), num_parallel_calls=autotune)
    return ds.prefetch(autotune)


# ---------------------------
# Model builder
# ---------------------------

def build_model(input_shape=(48, 48, 3), num_classes=NUM_CLASSES, dropout_rate=0.4):
    # Try to load ImageNet weights; if offline or unavailable, fall back to weights=None
    try:
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
        print('Loaded MobileNetV2 with ImageNet weights')
    except Exception as e:
        print('Warning: could not load ImageNet weights for MobileNetV2 (fallback to weights=None).', e)
        base_model = MobileNetV2(weights=None, include_top=False, input_shape=input_shape)
    base_model.trainable = False

    inputs = Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs)
    return model, base_model


# ---------------------------
# Training flow
# ---------------------------

def main(args):
    print('Starting training with DATA_DIR=', DATA_DIR)
    train_ds, val_ds, class_names = build_datasets(DATA_DIR, batch_size=args.batch_size, img_size=tuple(args.img_size))

    preprocessing = make_preprocessing_layers(img_size=tuple(args.img_size))
    augmentation = make_augmentation()

    train_ds = prepare(train_ds, preprocessing, augmentation=augmentation, training=True)
    val_ds = prepare(val_ds, preprocessing, augmentation=None, training=False)

    # Build model
    input_shape = (args.img_size[0], args.img_size[1], 3)
    model, base_model = build_model(input_shape=input_shape, num_classes=len(class_names), dropout_rate=args.dropout)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr_head),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    checkpoint_path = os.path.join(OUTPUT_DIR, 'best_model.keras')
    callbacks = [
        ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
        CSVLogger(os.path.join(OUTPUT_DIR, 'training_log.csv')),
    ]

    # Train head only
    print('\nTraining head (base frozen) for %d epochs...' % args.epochs_head)
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head,
        callbacks=callbacks
    )

    # Fine-tuning
    print('\nStarting fine-tuning...')
    base_model.trainable = True
    # Freeze earlier layers
    if args.fine_tune_at is None:
        fine_tune_at = max(0, len(base_model.layers) - 50)
    else:
        fine_tune_at = args.fine_tune_at
    print('Setting layers before index %d as non-trainable' % fine_tune_at)
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr_fine),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    total_epochs = args.epochs_head + args.epochs_fine
    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=total_epochs,
        initial_epoch=args.epochs_head,
        callbacks=callbacks
    )

    # Save final model and class names
    final_model_path = os.path.join(OUTPUT_DIR, 'modele_final.keras')
    print('\nSaving final model to', final_model_path)
    model.save(final_model_path)

    class_names_path = os.path.join(OUTPUT_DIR, 'class_names.json')
    with open(class_names_path, 'w', encoding='utf-8') as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    print('Saved class names to', class_names_path)
    print('Training finished successfully')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default=DATA_DIR)
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    parser.add_argument('--img_size', nargs=2, type=int, default=list(IMG_SIZE))
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--epochs_head', type=int, default=EPOCHS_HEAD)
    parser.add_argument('--epochs_fine', type=int, default=EPOCHS_FINE)
    parser.add_argument('--fine_tune_at', type=int, default=None,
                        help='Layer index in base_model after which to fine-tune. If None, defaults to len(base)-50')
    parser.add_argument('--lr_head', type=float, default=1e-3)
    parser.add_argument('--lr_fine', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.4)

    args = parser.parse_args()
    # override globals if CLI provided
    DATA_DIR = args.data_dir
    OUTPUT_DIR = args.output_dir
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    main(args)
