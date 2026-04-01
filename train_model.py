"""
Plant Disease Detection - Fixed Training Script
Uses MobileNetV2 correctly with proper preprocessing
Run: python3 train_model.py
"""

import os
import ssl
import json
import certifi
import numpy as np

ssl._create_default_https_context = ssl.create_default_context
os.environ["SSL_CERT_FILE"] = certifi.where()

import kagglehub
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print(f"TensorFlow: {tf.__version__}")

# ── Download dataset ──────────────────────────────────────────────────────────
print("Downloading dataset...")
path = kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset")
print("Dataset path:", path)

TRAIN_DIR = VALID_DIR = None
for root, dirs, _ in os.walk(path):
    if "train" in dirs and "valid" in dirs:
        TRAIN_DIR = os.path.join(root, "train")
        VALID_DIR = os.path.join(root, "valid")
        break

print(f"Train: {TRAIN_DIR}")
print(f"Valid: {VALID_DIR}")

IMG_SIZE   = (224, 224)
BATCH_SIZE = 32

# ── MobileNetV2 expects pixels in [-1, 1] via its own preprocess_input ────────
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

train_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    horizontal_flip=True,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.8, 1.2],
)
valid_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_data = train_gen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode="categorical", shuffle=True
)
valid_data = valid_gen.flow_from_directory(
    VALID_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode="categorical", shuffle=False
)

NUM_CLASSES = len(train_data.class_indices)
print(f"Classes: {NUM_CLASSES}, Train: {train_data.samples}, Valid: {valid_data.samples}")

# Save class indices
idx_to_class = {v: k for k, v in train_data.class_indices.items()}
with open("class_indices.json", "w") as f:
    json.dump(idx_to_class, f, indent=2)
print("Saved class_indices.json")

# ── Model ─────────────────────────────────────────────────────────────────────
base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet"
)
base.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(512, activation="relu")(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

# ── Phase 1: Train head ───────────────────────────────────────────────────────
print("\n=== Phase 1: Training head ===")
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.fit(
    train_data, validation_data=valid_data, epochs=10,
    callbacks=[
        callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_accuracy"),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
    ]
)

# ── Phase 2: Fine-tune top 30 layers ─────────────────────────────────────────
print("\n=== Phase 2: Fine-tuning ===")
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.fit(
    train_data, validation_data=valid_data, epochs=10,
    callbacks=[
        callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_accuracy"),
        callbacks.ReduceLROnPlateau(factor=0.3, patience=2),
        callbacks.ModelCheckpoint("best_model.h5", save_best_only=True, monitor="val_accuracy"),
    ]
)

loss, acc = model.evaluate(valid_data)
print(f"\nValidation Accuracy: {acc * 100:.2f}%")

model.save("plant_disease_model.h5")
print("Saved plant_disease_model.h5")
