import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.config import FACE_CLASSES_PATH, FACE_MODEL_PATH, FACE_RAW_DIR

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
SEED = 42


def build_model(num_classes: int) -> keras.Model:
    base = keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    base.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(epochs: int = 12, validation_split: float = 0.2) -> None:
    if not FACE_RAW_DIR.exists() or not any(FACE_RAW_DIR.iterdir()):
        raise RuntimeError(f"No face dataset found at {FACE_RAW_DIR}. Capture data first.")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        FACE_RAW_DIR,
        labels="inferred",
        label_mode="int",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=validation_split,
        subset="training",
        seed=SEED,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        FACE_RAW_DIR,
        labels="inferred",
        label_mode="int",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=validation_split,
        subset="validation",
        seed=SEED,
    )

    class_names = train_ds.class_names
    if len(class_names) < 2:
        raise RuntimeError("Need at least 2 persons/classes for classifier training.")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(1000).prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)

    model = build_model(num_classes=len(class_names))

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(filepath=str(FACE_MODEL_PATH), monitor="val_accuracy", save_best_only=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    with FACE_CLASSES_PATH.open("w", encoding="utf-8") as f:
        for name in class_names:
            f.write(f"{name}\n")

    best_val = max(history.history.get("val_accuracy", [0.0]))
    print(f"Training completed. Best validation accuracy: {best_val:.4f}")
    print(f"Model saved to {FACE_MODEL_PATH}")
    print(f"Classes saved to {FACE_CLASSES_PATH}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a TensorFlow face-recognition classifier.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--val-split", type=float, default=0.2)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(epochs=args.epochs, validation_split=args.val_split)
