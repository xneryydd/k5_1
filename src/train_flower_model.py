from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and export a flower classifier.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--image-size", type=int, default=180, help="Square input image size.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed.")
    return parser.parse_args()


def prepare_datasets(image_size: int, batch_size: int, seed: int):
    archive_path = tf.keras.utils.get_file(
        origin=DATA_URL,
        fname="flower_photos.tgz",
        untar=True,
        cache_dir=str(PROJECT_ROOT / "data"),
    )
    data_dir = Path(archive_path).with_suffix("")
    nested_data_dir = data_dir / "flower_photos"
    if nested_data_dir.is_dir():
        data_dir = nested_data_dir

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
    )

    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=seed).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    return train_ds, val_ds, class_names


def build_model(num_classes: int, image_size: int) -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(image_size, image_size, 3)),
            tf.keras.layers.Rescaling(1.0 / 255),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(num_classes, name="logits"),
        ]
    )


def export_tflite(model: tf.keras.Model, output_path: Path) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    output_path.write_bytes(tflite_model)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    train_ds, val_ds, class_names = prepare_datasets(
        image_size=args.image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    model = build_model(num_classes=len(class_names), image_size=args.image_size)
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)
    loss, accuracy = model.evaluate(val_ds, verbose=0)

    keras_path = models_dir / "flower_classifier.keras"
    tflite_path = models_dir / "flower_classifier.tflite"
    labels_path = models_dir / "labels.txt"
    summary_path = models_dir / "training_summary.json"

    model.save(keras_path)
    export_tflite(model, tflite_path)
    labels_path.write_text("\n".join(class_names) + "\n", encoding="utf-8")

    summary = {
        "classes": class_names,
        "epochs": args.epochs,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "validation_loss": float(loss),
        "validation_accuracy": float(accuracy),
        "history": {key: [float(v) for v in values] for key, values in history.history.items()},
        "outputs": {
            "keras_model": str(keras_path),
            "tflite_model": str(tflite_path),
            "labels": str(labels_path),
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Keras model: {keras_path}")
    print(f"TFLite model: {tflite_path}")
    print(f"Labels: {labels_path}")


if __name__ == "__main__":
    main()
