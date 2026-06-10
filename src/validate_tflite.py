from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one sample through the TFLite model.")
    parser.add_argument("--image-size", type=int, default=180)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = PROJECT_ROOT / "models" / "flower_classifier.tflite"
    labels_path = PROJECT_ROOT / "models" / "labels.txt"

    if not model_path.exists() or not labels_path.exists():
        raise SystemExit("Run src/train_flower_model.py before validating the TFLite model.")

    labels = labels_path.read_text(encoding="utf-8").splitlines()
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
    sample_path = sorted((data_dir / labels[0]).glob("*"))[0]

    image = tf.keras.utils.load_img(sample_path, target_size=(args.image_size, args.image_size))
    input_data = tf.keras.utils.img_to_array(image).astype(np.float32)
    input_data = np.expand_dims(input_data, axis=0)

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()
    logits = interpreter.get_tensor(output_details[0]["index"])[0]
    prediction = int(np.argmax(logits))

    print(f"Sample image: {sample_path}")
    print(f"Predicted label: {labels[prediction]}")


if __name__ == "__main__":
    main()
