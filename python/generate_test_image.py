#!/usr/bin/env python3
"""Generate one quantized MNIST test image and its expected label."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tflite",
        type=Path,
        default=Path("mnist_qnn_int8.tflite"),
    )
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--sample-index", type=int, default=0)
    args = parser.parse_args()

    tflite_path = args.tflite
    if not tflite_path.is_absolute():
        tflite_path = args.project_root / tflite_path

    from tensorflow.keras.datasets import mnist

    (_, _), (x_test, y_test) = mnist.load_data()
    if args.sample_index < 0 or args.sample_index >= len(x_test):
        raise ValueError(
            f"sample-index must be between 0 and {len(x_test) - 1}"
        )

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_scale, input_zero_point = (
        interpreter.get_input_details()[0]["quantization"]
    )

    image_float = x_test[args.sample_index].astype(np.float32) / 255.0
    quantized = np.round(
        image_float.reshape(-1) / input_scale + input_zero_point
    )
    quantized = np.clip(quantized, -128, 127).astype(np.int8)
    unsigned = (quantized.astype(np.int16) & 0xFF).astype(np.uint8)

    mem_dir = args.project_root / "mem"
    mem_dir.mkdir(parents=True, exist_ok=True)
    image_path = mem_dir / "test_image.mem"
    label_path = mem_dir / "test_image_label.txt"

    image_path.write_text(
        "".join(f"{int(value)}\n" for value in unsigned),
        encoding="ascii",
    )
    label = int(y_test[args.sample_index])
    label_path.write_text(f"{label}\n", encoding="ascii")

    print(f"Generated image: {image_path}")
    print(f"Generated label: {label_path}")
    print(f"MNIST index: {args.sample_index}")
    print(f"Expected label: {label}")


if __name__ == "__main__":
    main()
