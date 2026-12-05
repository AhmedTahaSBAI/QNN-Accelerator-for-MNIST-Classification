#!/usr/bin/env python3
"""Generate quantized MNIST test images in one .mem file."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


def input_quantization(tflite_path: Path) -> tuple[float, int]:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    scale, zero_point = interpreter.get_input_details()[0]["quantization"]
    return float(scale), int(zero_point)


def quantize_image(
    image: np.ndarray,
    input_scale: float,
    input_zero_point: int,
) -> np.ndarray:
    normalized = image.astype(np.float32) / 255.0
    quantized = np.round(
        normalized.reshape(-1) / input_scale + input_zero_point
    )
    quantized = np.clip(quantized, -128, 127).astype(np.int8)
    return (quantized.astype(np.int16) & 0xFF).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tflite",
        type=Path,
        default=Path("mnist_qnn_int8.tflite"),
    )
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--count", type=int, default=2000)
    args = parser.parse_args()

    tflite_path = args.tflite
    if not tflite_path.is_absolute():
        tflite_path = args.project_root / tflite_path

    from tensorflow.keras.datasets import mnist

    (_, _), (x_test, _) = mnist.load_data()
    end_index = args.start_index + args.count
    if args.start_index < 0 or end_index > len(x_test):
        raise ValueError(
            f"Requested range must be inside 0-{len(x_test) - 1}"
        )

    input_scale, input_zero_point = input_quantization(tflite_path)
    mem_dir = args.project_root / "mem"
    mem_dir.mkdir(parents=True, exist_ok=True)
    output_path = mem_dir / "test_images.mem"

    with output_path.open("w", encoding="ascii") as output:
        for image in x_test[args.start_index:end_index]:
            values = quantize_image(
                image,
                input_scale,
                input_zero_point,
            )
            output.write("".join(f"{int(value)}\n" for value in values))

    print(f"Generated {args.count} images: {output_path}")
    print(f"Pixel values: {args.count * 784}")


if __name__ == "__main__":
    main()
