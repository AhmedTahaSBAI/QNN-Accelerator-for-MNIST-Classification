#!/usr/bin/env python3
"""
Export an INT8 TFLite MNIST model for the QNN FPGA project.

Generated files:
  mem/hl1_n<N>.mem       HL1 weight rows
  mem/hl2_n<N>.mem       HL2 weight rows
  mem/out_n<N>.mem       Output weight rows
  mem/bias_*.mem         Layer biases
  mem/test_image.mem     Quantized MNIST test image
  mem/test_image_label.txt
  mem/test_images.mem    Quantized MNIST test batch
  mem/test_labels.mem    MNIST test labels
  rtl/qnn_params_pkg.vhd VHDL constants
  params/quant_params.json Quantization parameters
  params/export_summary.txt Human-readable report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


LAYER_NAMES = ("hl1", "hl2", "out")


def tensor_quantization(detail: dict) -> tuple[float, int]:
    quantization = detail.get("quantization")
    quantization_parameters = detail.get("quantization_parameters")

    if quantization_parameters:
        scales = quantization_parameters.get("scales")
        zero_points = quantization_parameters.get("zero_points")
        if scales is not None and len(scales) == 1:
            return float(scales[0]), int(zero_points[0])
        if scales is not None and len(scales) > 1:
            raise ValueError(
                f"Per-channel quantization is not supported: {detail['name']}"
            )

    if isinstance(quantization, tuple):
        scale, zero_point = quantization
        return float(scale), int(zero_point)

    if isinstance(quantization, dict):
        scales = quantization.get("scales")
        zero_points = quantization.get("zero_points")

        if scales is not None and len(scales) == 1:
            return float(scales[0]), int(zero_points[0])
        if scales is not None and len(scales) > 1:
            raise ValueError(
                f"Per-channel quantization is not supported: {detail['name']}"
            )

        scale = quantization.get("scale", 0.0)
        zero_point = quantization.get("zero_point", 0)
        return float(scale), int(zero_point)

    raise ValueError(f"No quantization parameters found for {detail['name']}")


def fixed_requantization(
    input_scale: float,
    weight_scale: float,
    output_scale: float,
) -> tuple[float, int, int, float]:
    import math

    effective_scale = input_scale * weight_scale / output_scale
    if effective_scale <= 0:
        raise ValueError("Quantization scales must be positive")
    if effective_scale >= 1.0:
        effective_scale = 0.99999

    mantissa_bits = 16
    shift = (mantissa_bits - 1) - int(math.floor(math.log2(effective_scale)))
    mantissa = round(effective_scale * (2 ** shift))
    while mantissa >= (1 << mantissa_bits):
        shift += 1
        mantissa = round(effective_scale * (2 ** shift))

    reconstructed = mantissa / (2 ** shift)
    error_pct = abs(effective_scale - reconstructed) / effective_scale * 100.0
    return effective_scale, mantissa, shift, error_pct


def write_decimal_mem(path: Path, values: np.ndarray) -> None:
    path.write_text(
        "".join(f"{int(value)}\n" for value in values.flat),
        encoding="ascii",
    )


def clean_generated_mem(mem_dir: Path) -> None:
    mem_dir.mkdir(parents=True, exist_ok=True)
    patterns = (
        "hl1_n*.mem",
        "hl2_n*.mem",
        "out_n*.mem",
        "bias_hl1.mem",
        "bias_hl1_hex.mem",
        "bias_hl2.mem",
        "bias_hl2_hex.mem",
        "bias_out.mem",
        "bias_out_hex.mem",
        "test_image.mem",
        "test_image_label.txt",
        "test_images.mem",
        "test_labels.mem",
    )
    for pattern in patterns:
        for path in mem_dir.glob(pattern):
            path.unlink()


def find_dense_ops(interpreter) -> list[dict]:
    tensor_details = interpreter.get_tensor_details()
    tensor_map = {detail["index"]: detail for detail in tensor_details}
    dense_ops = []

    for op in interpreter._get_ops_details():
        if op["op_name"] not in ("FULLY_CONNECTED", "FULLY_CONNECTED_SCALAR"):
            continue

        input_index, weight_index, bias_index = op["inputs"][:3]
        input_detail = tensor_map.get(input_index)
        weight_detail = tensor_map.get(weight_index)
        bias_detail = tensor_map.get(bias_index)
        output_detail = tensor_map.get(op["outputs"][0])

        if weight_detail is None or weight_detail["dtype"] != np.int8:
            continue
        if bias_detail is None or bias_detail["dtype"] != np.int32:
            continue

        dense_ops.append(
            {
                "input": input_detail,
                "weight": weight_detail,
                "bias": bias_detail,
                "output": output_detail,
            }
        )

    if len(dense_ops) != 3:
        raise RuntimeError(
            f"Expected 3 dense operations, found {len(dense_ops)}"
        )

    return dense_ops


def export_weights(
    interpreter,
    dense_ops: list[dict],
    mem_dir: Path,
    write_hex: bool,
) -> None:
    mem_dir.mkdir(parents=True, exist_ok=True)

    for name, layer in zip(LAYER_NAMES, dense_ops):
        weights = interpreter.get_tensor(layer["weight"]["index"])
        biases = interpreter.get_tensor(layer["bias"]["index"])

        if weights.ndim != 2:
            raise RuntimeError(
                f"{name}: expected 2-D weight tensor, got {weights.shape}"
            )

        weights = np.asarray(weights, dtype=np.int8)
        biases = np.asarray(biases, dtype=np.int32).reshape(-1)

        if weights.shape[0] != biases.shape[0]:
            raise RuntimeError(
                f"{name}: weight and bias dimensions do not match"
            )

        for neuron, row in enumerate(weights):
            write_decimal_mem(mem_dir / f"{name}_n{neuron}.mem", row)
            if write_hex:
                hex_values = "".join(
                    f"{int(value) & 0xFF:02X}\n" for value in row
                )
                (mem_dir / f"{name}_n{neuron}_hex.mem").write_text(
                    hex_values, encoding="ascii"
                )


def export_biases(
    interpreter,
    dense_ops: list[dict],
    mem_dir: Path,
    write_hex: bool,
) -> None:
    mem_dir.mkdir(parents=True, exist_ok=True)

    for name, layer in zip(LAYER_NAMES, dense_ops):
        biases = np.asarray(
            interpreter.get_tensor(layer["bias"]["index"]),
            dtype=np.int32,
        ).reshape(-1)

        write_decimal_mem(mem_dir / f"bias_{name}.mem", biases)
        if write_hex:
            hex_values = "".join(
                f"{int(value) & 0xFFFFFFFF:08X}\n" for value in biases
            )
            (mem_dir / f"bias_{name}_hex.mem").write_text(
                hex_values, encoding="ascii"
            )


def export_quantization(
    interpreter,
    dense_ops: list[dict],
    rtl_dir: Path,
    params_dir: Path,
) -> dict:
    rtl_dir.mkdir(parents=True, exist_ok=True)
    params_dir.mkdir(parents=True, exist_ok=True)

    # Remove copies from the former output layout.
    for stale_path in (
        rtl_dir / "quant_params.json",
        rtl_dir / "export_summary.txt",
    ):
        if stale_path.exists():
            stale_path.unlink()
    input_scale, input_zero_point = tensor_quantization(dense_ops[0]["input"])
    parameters = {}

    previous_output = dense_ops[0]["input"]
    for name, layer in zip(LAYER_NAMES, dense_ops):
        weight_scale, weight_zero_point = tensor_quantization(layer["weight"])
        bias_scale, bias_zero_point = tensor_quantization(layer["bias"])
        output_scale, output_zero_point = tensor_quantization(layer["output"])

        effective_scale, mantissa, shift, error_pct = fixed_requantization(
            input_scale=(
                input_scale if name == "hl1"
                else tensor_quantization(previous_output)[0]
            ),
            weight_scale=weight_scale,
            output_scale=output_scale,
        )

        parameters[name] = {
            "fan_in": int(layer["weight"]["shape"][-1]),
            "fan_out": int(layer["weight"]["shape"][0]),
            "s_x": (
                input_scale if name == "hl1"
                else tensor_quantization(previous_output)[0]
            ),
            "zp_x": (
                input_zero_point if name == "hl1"
                else tensor_quantization(previous_output)[1]
            ),
            "s_w": weight_scale,
            "zp_w": weight_zero_point,
            "s_b": bias_scale,
            "zp_b": bias_zero_point,
            "s_o": output_scale,
            "zp_o": output_zero_point,
            "M_fixed": mantissa,
            "shift": shift,
            "error_pct": error_pct,
        }
        previous_output = layer["output"]

    (params_dir / "quant_params.json").write_text(
        json.dumps(parameters, indent=2) + "\n",
        encoding="ascii",
    )
    write_vhdl_package(rtl_dir / "qnn_params_pkg.vhd", parameters)
    write_summary(params_dir / "export_summary.txt", parameters)
    return parameters


def write_vhdl_package(path: Path, parameters: dict) -> None:
    hl1, hl2, out = (parameters[name] for name in LAYER_NAMES)
    bias_hl1 = 0
    bias_hl2 = bias_hl1 + hl1["fan_out"]
    bias_out = bias_hl2 + hl2["fan_out"]

    text = """-- Generated by export_fpga.py
-- Do not edit manually.

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

package qnn_params_pkg is

  constant INPUT_SIZE : integer := 784;
  constant N_LAYERS : integer := 3;

"""
    for name, layer in (("HL1", hl1), ("HL2", hl2), ("OUT", out)):
        text += f"""  constant {name}_FAN_IN : integer := {layer['fan_in']};
  constant {name}_FAN_OUT : integer := {layer['fan_out']};
  constant {name}_ZP_IN : integer := {layer['zp_x']};
  constant {name}_ZP_OUT : integer := {layer['zp_o']};
  constant {name}_ZP_W : integer := {layer['zp_w']};
  constant {name}_M_FIXED : integer := {layer['M_fixed']};
  constant {name}_SHIFT : integer := {layer['shift']};

"""

    text += f"""  constant HL1_BIAS_BASE : integer := {bias_hl1};
  constant HL2_BIAS_BASE : integer := {bias_hl2};
  constant OUT_BIAS_BASE : integer := {bias_out};
  constant BIAS_MEM_DEPTH : integer := {bias_out + out['fan_out']};

end package qnn_params_pkg;
"""
    path.write_text(text, encoding="ascii")


def write_summary(path: Path, parameters: dict) -> None:
    lines = [
        "==============================================================",
        "QNN FPGA EXPORT SUMMARY",
        "==============================================================",
        "",
    ]
    for name in LAYER_NAMES:
        layer = parameters[name]
        lines.extend(
            [
                f"LAYER: {name.upper()}",
                f"  Dimensions: {layer['fan_in']} -> {layer['fan_out']}",
                f"  s_x={layer['s_x']:.10f}, zp_x={layer['zp_x']}",
                f"  s_w={layer['s_w']:.10f}, zp_w={layer['zp_w']}",
                f"  s_o={layer['s_o']:.10f}, zp_o={layer['zp_o']}",
                f"  M_fixed={layer['M_fixed']}, SHIFT={layer['shift']}",
                f"  Error={layer['error_pct']:.6f}%",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="ascii")


def export_test_image(
    interpreter,
    mem_dir: Path,
    sample_index: int,
) -> tuple[int, np.ndarray]:
    from tensorflow.keras.datasets import mnist

    (_, _), (x_test, y_test) = mnist.load_data()
    if sample_index < 0 or sample_index >= len(x_test):
        raise ValueError(
            f"sample-index must be between 0 and {len(x_test) - 1}"
        )

    input_detail = interpreter.get_input_details()[0]
    input_scale, input_zero_point = tensor_quantization(input_detail)

    image = x_test[sample_index].astype(np.float32) / 255.0
    quantized = np.round(
        image.reshape(-1) / input_scale + input_zero_point
    )
    quantized = np.clip(quantized, -128, 127).astype(np.int8)
    unsigned = (quantized.astype(np.int16) & 0xFF).astype(np.uint8)

    write_decimal_mem(mem_dir / "test_image.mem", unsigned)
    (mem_dir / "test_image_label.txt").write_text(
        f"{int(y_test[sample_index])}\n",
        encoding="ascii",
    )
    return int(y_test[sample_index]), unsigned


def export_test_batch(
    interpreter,
    mem_dir: Path,
    start_index: int,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    from tensorflow.keras.datasets import mnist

    (_, _), (x_test, y_test) = mnist.load_data()
    end_index = start_index + count
    if start_index < 0 or end_index > len(x_test):
        raise ValueError(
            f"Requested range must be inside 0-{len(x_test) - 1}"
        )

    input_detail = interpreter.get_input_details()[0]
    input_scale, input_zero_point = tensor_quantization(input_detail)
    images = x_test[start_index:end_index]
    labels = y_test[start_index:end_index]

    quantized_images = []
    for image in images:
        image_float = image.astype(np.float32) / 255.0
        quantized = np.round(
            image_float.reshape(-1) / input_scale + input_zero_point
        )
        quantized = np.clip(quantized, -128, 127).astype(np.int8)
        quantized_images.append(
            (quantized.astype(np.int16) & 0xFF).astype(np.uint8)
        )

    image_values = np.asarray(quantized_images, dtype=np.uint8).reshape(-1)
    write_decimal_mem(mem_dir / "test_images.mem", image_values)
    write_decimal_mem(mem_dir / "test_labels.mem", labels.astype(np.uint8))
    return image_values, labels


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export an INT8 TFLite MNIST model for FPGA inference"
    )
    parser.add_argument(
        "--tflite",
        type=Path,
        default=Path("mnist_qnn_int8.tflite"),
    )
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--batch-start", type=int, default=0)
    parser.add_argument("--batch-count", type=int, default=2000)
    parser.add_argument(
        "--write-hex",
        action="store_true",
        help="Also write hexadecimal debug memory files",
    )
    args = parser.parse_args()

    tflite_path = args.tflite
    if not tflite_path.is_absolute():
        tflite_path = args.project_root / tflite_path

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    mem_dir = args.project_root / "mem"
    rtl_dir = args.project_root / "rtl"
    params_dir = args.project_root / "params"
    dense_ops = find_dense_ops(interpreter)

    clean_generated_mem(mem_dir)
    export_weights(interpreter, dense_ops, mem_dir, args.write_hex)
    export_biases(interpreter, dense_ops, mem_dir, args.write_hex)
    export_quantization(interpreter, dense_ops, rtl_dir, params_dir)
    label, image = export_test_image(
        interpreter, mem_dir, args.sample_index
    )
    batch_images, batch_labels = export_test_batch(
        interpreter,
        mem_dir,
        args.batch_start,
        args.batch_count,
    )

    print(f"Exported model: {tflite_path}")
    print(f"Weights and biases: {mem_dir}")
    print(f"VHDL parameters: {rtl_dir}")
    print(f"JSON and text parameters: {params_dir}")
    print(f"Test image index: {args.sample_index}")
    print(f"Test label: {label}")
    print(f"Test pixels: {image.size}")
    print(
        f"Test batch: {args.batch_count} images, "
        f"{batch_images.size} pixels"
    )
    print(f"Test labels: {batch_labels.size}")


if __name__ == "__main__":
    main()
