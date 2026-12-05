#!/usr/bin/env python3
"""Generate MNIST test labels in one .mem file."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--count", type=int, default=2000)
    args = parser.parse_args()

    from tensorflow.keras.datasets import mnist

    (_, _), (_, y_test) = mnist.load_data()
    end_index = args.start_index + args.count
    if args.start_index < 0 or end_index > len(y_test):
        raise ValueError(
            f"Requested range must be inside 0-{len(y_test) - 1}"
        )

    mem_dir = args.project_root / "mem"
    mem_dir.mkdir(parents=True, exist_ok=True)
    output_path = mem_dir / "test_labels.mem"
    labels = y_test[args.start_index:end_index]
    output_path.write_text(
        "".join(f"{int(label)}\n" for label in labels),
        encoding="ascii",
    )

    print(f"Generated {args.count} labels: {output_path}")
    print(f"First labels: {labels[:10].tolist()}")


if __name__ == "__main__":
    main()
