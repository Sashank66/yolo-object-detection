from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a YOLO model to ONNX.")
    parser.add_argument("--model", type=str, required=True, help="Path to trained YOLO weights, e.g. runs/train/custom_yolo/weights/best.pt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not Path(args.model).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {args.model}")

    model = YOLO(args.model)
    exported_path = model.export(format="onnx", dynamic=True)
    print(f"Exported ONNX model to: {exported_path}")
