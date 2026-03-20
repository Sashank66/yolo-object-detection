from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a custom YOLO object detector.")
    parser.add_argument("--data", type=str, default="data/custom_data.yaml", help="Path to YOLO dataset YAML.")
    parser.add_argument("--model", type=str, default="yolo26n.pt", help="Base model to finetune.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu", help="Use '0' for first GPU, or 'cpu'.")
    parser.add_argument("--project", type=str, default="runs/train")
    parser.add_argument("--name", type=str, default="custom_yolo")
    return parser.parse_args()


if __name__ == "__main__":
    # Important on Windows: keep training inside this main block.
    args = parse_args()

    if not Path(args.data).exists():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    print("Training complete.")
    print(f"Results saved under project folder: {args.project}/{args.name}")
    print(results)
