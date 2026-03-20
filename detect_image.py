from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO object detection on an image.")
    parser.add_argument("--model", type=str, default="yolo26n.pt", help="Model checkpoint path or official model name.")
    parser.add_argument("--source", type=str, required=True, help="Image path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="predict_image")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not Path(args.source).exists():
        raise FileNotFoundError(f"Image not found: {args.source}")

    model = YOLO(args.model)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    save_dir = Path(results[0].save_dir)
    print(f"Prediction complete. Results saved to: {save_dir}")
