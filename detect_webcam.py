from __future__ import annotations

import argparse

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO object detection on webcam.")
    parser.add_argument("--model", type=str, default="yolo26n.pt", help="Model checkpoint path or official model name.")
    parser.add_argument("--source", type=str, default="0", help="Camera index as string, e.g. 0")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--save", action="store_true", help="Save output video.")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="webcam")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    model = YOLO(args.model)
    source = int(args.source) if args.source.isdigit() else args.source
    model.predict(
        source=source,
        conf=args.conf,
        show=True,
        save=args.save,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )
