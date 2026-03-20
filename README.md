# Object Detection using Ultralytics YOLO

This project is a GitHub-ready starter for **object detection using Ultralytics YOLO**. It includes scripts for image prediction, webcam prediction, custom training, and ONNX export.

## Features
- Detect objects in a single image
- Detect objects using your webcam
- Train a custom object detector with a dataset YAML file
- Export a trained model to ONNX

## Project Structure
```text
yolo-object-detection/
├── README.md
├── requirements.txt
├── detect_image.py
├── detect_webcam.py
├── train_custom.py
├── export_onnx.py
└── data/
    └── custom_data.yaml
```

## 1) Create and activate a virtual environment
### Windows
```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2) Install requirements
```bash
pip install -r requirements.txt
```

## 3) Run detection on an image
```bash
python detect_image.py --source sample.jpg
```

## 4) Run detection on webcam
```bash
python detect_webcam.py --source 0
```

## 5) Train on a custom dataset
Update `data/custom_data.yaml` first.

Example dataset structure:
```text
dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Then run:
```bash
python train_custom.py --data data/custom_data.yaml --epochs 50 --imgsz 640 --device cpu
```

If you have a GPU, use `--device 0`.

## 6) Export to ONNX
```bash
python export_onnx.py --model runs/train/custom_yolo/weights/best.pt
```

## Resume-ready description
- Built an object detection pipeline using Ultralytics YOLO for image and webcam inference.
- Implemented scripts for custom training, prediction, and export to ONNX format.
- Worked with dataset configuration, model finetuning, and confidence-based detection workflow.
- Strengthened practical skills in computer vision, deep learning, and deployment preparation.

## Notes
- Replace the class names in `data/custom_data.yaml` with your own classes.
- Train on a properly labeled YOLO-format dataset for best results.
- This project is intended as a solid starter so you can run it, learn it, and customize it before publishing it to GitHub.
