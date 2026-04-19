"""
Export trained weights to ONNX (or other formats).
Run this after training to prepare models for deployment.

Formats: onnx, torchscript, tflite, coreml, ...
"""
from ultralytics import YOLO


def export(weight_path: str, fmt: str = "onnx"):
    model = YOLO(weight_path)
    model.export(format=fmt)
    print(f"Exported {weight_path} → {fmt}")


if __name__ == "__main__":
    export("weights/insect_visual.pt", "onnx")
    export("weights/insect_text.pt",   "onnx")