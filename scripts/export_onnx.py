"""
export_onnx.py — export YOLO model to ONNX (Jetson-friendly)
"""

from ultralytics import YOLO

MODEL_PATH = "runs/v2/weights/best.pt"  # change version name

model = YOLO(MODEL_PATH)

model.export(
    format="onnx",
    imgsz=640,          # fixed input size (important)
    dynamic=False,      # required for TensorRT optimization
    simplify=True,      # clean graph
    opset=12,           # Jetson-compatible opset
    half=True,          # FP16 for speed
)

print("ONNX export done.")