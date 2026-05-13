"""
export_onnx.py — export YOLO model to ONNX (Jetson-friendly)
"""

from ultralytics import YOLO

# Load model
model = YOLO("weights/best_n.pt")

# Export ONNX
model.export(
    format="onnx",
    imgsz=640,          # fixed input size (important)
    dynamic=False,      # required for TensorRT optimization
    simplify=True,      # clean graph
    opset=12,           # Jetson-compatible opset
    half=True,          # FP16 for speed
)

print(f"ONNX export done.")