"""
export_onnx.py — export YOLO model to ONNX
"""

from ultralytics import YOLO

model = YOLO("weights/best_n.pt")

model.export(
    format="onnx",
    imgsz=640,
    opset=12,
    simplify=True,
    dynamic=False,
    half=False,     
    nms=False       
)

print(f"ONNX export done.")