"""
export_engine.py — export YOLO model directly to TensorRT engine
"""

from ultralytics import YOLO

MODEL_PATH = "runs/visual/weights/best.pt"

model = YOLO(MODEL_PATH)

model.export(
    format="engine",    # TensorRT
    imgsz=640,
    half=True,          # FP16 acceleration
    device=0            # Jetson GPU
)

print("TensorRT engine export done.")