"""
MODEL A — Visual Insect Detector (YOLOv11)
Detects: bee, butterfly, ladybug (real photos + 3D puppets/toys)

Classes: 3
  0: bee
  1: butterfly
  2: ladybug
"""
from ultralytics import YOLO


def train():
    # yolo11n : nano (fastest, less accurate)
    # swap to yolo11s / yolo11m for better accuracy if GPU available 
    model = YOLO("yolo11n.pt")

    results = model.train(
        data="datasets/visual.yaml",   # path to your dataset config
        epochs=50,
        imgsz=640,
        batch=16,
        name="insect_visual",
        project="runs/visual",
        patience=10,                   # stop early if no improvement
        device=0,                      # 0 = first GPU; "cpu" if no GPU
    )
    print("Training complete:", results)


if __name__ == "__main__":
    train()
