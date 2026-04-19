"""
MODEL B — Text Region Detector (YOLOv11)
Detects bounding boxes around text on labels/signs.
EasyOCR then reads the text and classifies the insect.

Classes: 1
  0: text_region
"""
from ultralytics import YOLO


def train():
    model = YOLO("yolo11n.pt")

    results = model.train(
        data="datasets/text.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        name="insect_text",
        project="runs/text",
        patience=10,
        device=0,
    )
    print("Text detector training complete:", results)


if __name__ == "__main__":
    train()
