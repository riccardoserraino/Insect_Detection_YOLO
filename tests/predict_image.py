"""
Quick single-image inference — test before webcam.
Usage:
    python scripts/predict_image.py path/to/image.jpg
"""
import sys
import cv2
from ultralytics import YOLO


def predict(image_path: str):
    visual = YOLO("weights/insect_visual.pt")
    results = visual(image_path, conf=0.4)[0]
    annotated = results.plot()
    cv2.imshow("Prediction", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    img = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    predict(img)