"""
Quick single-image inference — test before webcam.
Edit IMAGE_PATH below to choose the input image.
"""

import cv2
from ultralytics import YOLO


# --- Set image path
IMAGE_PATH = "test.jpg"

# --- Load model
model = YOLO("runs/visual/weights/best.pt")


def predict(image_path: str):
    # Read image
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Run inference
    results = model(img, conf=0.4, verbose=False)[0]

    # Draw predictions
    annotated = results.plot()

    # Show result
    cv2.imshow("YOLO Prediction", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return results, annotated


# --- Run
predict(IMAGE_PATH)