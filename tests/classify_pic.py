"""
Image inference.
Edit IMAGE_PATH below to choose the input image.

Controls:
  Q        — quit
  S        — save screenshot
"""

import cv2
from ultralytics import YOLO

IMAGE_PATH = "datasets/test/IMG_9206.JPG"
model = YOLO("weights/best_n.pt")


def predict(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    results = model(img, conf=0.4, verbose=False)[0]
    annotated = cv2.resize(results.plot(), (600, 800))

    cv2.namedWindow("YOLO Prediction", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("YOLO Prediction", 600, 800)
    cv2.imshow("YOLO Prediction", annotated)

    while (key := cv2.waitKey(0) & 0xFF) != ord("q"):
        if key == ord("s"):
            fname = f"prediction_{image_path.split('/')[-1]}"
            cv2.imwrite(fname, annotated)
            print(f"Saved {fname}")

    cv2.destroyAllWindows()
    return results, annotated


predict(IMAGE_PATH)
