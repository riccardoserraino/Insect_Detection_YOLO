"""
Quick single-image inference with EasyOCR on detected text regions.
Edit IMAGE_PATH below to choose the input image.
"""

import cv2
import easyocr
from ultralytics import YOLO


# --- Settings 
IMAGE_PATH = "test.jpg"
TEXT_CLASS = "TEXT"             # Class name that triggers easyocr


# --- Load model & OCR reader
model = YOLO("runs/visual/weights/best.pt")
reader = easyocr.Reader(['en'])


def predict(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    results = model(img, conf=0.4, verbose=False)[0]

    # Run OCR on boxes that match TEXT_CLASS
    for box in results.boxes:
        cls_name = results.names[int(box.cls)]

        if cls_name == TEXT_CLASS:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = img[y1:y2, x1:x2]

            ocr_results = reader.readtext(crop)
            for (_, text, confidence) in ocr_results:
                print(f"[OCR] '{text}' (conf: {confidence:.2f})")

    # Draw predictions and show result
    annotated = results.plot()
    cv2.imshow("YOLO Prediction", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return results, annotated


# --- Run
predict(IMAGE_PATH)