"""
Image inference + text classification.
Classifies detected text into: bee, butterfly, ladybug.

Controls:
  Q        — quit
  S        — save screenshot
"""

import cv2
import easyocr
import numpy as np
from ultralytics import YOLO

IMAGE_PATH      = "datasets/test/IMG_9206.JPG"
CONF_THRESHOLD  = 0.4
TEXT_CLASS_NAME = "text"
DISPLAY_W, DISPLAY_H, PANEL_W = 600, 800, 260

INSECT_KEYWORDS = {
    "bee":       ["bee", "be", "bees", "ee"],
    "butterfly": ["butterfly", "but", "butt", "butter", "butte", "butterf", "butterfl", "erfly", "terfly", "fly", "rfly"],
    "ladybug":   ["ladybug", "la", "lady", "lad", "ladyb", "ladybu", "ladybugg", "adybug", "adybu", "adyb", "bug"],
}

model  = YOLO("weights/best_n.pt")
reader = easyocr.Reader(["en"])


def classify_text(raw_text: str) -> str:
    text = raw_text.lower()
    for insect_class, keywords in INSECT_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return insect_class
    return "unknown"


def run_ocr_on_crop(img: np.ndarray, box, padding: int = 5) -> str:
    x1, y1, x2, y2 = map(int, box)
    h, w = img.shape[:2]
    crop = img[
        max(0, y1 - padding) : min(h, y2 + padding),
        max(0, x1 - padding) : min(w, x2 + padding),
    ]
    if crop.size == 0:
        return ""
    return " ".join(reader.readtext(crop, detail=0)).strip()


def draw_panel(detections: list, ocr_labels: list) -> np.ndarray:
    panel  = np.full((DISPLAY_H, PANEL_W, 3), 220, dtype=np.uint8)
    FONT   = cv2.FONT_HERSHEY_SIMPLEX
    MARGIN = 12
    y      = 0

    def gap(px=6):
        nonlocal y
        y += px

    def text(label, color=(0, 0, 0), scale=0.42, bold=False):
        nonlocal y
        cv2.putText(panel, label, (MARGIN, y), FONT, scale, color,
                    2 if bold else 1, cv2.LINE_AA)
        y += 20

    BLUE, L_BLUE, BLACK = (200, 80, 0), (255, 160, 80), (0, 0, 0)

    y = 28
    text("SUMMARY DETECTION", BLUE, scale=0.52, bold=True)
    gap(4)
    text("YOLO DETECTIONS", L_BLUE)
    gap(4)
    if detections:
        for class_name, conf, ocr_class in detections:
            label = f"{class_name}  {conf:.0%}"
            if ocr_class:
                label += f"  -> {ocr_class.upper()}"
            text(label, BLACK)
            gap(2)
    else:
        text("Nothing detected", BLACK)

    gap(6)
    text("OCR DETAILS", L_BLUE)
    gap(4)
    if ocr_labels:
        for i, (_, raw_text, insect_class) in enumerate(ocr_labels, 1):
            text(f"#{i} read:  '{raw_text}'", BLACK)
            text(f"    class: {insect_class.upper()}", BLACK)
            gap(4)
    else:
        text("No text detected", BLACK)

    y = DISPLAY_H - 44
    text("Q - quit", BLACK)
    text("S - save", BLACK)

    return panel


def predict(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    results     = model(img, conf=CONF_THRESHOLD, verbose=False)[0]
    annotated   = results.plot()
    class_names = model.names
    detections, ocr_labels = [], []

    for box, cls_id, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
        class_name = class_names[int(cls_id)]
        ocr_class  = None
        if class_name.lower() == TEXT_CLASS_NAME:
            raw_text  = run_ocr_on_crop(img, box)
            ocr_class = classify_text(raw_text)
            ocr_labels.append((box, raw_text, ocr_class))
        detections.append((class_name, float(conf), ocr_class))

    for box, _, insect_class in ocr_labels:
        x1, y1, x2, y2 = map(int, box)
        label = insect_class.upper()
        scale, thick = 2.5, 3
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.rectangle(annotated, (x1, y2 + 4), (x1 + w + 16, y2 + h + 14), (230, 230, 230), -1)
        cv2.rectangle(annotated, (x1, y2 + 4), (x1 + w + 16, y2 + h + 14), (180, 180, 180), 1)
        cv2.putText(annotated, label, (x1 + 8, y2 + h + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)

    annotated = cv2.resize(annotated, (DISPLAY_W, DISPLAY_H))
    combined  = np.hstack([annotated, draw_panel(detections, ocr_labels)])

    cv2.namedWindow("YOLO + OCR", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("YOLO + OCR", DISPLAY_W + PANEL_W, DISPLAY_H)
    cv2.imshow("YOLO + OCR", combined)

    while True:
        key = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty("YOLO + OCR", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("q"):
            break
        if key == ord("s"):
            fname = f"prediction_{image_path.split('/')[-1]}"
            cv2.imwrite(fname, combined)
            print(f"Saved → {fname}")

    cv2.destroyAllWindows()
    return results, combined


predict(IMAGE_PATH)
