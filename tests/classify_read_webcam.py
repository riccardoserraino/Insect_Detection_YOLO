"""
Webcam inference + text detection.
Classifies detected text into: bee, butterfly, ladybug.

Controls:
  Q  — quit
  S  — save screenshot
"""

import cv2
import easyocr
import numpy as np
from ultralytics import YOLO

CONF_THRESHOLD  = 0.25
TEXT_CLASS_NAME = "text"
DISPLAY_W, DISPLAY_H, PANEL_W = 640, 480, 250
OCR_EVERY_N_FRAMES = 10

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
    text("LIVE DETECTION", BLUE, scale=0.52, bold=True)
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
        gap(2)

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
    text("Q         quit", BLACK)
    text("S         save", BLACK)

    return panel


def draw_ocr_labels(annotated: np.ndarray, ocr_labels: list) -> np.ndarray:
    for box, _, insect_class in ocr_labels:
        x1, y1, x2, y2 = map(int, box)
        label = insect_class.upper()
        scale, thick = 1.2, 2
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.rectangle(annotated, (x1, y2 + 4), (x1 + w + 16, y2 + h + 14), (230, 230, 230), -1)
        cv2.rectangle(annotated, (x1, y2 + 4), (x1 + w + 16, y2 + h + 14), (180, 180, 180), 1)
        cv2.putText(annotated, label, (x1 + 8, y2 + h + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    return annotated


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam — check connection or camera index")

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  DISPLAY_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_H)

frame_idx       = 0
last_ocr_labels = []
last_detections = []

cv2.namedWindow("YOLO + OCR  [LIVE]", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLO + OCR  [LIVE]", DISPLAY_W + PANEL_W, DISPLAY_H)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results     = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
    annotated   = results.plot()
    class_names = model.names
    detections, ocr_inputs = [], []

    for box, cls_id, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
        class_name = class_names[int(cls_id)]
        detections.append((class_name, float(conf), None))
        if class_name.lower() == TEXT_CLASS_NAME:
            ocr_inputs.append(box)

    if frame_idx % OCR_EVERY_N_FRAMES == 0:
        ocr_labels = [(box, run_ocr_on_crop(frame, box), classify_text(run_ocr_on_crop(frame, box))) for box in ocr_inputs]

        ocr_idx, updated = 0, []
        for class_name, conf, _ in detections:
            ocr_class = None
            if class_name.lower() == TEXT_CLASS_NAME and ocr_idx < len(ocr_labels):
                ocr_class = ocr_labels[ocr_idx][2]
                ocr_idx += 1
            updated.append((class_name, conf, ocr_class))
        detections = updated

        last_ocr_labels = ocr_labels
        last_detections = detections
    else:
        detections = last_detections

    annotated = cv2.resize(draw_ocr_labels(annotated, last_ocr_labels), (DISPLAY_W, DISPLAY_H))
    combined  = np.hstack([annotated, draw_panel(last_detections, last_ocr_labels)])

    cv2.imshow("YOLO + OCR  [LIVE]", combined)

    key = cv2.waitKey(1) & 0xFF
    if cv2.getWindowProperty("YOLO + OCR  [LIVE]", cv2.WND_PROP_VISIBLE) < 1:
        break
    if key == ord("q"):
        break
    if key == ord("s"):
        fname = f"webcam_capture_{frame_idx:04d}.jpg"
        cv2.imwrite(fname, combined)
        print(f"Saved → {fname}")

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()
