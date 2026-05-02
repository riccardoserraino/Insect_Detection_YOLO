"""
Video inference + text classification.
Classifies detected text into: bee, butterfly, ladybug.

Controls:
  Q        — quit
  S        — save frame
  SPACE    — pause/resume
"""

import cv2
import easyocr
import numpy as np
from ultralytics import YOLO

VIDEO_PATH      = "datasets/test/IMG_9221.mp4"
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
        max(0, y1 - padding):min(h, y2 + padding),
        max(0, x1 - padding):min(w, x2 + padding),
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
    text("Q - quit", BLACK)
    text("S - save", BLACK)
    text("SPACE - pause/resume", BLACK)

    return panel


def predict_video(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)

    frame_idx    = 0
    paused       = False
    last_combined = None

    cv2.namedWindow("YOLO + OCR", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("YOLO + OCR", DISPLAY_W + PANEL_W, DISPLAY_H)

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % 10 == 0:
                results     = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
                annotated   = results.plot()
                class_names = model.names
                detections, ocr_labels = [], []

                for box, cls_id, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
                    class_name = class_names[int(cls_id)]
                    ocr_class  = None
                    if class_name.lower() == TEXT_CLASS_NAME:
                        raw_text  = run_ocr_on_crop(frame, box)
                        ocr_class = classify_text(raw_text)
                        ocr_labels.append((box, raw_text, ocr_class))
                    detections.append((class_name, float(conf), ocr_class))

                for box, _, insect_class in ocr_labels:
                    x1, y1, x2, y2 = map(int, box)
                    label = insect_class.upper()
                    scale, thick = 1.0, 2
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
                    cv2.rectangle(annotated, (x1, y2 + 4), (x1 + w + 16, y2 + h + 14), (230, 230, 230), -1)
                    cv2.putText(annotated, label, (x1 + 8, y2 + h + 6),
                                cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)

                last_combined = np.hstack([cv2.resize(annotated, (DISPLAY_W, DISPLAY_H)), draw_panel(detections, ocr_labels)])

            cv2.imshow("YOLO + OCR", last_combined.copy() if last_combined is not None else cv2.resize(frame, (DISPLAY_W + PANEL_W, DISPLAY_H)))
            frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s") and last_combined is not None:
            fname = f"frame_{frame_idx:04d}.jpg"
            cv2.imwrite(fname, last_combined)
            print(f"Saved {fname}")
        elif key == ord(" "):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()


predict_video(VIDEO_PATH)
