"""
Headless video inference + text classification.
Saves annotated output to a video file.
Edit CONFIG below to set paths and parameters.
"""

import cv2
import easyocr
import numpy as np
from pathlib import Path
from ultralytics import YOLO


#  --- Config

VIDEO_IN   = "datasets/test/IMG_9197.mp4"
VIDEO_OUT  = "results/newsave.mp4"
MODEL_PATH = "weights/best_n2.pt"

CONF    = 0.4
EVERY_N = 5
IMGSZ   = 320

OUT_W, OUT_H = 600, 800
PANEL_W      = 260

TEXT_CLASS = "text"

INSECT_KEYWORDS = {
    "bee":       ["bee", "be", "bees", "ee"],
    "butterfly": ["butterfly", "but", "butt", "butter", "fly", "rfly"],
    "ladybug":   ["ladybug", "lady", "lad", "ladyb", "bug", "adybug"],
}


#  --- Helper

def classify(text: str) -> str:
    t = text.lower()
    for label, kws in INSECT_KEYWORDS.items():
        if any(k in t for k in kws):
            return label
    return "unknown"


def ocr_crop(frame: np.ndarray, box, reader, pad: int = 5) -> str:
    x1, y1, x2, y2 = map(int, box)
    h, w = frame.shape[:2]
    crop = frame[max(0, y1-pad):min(h, y2+pad), max(0, x1-pad):min(w, x2+pad)]
    return " ".join(reader.readtext(crop, detail=0)).strip() if crop.size else ""


#  --- Panel

def draw_panel(detections: list, ocr_labels: list) -> np.ndarray:
    panel  = np.full((OUT_H, PANEL_W, 3), 220, dtype=np.uint8)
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
        for i, (raw_text, insect_class) in enumerate(ocr_labels, 1):
            text(f"#{i} read:  '{raw_text}'", BLACK)
            text(f"    class: {insect_class.upper()}", BLACK)
            gap(4)
    else:
        text("No text detected", BLACK)

    return panel


#  --- Main

def run():
    Path(VIDEO_OUT).parent.mkdir(parents=True, exist_ok=True)

    cap   = cv2.VideoCapture(VIDEO_IN)
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        VIDEO_OUT,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (OUT_W + PANEL_W, OUT_H),
    )

    model  = YOLO(MODEL_PATH)
    reader = easyocr.Reader(["en"], gpu=False)

    print(f"Processing  : {VIDEO_IN}")
    print(f"Output      : {VIDEO_OUT}")
    print(f"Total frames: {total}  |  FPS: {fps:.1f}  |  Inference every {EVERY_N} frames\n")

    last      = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % EVERY_N == 0:
            results    = model(frame, conf=CONF, verbose=False, imgsz=IMGSZ)[0]
            annotated  = results.plot()
            detections = []
            ocr_labels = []

            for box, cls_id, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
                cls = model.names[int(cls_id)]
                if cls.lower() == TEXT_CLASS:
                    raw = ocr_crop(frame, box, reader)
                    ins = classify(raw)
                    ocr_labels.append((raw, ins))
                    detections.append((cls, float(conf), ins))
                else:
                    detections.append((cls, float(conf), None))

            vis  = cv2.resize(annotated, (OUT_W, OUT_H))
            last = np.hstack([vis, draw_panel(detections, ocr_labels)])

        if last is not None:
            writer.write(last)

        # progress every 100 frames
        if frame_idx % 100 == 0:
            print(f"  frame {frame_idx}/{total}  ({frame_idx/total*100:.1f}%)")

        frame_idx += 1

    cap.release()
    writer.release()
    print(f"\nDone — {frame_idx} frames written to {VIDEO_OUT}")


run()