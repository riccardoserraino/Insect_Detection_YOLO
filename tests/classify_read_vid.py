"""
Video inference + text classification.
Classifies detected text into: bee, butterfly, ladybug.
EasyOCR runs in a background thread — no video delay.

Controls:
  Q        — quit
  S        — save frame
  SPACE    — pause/resume
"""

import cv2
import easyocr
import numpy as np
import threading
from ultralytics import YOLO

VIDEO_PATH      = "datasets/test/IMG_9221.mp4"
CONF_THRESHOLD  = 0.4
TEXT_CLASS_NAME = "text"
DISPLAY_W, DISPLAY_H, PANEL_W = 600, 800, 260
EVERY_YOLO = 2

INSECT_KEYWORDS = {
    "bee":       ["bee", "be", "bees", "ee"],
    "butterfly": ["butterfly", "but", "butt", "butter", "butte", "butterf", "butterfl", "erfly", "terfly", "fly", "rfly"],
    "ladybug":   ["ladybug", "la", "lady", "lad", "ladyb", "ladybu", "ladybugg", "adybug", "adybu", "adyb", "bug"],
}

model  = YOLO("weights/best_n2.pt")
reader = easyocr.Reader(["en"], gpu=False)


#  --- OCR Thread 

class OCRWorker:
    """
    Runs EasyOCR in a background thread.
    Main loop submits crops via submit() and reads
    results via get_latest() without ever blocking.
    """
    def __init__(self):
        self._lock        = threading.Lock()
        self._pending     = None   # next crop+box to process
        self._latest      = []     # last finished OCR results
        self._running     = True
        self._thread      = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, text_boxes: list):
        """Submit a new frame + list of text boxes. Drops if busy."""
        with self._lock:
            self._pending = (frame.copy(), text_boxes)

    def get_latest(self) -> list:
        """Return latest OCR results (box, raw_text, insect_class)."""
        with self._lock:
            return self._latest

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            job = None
            with self._lock:
                if self._pending is not None:
                    job, self._pending = self._pending, None

            if job is None:
                threading.Event().wait(0.01)  # idle sleep 10ms
                continue

            frame, text_boxes = job
            results = []
            for box in text_boxes:
                raw_text     = run_ocr_on_crop(frame, box)
                insect_class = classify_text(raw_text)
                results.append((box, raw_text, insect_class))

            with self._lock:
                self._latest = results


#  --- Helpers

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


#  --- Predict

def predict_video(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)

    ocr_worker    = OCRWorker()
    frame_idx     = 0
    paused        = False
    last_combined = None

    cv2.namedWindow("YOLO + OCR", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("YOLO + OCR", DISPLAY_W + PANEL_W, DISPLAY_H)

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % EVERY_YOLO == 0:
                results     = model(frame, conf=CONF_THRESHOLD, verbose=False, imgsz=320)[0]
                annotated   = results.plot()
                class_names = model.names
                detections  = []
                text_boxes  = []

                for box, cls_id, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
                    class_name = class_names[int(cls_id)]
                    detections.append((class_name, float(conf), None))
                    if class_name.lower() == TEXT_CLASS_NAME:
                        text_boxes.append(box)

                # submit text crops to background thread — non-blocking
                if text_boxes:
                    ocr_worker.submit(frame, text_boxes)

                # read latest OCR result 
                ocr_labels = ocr_worker.get_latest()

                # match OCR results back to detections for panel display
                ocr_map = {tuple(map(int, b)): (r, c) for b, r, c in ocr_labels}
                detections_with_ocr = []
                for class_name, conf, _ in detections:
                    ocr_class = None
                    if class_name.lower() == TEXT_CLASS_NAME:
                        for box in text_boxes:
                            key = tuple(map(int, box))
                            if key in ocr_map:
                                ocr_class = ocr_map[key][1]
                    detections_with_ocr.append((class_name, conf, ocr_class))

                last_combined = np.hstack([
                    cv2.resize(annotated, (DISPLAY_W, DISPLAY_H)),
                    draw_panel(detections_with_ocr, ocr_labels),
                ])

            if last_combined is not None:
                cv2.imshow("YOLO + OCR", last_combined)

            frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            ocr_worker.stop()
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