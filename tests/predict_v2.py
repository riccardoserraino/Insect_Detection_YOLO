"""
Quick inference with YOLO + EasyOCR on image or video.
Detects TEXT -> runs OCR -> maps to bee / butterfly / ladybug.
"""

import cv2
import easyocr
from ultralytics import YOLO
from difflib import get_close_matches


# --- Settings
IMAGE_PATH   = "test.jpg"
VIDEO_PATH   = "video.mp4"
TEXT_CLASS   = "TEXT"

TARGET_WORDS = ["bee", "butterfly", "ladybug"]

MODE         = "image"           # "image" or "video"

# --- Load model & OCR reader
model = YOLO("runs/visual/weights/best.pt")
reader = easyocr.Reader(['en'])


# --- Utility functions
def match_word(text):
    text = text.lower()
    matches = get_close_matches(text, TARGET_WORDS, n=1, cutoff=0.5)
    return matches[0] if matches else None


def process_frame(img):
    results = model(img, conf=0.4, verbose=False)[0]

    for box in results.boxes:
        cls_name = results.names[int(box.cls)]

        if cls_name == TEXT_CLASS:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = img[y1:y2, x1:x2]

            ocr_results = reader.readtext(crop)

            for (_, text, confidence) in ocr_results:
                matched = match_word(text)

                print(f"[OCR raw] '{text}' → matched: {matched} (conf: {confidence:.2f})")

                if matched:
                    cv2.putText(img, matched, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    return results.plot()


# --- Processing functions
def predict_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    annotated = process_frame(img)

    cv2.imshow("YOLO Prediction", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Could not open video")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated = process_frame(frame)

        cv2.imshow("YOLO Video", annotated)

        # press q to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# --- Entrypoint
if MODE == "image":
    predict_image(IMAGE_PATH)
elif MODE == "video":
    predict_video(VIDEO_PATH)
else:
    raise ValueError(f"Unknown MODE: '{MODE}'. Use 'image' or 'video'.")