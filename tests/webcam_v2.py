"""
WEBCAM TEST — custom YOLO model with EasyOCR on text regions.
Press Q to quit, S to save a screenshot.
"""

import cv2
import easyocr
from ultralytics import YOLO
from difflib import get_close_matches

# --- Settings
TEXT_CLASS = "text"
MODEL_PATH = "yolon11.pt"

TARGET_WORDS = ["bee", "butterfly", "ladybug"]

model = YOLO(MODEL_PATH)
reader = easyocr.Reader(['en'])


def match_word(text):
    text = text.lower()
    matches = get_close_matches(text, TARGET_WORDS, n=1, cutoff=0.5)
    return matches[0] if matches else None


# --- Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam — check connection or camera index")

print("Custom model webcam running")
print("Press Q to quit, S to save screenshot")

frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Can't receive frame")
        break

    # --- Inference
    results = model(frame, conf=0.25, verbose=False)[0]

    # --- OCR on text regions
    for box in results.boxes:
        cls_name = results.names[int(box.cls)]

        # Optional: reduce OCR load
        # if cls_name == TEXT_CLASS and frame_idx % 5 == 0:

        if cls_name == TEXT_CLASS:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = frame[y1:y2, x1:x2]

            # --- Improve OCR input (important)
            crop = cv2.resize(crop, None, fx=2, fy=2)

            ocr_results = reader.readtext(crop)

            for (_, text, confidence) in ocr_results:

                # --- Ignore weak OCR
                if confidence < 0.3:
                    continue

                matched = match_word(text)

                print(f"[OCR raw] '{text}' → matched: {matched} (conf: {confidence:.2f})")

                display_text = matched if matched else text

                # Draw result
                cv2.putText(
                    frame,
                    f"{display_text}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if matched else (0, 255, 255),
                    2
                )

    # --- Draw YOLO boxes + overlay info
    annotated = results.plot()

    cv2.putText(
        annotated,
        "CUSTOM MODEL TEST — Q=quit  S=save",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    cv2.imshow("Custom YOLO Test", annotated)

    # --- Controls
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("s"):
        fname = f"custom_test_{frame_idx:04d}.jpg"
        cv2.imwrite(fname, annotated)
        print(f"Saved {fname}")

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()