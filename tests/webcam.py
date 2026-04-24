"""
WEBCAM TEST — custom YOLO model with EasyOCR on text regions.

Press Q to quit, S to save a screenshot.
"""

import cv2
import easyocr
from ultralytics import YOLO

# --- Settings
TEXT_CLASS = "text"                 # Class name that triggers OCR
MODEL_PATH = "yolon11.pt"
model = YOLO(MODEL_PATH)
reader = easyocr.Reader(['en'])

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

        # If running each frame is troublesome add the following 
        # condition to the if statement: "frame_idx % 5 == 0"
        if cls_name == TEXT_CLASS:                 
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = frame[y1:y2, x1:x2]

            ocr_results = reader.readtext(crop)
            for (_, text, confidence) in ocr_results:
                # Draw OCR text above the bounding box
                cv2.putText(
                    frame,
                    f"{text} ({confidence:.2f})",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )
                print(f"[OCR] '{text}' (conf: {confidence:.2f})")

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