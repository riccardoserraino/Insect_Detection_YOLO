"""
WEBCAM TEST — custom YOLO insect model
Tests your trained/fine-tuned detector on live webcam feed.

Run this AFTER training to verify real-world performance.
Press Q to quit, S to save a screenshot.
"""

import cv2
from ultralytics import YOLO

# --- Load YOUR model (change path if needed)

MODEL_PATH = "yolon11.pt"
model = YOLO(MODEL_PATH)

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
    annotated = results.plot()

    # --- Overlay info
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