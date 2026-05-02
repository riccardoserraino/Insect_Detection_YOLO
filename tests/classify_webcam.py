"""
Webcam inference.

Controls:
  Q        — quit
  S        — save current frame screenshot
"""

import cv2
from ultralytics import YOLO

model = YOLO("weights/best_n.pt")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam — check connection or camera index")

frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    annotated = model(frame, conf=0.25, verbose=False)[0].plot()
    cv2.imshow("Custom YOLO Test", annotated)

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
