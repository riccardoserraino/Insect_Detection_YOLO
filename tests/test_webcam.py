"""
WEBCAM TEST — pretrained COCO weights (no training needed)
Detects 80 common objects to verify your webcam pipeline works.

Run this BEFORE training to confirm everything is set up correctly.
Press Q to quit, S to save a screenshot.
"""
import cv2
from ultralytics import YOLO

# Downloads yolo11n.pt automatically on first run (~6MB)
model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam — check it is connected and not in use")

print("Webcam running with COCO pretrained weights")
print("You should see boxes around: person, bottle, chair, phone, cup, etc.")
print("Press Q to quit, S to save screenshot")

frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4, verbose=False)[0]
    annotated = results.plot()  # draws boxes + labels automatically

    cv2.putText(annotated, "PRETRAINED TEST — Q=quit  S=save",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imshow("Pretrained COCO Test", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("s"):
        fname = f"test_screenshot_{frame_idx:04d}.jpg"
        cv2.imwrite(fname, annotated)
        print(f"Saved {fname}")

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()