"""
Video inference.

Controls:
  Q        — quit
  S        — save current frame screenshot
  SPACE    — pause / resume
"""

import cv2
from ultralytics import YOLO

VIDEO_PATH = "data/test/giuls.mp4"
model = YOLO("weights/yolo11/best_n.pt")

def predict_video(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

    frame_idx = 0
    paused = False
    annotated = None
    last_annotated = None

    cv2.namedWindow("YOLO Video", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("YOLO Video", 1600, 800)

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % 2 == 0:
                last_annotated = model(frame, conf=0.4, verbose=False)[0].plot()

            src = last_annotated.copy() if last_annotated is not None else frame
            annotated = cv2.resize(src, (1600, 800))
            cv2.imshow("YOLO Video", annotated)
            frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s") and annotated is not None:
            fname = f"video_frame_{frame_idx:04d}.jpg"
            cv2.imwrite(fname, annotated)
            print(f"Saved {fname}")
        elif key == ord(" "):
            paused = not paused
   
    cap.release()
    cv2.destroyAllWindows()


predict_video(VIDEO_PATH)
