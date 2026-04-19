"""
WEBCAM VALIDATION
Runs both Model A (visual) and Model B (text + OCR) live on your webcam.

Controls:
  Q — quit
  S — save screenshot
"""
import cv2
import easyocr
from ultralytics import YOLO

# ── Config ──────────────────────────────────────────────────────────────────
VISUAL_MODEL = "weights/insect_visual.pt"
TEXT_MODEL   = "weights/insect_text.pt"
CONF         = 0.5   # detection confidence threshold

# OCR keyword → class mapping (add synonyms)
KEYWORDS = {
    "bee":        "bee",
    "ape":        "bee",          # Italian: "ape" = bee
    "butterfly":  "butterfly",
    "farfalla":   "butterfly",    # Italian
    "ladybug":    "ladybug",
    "lady bug":   "ladybug",
    "coccinella": "ladybug",      # Italian
}

# Box colors per class (BGR)
COLORS = {
    "bee":       (0, 200, 255),   # amber-ish
    "butterfly": (255, 100, 0),   # blue
    "ladybug":   (0, 0, 220),     # red
    "text":      (80, 255, 180),  # green for text boxes
}


def ocr_classify(text: str) -> str:
    """Map raw OCR text to an insect class name."""
    text = text.lower()
    for kw, cls in KEYWORDS.items():
        if kw in text:
            return cls
    return "unknown"


def draw_box(frame, x1, y1, x2, y2, label, color):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    # label background
    cv2.rectangle(frame, (x1, y1 - 22), (x1 + len(label) * 9, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)


def main():
    print("Loading models...")
    visual_model = YOLO(VISUAL_MODEL)
    text_model   = YOLO(TEXT_MODEL)
    reader       = easyocr.Reader(["en", "it"], gpu=False)  # add languages as needed

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam (index 0)")

    print("Webcam running — press Q to quit, S to save screenshot")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Model A: visual insect detection ────────────────────────────
        vis_res = visual_model(frame, conf=CONF, verbose=False)[0]
        for box in vis_res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_name = visual_model.names[int(box.cls)]
            conf_val = float(box.conf)
            color    = COLORS.get(cls_name, (200, 200, 200))
            draw_box(frame, x1, y1, x2, y2, f"{cls_name} {conf_val:.2f}", color)

        # ── Model B: text detection + OCR (every 5 frames for speed) ────
        if frame_idx % 5 == 0:
            txt_res = text_model(frame, conf=CONF, verbose=False)[0]
            for box in txt_res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                if crop.size == 0:
                    continue
                ocr_out     = reader.readtext(crop, detail=0)
                raw_text    = " ".join(ocr_out)
                insect_cls  = ocr_classify(raw_text)
                label       = f"TEXT > {insect_cls} | {raw_text[:18]}"
                draw_box(frame, x1, y1, x2, y2, label, COLORS["text"])

        frame_idx += 1

        # ── HUD overlay ─────────────────────────────────────────────────
        cv2.putText(frame, "INSECT DETECTOR  |  Q=quit  S=save",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("Insect Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            fname = f"screenshot_{frame_idx:04d}.jpg"
            cv2.imwrite(fname, frame)
            print(f"Saved {fname}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
