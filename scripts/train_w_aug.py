"""
TRAINING WITH CUSTOM AUGMENTATION SETTINGS
Shows all augmentation knobs you can turn in YOLO.

For most cases just use train_visual.py — this file is for when
you want to tune augmentation after seeing your first results.
"""
from ultralytics import YOLO


def train_with_augmentation():
    model = YOLO("yolo11n.pt")

    model.train(
        data="datasets/visual.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        name="insect_visual_augmented",
        project="runs/visual",

        # ── Geometric augmentation ──────────────────────────────
        degrees=10.0,       # random rotation ±10 degrees (0 = off)
        translate=0.1,      # random translation ±10% of image size
        scale=0.5,          # random scale ±50%
        shear=2.0,          # random shear ±2 degrees
        perspective=0.0,    # perspective warp (keep 0 for flat images)
        flipud=0.0,         # vertical flip probability (0 = off for insects)
        fliplr=0.5,         # horizontal flip probability (0.5 = 50% chance)

        # ── Color / pixel augmentation ──────────────────────────
        hsv_h=0.015,        # hue shift (fraction of 180)
        hsv_s=0.7,          # saturation multiplier range
        hsv_v=0.4,          # brightness multiplier range

        # ── Advanced mixing ─────────────────────────────────────
        mosaic=1.0,         # mosaic probability (1.0 = always on, 0 = off)
        mixup=0.1,          # mixup probability (0.1 = 10% of batches)
        copy_paste=0.1,     # copy-paste probability

        # ── Erasing ─────────────────────────────────────────────
        erasing=0.4,        # random erase probability

        # ── When to turn things OFF ──────────────────────────────
        # Set mosaic=0.0 if your objects are always centered
        # Set flipud=0.0 for insects (upside-down bees look wrong)
        # Set mixup=0.0 if you have very few images (< 100 per class)
        # Reduce degrees if your insects are always upright
    )


if __name__ == "__main__":
    train_with_augmentation()