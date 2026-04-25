"""
train.py — train or fine-tune the YOLO visual insect detector.
"""

from ultralytics import YOLO

# --- Settings

BASE_WEIGHTS = "yolo11n.pt"      # or "weights/visual_best.pt" for fine-tuning
DATA         = "datasets/dataset.yaml"      # change path to dataset.yaml path

EPOCHS       = 1
IMGSZ        = 640
BATCH        = 16
DEVICE       = "0"

# --- Optimization

OPTIMIZER    = "Adam"            # adaptive optimizer (fast convergence)
LR0          = 1e-3              # initial learning rate (most critical param)
LRF          = 0.01              # final LR = LR0 * LRF (controls decay)
MOMENTUM     = 0.937             # smooth updates using past gradients
WEIGHT_DECAY = 5e-4              # penalize large weights (regularization)

# --- Regularization / Model behavior

DROPOUT      = 0.1               # helps prevent overfitting (esp. small datasets)

# --- Training behavior

PATIENCE     = 10                # early stop if no val improvement
AMP          = True              # mixed precision → faster + less VRAM
WORKERS      = 8                 # parallel dataloading (CPU dependent)
FREEZE       = 0                 # freeze backbone layers for fine-tuning

# --- Augmentation scheduling

CLOSE_MOSAIC = 10                # disable mosaic in last N epochs (stabilize training)

# --- Reproducibility & logging

SEED         = 42                # ensures reproducible results
VERBOSE      = True              # print detailed training logs
SAVE_PERIOD  = 10                # save checkpoints every N epochs
PLOTS        = True              # save training curves (loss, mAP, etc.)

# ---

model = YOLO(BASE_WEIGHTS)

model.train(
    data=DATA,
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    device=DEVICE,

    optimizer=OPTIMIZER,
    lr0=LR0,
    lrf=LRF,
    momentum=MOMENTUM,
    weight_decay=WEIGHT_DECAY,

    dropout=DROPOUT,             # apply dropout in detection head

    patience=PATIENCE,
    amp=AMP,
    workers=WORKERS,
    freeze=FREEZE,

    close_mosaic=CLOSE_MOSAIC,   # turn off mosaic near end → better convergence

    seed=SEED,                   # reproducibility
    verbose=VERBOSE,
    save_period=SAVE_PERIOD,     # intermediate checkpoints
    plots=PLOTS,                 # saves loss/mAP curves in runs/

    name="v2",                   # change version name
    project="runs",
)

print("Done.")
print("Best weights → runs/v2/weights/best.pt")     # change version name
