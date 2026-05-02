
from ultralytics import YOLO

# --- Settings

BASE_WEIGHTS = "../weights/yolo/yolo11s.pt"
DATA         = "../datasets/InsectsFRE/data.yaml"      # change path to dataset.yaml path

EPOCHS       = 100
IMGSZ        = 640
BATCH        = 16
DEVICE       = "0"

# --- Optimization

OPTIMIZER    = "Adam"            # adaptive optimizer (fast convergence)
LR0          = 0.00034              # initial learning rate (most critical param)
LRF          = 0.01              # final LR = LR0 * LRF (controls decay)
MOMENTUM     = 0.91665             # smooth updates using past gradients
WEIGHT_DECAY = 0.00071              # penalize large weights (regularization)
WARMUP_EPOCHS = 2.9508                 # gradual warmup epochs
WARMUP_MOMENTUM = 0.7              # lower initial momentum during warmup

# --- Regularization / Model behavior

DROPOUT      = 0.01052             # helps prevent overfitting (esp. small datasets)

# --- Training behavior

PATIENCE     = 30                # early stop if no val improvement
AMP          = False              # mixed precision → faster + less VRAM
WORKERS      = 8                 # parallel dataloading (CPU dependent)
FREEZE       = 0                 # freeze backbone layers for fine-tuning

# --- Augmentation (mostly done in Roboflow, only keep mosaic)
HSV_H        = 0.0
HSV_S        = 0.0
HSV_V        = 0.0
FLIPLR       = 0.0
FLIPUD       = 0.0
MIXUP        = 0.0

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
    warmup_epochs=WARMUP_EPOCHS,
    warmup_momentum=WARMUP_MOMENTUM,


    dropout=DROPOUT,             # apply dropout in detection head

    patience=PATIENCE,
    amp=AMP,
    workers=WORKERS,
    freeze=FREEZE,

    # All augmentation off, except mosaic
    hsv_h=HSV_H, hsv_s=HSV_S, hsv_v=HSV_V,
    fliplr=FLIPLR, flipud=FLIPUD,
    mixup=MIXUP,

    close_mosaic=CLOSE_MOSAIC,   # turn off mosaic near end → better convergence

    seed=SEED,                   # reproducibility
    verbose=VERBOSE,
    save_period=SAVE_PERIOD,     # intermediate checkpoints
    plots=PLOTS,                 # saves loss/mAP curves in runs/

    name="train2",                   # change version name
    project="/results/results3",
)

print("\nDone Training.")
