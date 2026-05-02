from ultralytics import YOLO

# --- Base model

BASE_WEIGHTS = "../weights/yolo/yolo11n.pt"
DATA         = "../datasets/InsectsFRE/data.yaml"  # change path to dataset.yaml path

model = YOLO(BASE_WEIGHTS)

# --- Search space

search_space = {

    # --- Learning rate
    "lr0": (1e-5, 1e-2),         
    "lrf": (0.01, 0.2),          # final LR fraction

    # --- Optimization behavior
    "momentum": (0.85, 0.97),    # typical stable range
    "weight_decay": (1e-5, 1e-3),

    # --- Warmup
    "warmup_epochs": (0.0, 5.0),
    "warmup_momentum": (0.7, 0.95),

    # --- Regularization
    "dropout": (0.0, 0.3),       # helps small datasets
}

# --- Tuning execution

results = model.tune(
    data=DATA,
    epochs=10,             # shorter runs → faster exploration
    iterations=25,         # increase if gpus available
    space=search_space,

    optimizer="Adam",       # fixed

    # Augmentations off (already done in Roboflow)
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    fliplr=0.0, mosaic=0.0,

    plots=True,             # visualize tuning evolution
    save=True,              # save best configs
    val=True,               # evaluate each trial

    amp=False,

    device="1",
    name="tune_exp",     # if new experiment change version
    project="/results/results2",

    resume=True,            # continue if interrupted
    verbose=True,
)

print("\nDone tuning.")
