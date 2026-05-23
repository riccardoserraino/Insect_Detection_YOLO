from ultralytics import YOLO

# --- Base model
BASE_WEIGHTS = "../weights/yolo11/yolo11s.pt"
DATA = "../datasets/version_11/version_f1/data.yaml"

model = YOLO(BASE_WEIGHTS)

# --- Search space
search_space = {

    # --- Learning rate
    "lr0": (1e-5, 1e-2),
    "lrf": (0.01, 0.2),

    # --- Optimization behavior
    "momentum": (0.85, 0.97),
    "weight_decay": (1e-5, 1e-3),

    # --- Warmup
    "warmup_epochs": (0.0, 5.0),
    "warmup_momentum": (0.7, 0.95),

    # --- Regularization
    "dropout": (0.0, 0.3),
}

# --- Tuning execution
results = model.tune(
    data=DATA,

    # Better compromise
    epochs=45,
    iterations=4,

    # Early stopping
    patience=10,

    space=search_space,

    optimizer="Adam",

    # Augmentations off
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    fliplr=0.0,
    mosaic=0.0,

    plots=True,
    save=True,
    val=True,

    amp=False,

    seed = 42,

    device="cpu",

    name="tune_exp",
    project="../results/results4",

    resume=True,
    verbose=True,
)

print("\nDone tuning.")