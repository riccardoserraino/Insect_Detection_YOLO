"""
hyperparameters.py — realistic hyperparameter tuning for YOLO insect detector
"""

from ultralytics import YOLO

# --- Base model

BASE_WEIGHTS = "yolo11n.pt"
DATA         = "datasets/dataset.yaml"  # change path to dataset.yaml path

model = YOLO(BASE_WEIGHTS)

# --- Search space

search_space = {

    # --- Learning rate
    "lr0": (1e-5, 5e-3),         # wide range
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
    epochs=40,              # shorter runs → faster exploration
    iterations=100,         # increase if gpus available
    space=search_space,

    optimizer="Adam",       # fixed

    plots=True,             # visualize tuning evolution
    save=True,              # save best configs
    val=True,               # evaluate each trial

    device="0",
    name="tune_v2_exp",     # if new experiment change version

    resume=True,            # continue if interrupted
)