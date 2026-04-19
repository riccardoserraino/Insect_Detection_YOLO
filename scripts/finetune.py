"""
FINE-TUNING SCRIPT
Loads an already-trained model and continues training.

When to fine-tune instead of retrain:
  - You added more images to an existing class
  - Model confuses two classes — add harder examples and fine-tune
  - You want to squeeze out a few more mAP points
  - You added a NEW class to the dataset

Fine-tuning tips:
  - Use fewer epochs (10-30 is usually enough)
  - Use a lower learning rate (lr0=0.001 instead of default 0.01)
  - Make sure your dataset.yaml still points to the right folders
"""
from ultralytics import YOLO


def finetune_visual():
    """Fine-tune Model A — visual insect detector."""
    # Load YOUR trained model, not the pretrained one
    model = YOLO("weights/insect_visual.pt")

    model.train(
        data="datasets/visual.yaml",
        epochs=20,          # much fewer than initial training
        imgsz=640,
        batch=16,
        lr0=0.001,          # lower learning rate — gentle adjustment
        name="insect_visual_ft",
        project="runs/visual",
        device=0,
    )
    print("Fine-tuning complete.")


def finetune_text():
    """Fine-tune Model B — text region detector."""
    model = YOLO("weights/insect_text.pt")

    model.train(
        data="datasets/text.yaml",
        epochs=20,
        imgsz=640,
        batch=16,
        lr0=0.001,
        name="insect_text_ft",
        project="runs/text",
        device=0,
    )
    print("Fine-tuning complete.")


if __name__ == "__main__":
    finetune_visual()
    # finetune_text()   # uncomment to also fine-tune the text model
