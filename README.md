# Insect Visual Detection

**Authors:** Riccardo Serraino, Giuliano Livi  

This project focuses on real-time insect detection using a fine-tuned **YOLOv11** model trained on a custom dataset.  
It detects 4 classes: **BEE**, **BUTTERFLY**, **LADYBUG**, and **TEXT**.  
When a **text** region is detected, **EasyOCR** is triggered to read it and re-classify the insect described.

---

## Pipeline

1. **Dataset** — custom labeled dataset in YOLO format (bee, butterfly, ladybug, text)
2. **Hyperparameter search** — automated tuning of YOLO training parameters
3. **Training** — fine-tuning YOLO on the custom dataset
4. **Export** — model exported to ONNX / engine format for deployment
5. **Inference** — single image or live webcam detection with optional OCR

---

## Project Structure

```
INSEC.../
│
├── datasets/
│   └── visual/
│       ├── train/
│       ├── valid/
│       ├── test/
│       ├── visual.yaml
│       └── README.dataset.txt
│
├── scripts/
│   ├── train.py               # Fine-tune YOLOv11 on custom dataset
│   ├── hyperparameters.py     # Automated hyperparameter search
│   ├── export_onnx.py         # Export model to ONNX format
│   └── export_engine.py       # Export model to TensorRT engine
│
├── tests/
│   ├── predict.py             # Single image inference + EasyOCR
│   ├── predict_visual.py      # Single image inference (no OCR)
│   ├── webcam.py              # Live webcam inference + EasyOCR
│   └── webcam_visual.py       # Live webcam inference (no OCR)
│
├── weights/                   # Trained model weights
├── venv/
├── requirements.txt
├── setup.sh
└── .gitignore
```

Note that: The dataset follows standard YOLO format, split into train / valid / test.

Classes defined in `version.yaml`: `BEE`, `BUTTERFLY`, `LADYBUG`, `TEXT`

---

## Setup (Linux)

```bash
cd path/to/your_folder
python3 -m venv venv
chmod +x setup.sh
./setup.sh
```

---

## Usage
**Note that**: the steps in the usage guide are simplified and starting modelection must be made running hyperparameter.py across several yolo model version and the final choice has to be carried out with respect to the real world application. 

### Hyperparameter Search
```bash
python3 scripts/hyperparameters.py
```

### Train
```bash
python3 scripts/train.py
```

### Inference — single image
```bash
python3 tests/predict.py
```

### Inference — live webcam
```bash
python3 tests/webcam.py
```

### Export
```bash
python3 scripts/export_onnx.py
python3 scripts/export_engine.py
```
