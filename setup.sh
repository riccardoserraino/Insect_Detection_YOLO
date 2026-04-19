#!/bin/bash
set -e

# 1. Create virtual environment
python -m venv venv
 
# 2. Activate it
source venv/bin/activate
 
# 3. Install all dependencies
pip install --upgrade pip
pip install -r requirements.txt
 
# 4. Verify YOLO installed correctly
python -c "from ultralytics import YOLO; print('YOLO OK')"
 
# 5. Verify GPU (if you have one)
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
