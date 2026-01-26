
# Deepfake Video Detection (Xception + LSTM)

## Pipeline
Video → Frames → Face Crop → Xception (Spatial) → LSTM (Temporal) → Prediction

## Model
- XceptionNet for spatial artifact extraction
- LSTM for temporal inconsistency modeling

## Training
python train.py

## Inference
python inference.py
