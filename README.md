# Lightweight CNN Activity Recognition Prototype

A sensor-windowing and feature-extraction pipeline plus an optional compact 1-D CNN architecture for inertial activity recognition.

## What is implemented
- Validates six-channel accelerometer/gyroscope samples (accel XYZ + gyro XYZ).
- Builds overlapping fixed-length windows (default: 50 samples, stride 25).
- Extracts mean, standard deviation, minimum and maximum for each channel.
- Defines an optional small PyTorch 1-D CNN with six output classes.

## Install and test
```bash
pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
```

The model class is available as `activity_recognition.model.TinyActivityCNN`. Inputs are expected as tensors shaped `(batch, 6, timesteps)`.

Python 3.10+. This repository is a model and preprocessing prototype; it does not claim a model has been flashed to an MCU or benchmarked on physical hardware. Quantization and on-device deployment remain future work.
