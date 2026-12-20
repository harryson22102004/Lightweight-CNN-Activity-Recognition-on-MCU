"""Windowing and feature extraction for inertial sensor streams."""
from math import sqrt

def make_windows(samples, window_size=50, stride=25):
    if window_size < 2 or stride < 1:
        raise ValueError("window_size must be >=2 and stride >=1")
    if not samples or any(len(row) != 6 for row in samples):
        raise ValueError("samples must contain six values: accel xyz and gyro xyz")
    return [samples[i:i + window_size]
            for i in range(0, len(samples) - window_size + 1, stride)]

def extract_features(window):
    if not window:
        raise ValueError("window cannot be empty")
    result = []
    for axis in range(6):
        values = [float(row[axis]) for row in window]
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        result.extend([mean, sqrt(variance), min(values), max(values)])
    return result
