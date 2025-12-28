# src/tracking/mlflow_utils.py
from __future__ import annotations
import os

def set_tracking_uri_default():
    # keeps MLflow stable and avoids sqlite noise
    os.environ.setdefault("MLFLOW_TRACKING_URI", "file:./mlruns")