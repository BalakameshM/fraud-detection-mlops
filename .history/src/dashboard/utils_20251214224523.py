import json
from pathlib import Path

ARTIFACTS_DIR = Path("artifacts")

def load_training_metrics():
    metrics_path = ARTIFACTS_DIR / "train_metrics.json"
    threshold_path = ARTIFACTS_DIR / "threshold.json"

    if not metrics_path.exists():
        raise FileNotFoundError("train_metrics.json not found")

    metrics = json.loads(metrics_path.read_text())

    threshold = {}
    if threshold_path.exists():
        threshold = json.loads(threshold_path.read_text())

    return metrics, threshold
