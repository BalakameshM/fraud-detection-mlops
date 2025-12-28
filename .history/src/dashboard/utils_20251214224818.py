import json
from pathlib import Path
import requests

ARTIFACTS_DIR = Path("artifacts")
API_URL = "http://localhost:8000"


def api_health():
    r = requests.get(f"{API_URL}/health", timeout=3)
    r.raise_for_status()
    return r.json()


def load_training_metrics():
    metrics_path = ARTIFACTS_DIR / "train_metrics.json"
    threshold_path = ARTIFACTS_DIR / "threshold.json"

    if not metrics_path.exists():
        raise FileNotFoundError("train_metrics.json not found. Run training pipeline first.")

    metrics = json.loads(metrics_path.read_text())

    threshold = {}
    if threshold_path.exists():
        threshold = json.loads(threshold_path.read_text())

    return metrics, threshold
