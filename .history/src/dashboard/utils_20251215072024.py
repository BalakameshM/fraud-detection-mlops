import os
from pathlib import Path

# We are updating the files inside src/dashboard/
utils_content = """
import os
import json
import pandas as pd
from pathlib import Path
import requests

# 1. Get the Project Root (Go up 3 levels from src/dashboard/utils.py)
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

# 2. Define Paths
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MONITORING_DIR = ROOT_DIR / "data" / "monitoring"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# 3. API URL (Crucial for Docker)
# If running in Docker, it uses the env var 'http://api:8000'
# If running locally, it defaults to 'http://localhost:8000'
API_URL = os.getenv("API_URL", "http://localhost:8000")

def api_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {"status": "error"}

def load_training_metrics():
    metrics_path = ARTIFACTS_DIR / "train_metrics.json"
    threshold_path = ARTIFACTS_DIR / "threshold.json"
    if not metrics_path.exists(): return None, None
    metrics = json.loads(metrics_path.read_text())
    threshold = {}
    if threshold_path.exists(): threshold = json.loads(threshold_path.read_text())
    return metrics, threshold

def load_drift_data():
    drift_path = MONITORING_DIR / "feature_drift.csv"
    summary_path = MONITORING_DIR / "drift_summary.json"
    if not drift_path.exists(): return None, None
    df = pd.read_csv(drift_path)
    summary = None
    if summary_path.exists(): summary = json.loads(summary_path.read_text())
    return df, summary

def load_validation_predictions():
    val_path = PROCESSED_DIR / "val_predictions.parquet"
    if not val_path.exists(): return None
    return pd.read_parquet(val_path)

def predict_single(row: dict):
    r = requests.post(f"{API_URL}/predict", json={"row": row}, timeout=5)
    r.raise_for_status()
    return r.json()
"""

# Write the file
Path("src/dashboard/utils.py").write_text(utils_content.strip())
print(" Updated src/dashboard/utils.py")