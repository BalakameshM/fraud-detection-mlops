# Shared helpers for dashboard pages
import os
import requests
import pandas as pd

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def api_health():
    r = requests.get(f"{API_URL}/health", timeout=10)
    r.raise_for_status()
    return r.json()


def predict_single(row: dict):
    r = requests.post(
        f"{API_URL}/predict",
        json={"row": row},
        timeout=30
    )
    r.raise_for_status()
    return r.json()


def predict_batch(df: pd.DataFrame):
    r = requests.post(
        f"{API_URL}/predict_batch",
        json={"rows": df.to_dict(orient="records")},
        timeout=60
    )
    r.raise_for_status()
    return r.json()
