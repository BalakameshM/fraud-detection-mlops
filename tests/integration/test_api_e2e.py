# tests/integration/test_api_e2e.py
from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Dict, Any

import pytest
import requests


def _wait_for(url: str, timeout_s: int = 30) -> None:
    start = time.time()
    last_err = None
    while time.time() - start < timeout_s:
        try:
            r = requests.get(url, timeout=3)
            if r.status_code == 200:
                return
        except Exception as e:
            last_err = e
        time.sleep(0.5)
    raise RuntimeError(f"API not ready at {url}. Last error: {last_err}")


@pytest.fixture(scope="session")
def api_server():
    """
    Starts uvicorn in a subprocess for the duration of the test session.
    Uses CONFIG_PATH env var.
    """
    host = "127.0.0.1"
    port = "8001"  # use a test port so it doesn't clash with your manual run
    base_url = f"http://{host}:{port}"

    env = os.environ.copy()
    env.setdefault("CONFIG_PATH", "src/config/config.yaml")

    cmd = [
        sys.executable, "-m", "uvicorn",
        "src.api.main:app",
        "--host", host,
        "--port", port,
        "--log-level", "warning",
    ]

    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    try:
        _wait_for(f"{base_url}/health", timeout_s=30)
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_health(api_server: str):
    r = requests.get(f"{api_server}/health", timeout=5)
    assert r.status_code == 200
    data = r.json()
    assert data.get("status") in ("ok", "OK", "healthy")


def test_predict_single_row(api_server: str):
    """
    Minimal payload: your API should auto-fill missing columns and still respond.
    """
    payload: Dict[str, Any] = {
        "row": {
            "TransactionAmt": 123.45,
            "ProductCD": "W"
        }
    }

    r = requests.post(f"{api_server}/predict", json=payload, timeout=20)
    assert r.status_code == 200, r.text
    out = r.json()

    assert "proba" in out
    assert "pred" in out
    assert 0.0 <= float(out["proba"]) <= 1.0
    assert int(out["pred"]) in (0, 1)


def test_predict_batch(api_server: str):
    payload = {
        "rows": [
            {"TransactionAmt": 10.0, "ProductCD": "W"},
            {"TransactionAmt": 999.0, "ProductCD": "C"},
        ]
    }

    r = requests.post(f"{api_server}/predict_batch", json=payload, timeout=30)
    assert r.status_code == 200, r.text
    out = r.json()

    assert "results" in out
    assert isinstance(out["results"], list)
    assert len(out["results"]) == 2

    for item in out["results"]:
        assert 0.0 <= float(item["proba"]) <= 1.0
        assert int(item["pred"]) in (0, 1)
