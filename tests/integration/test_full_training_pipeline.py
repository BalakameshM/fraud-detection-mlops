import os
from pathlib import Path
import numpy as np
import pandas as pd

from src.pipelines.training_pipeline import run_pipeline


def test_full_training_pipeline(tmp_path, monkeypatch):
    # --- tiny synthetic data ---
    n = 400
    rng = np.random.RandomState(42)

    X = pd.DataFrame({
        "f1": rng.randn(n),
        "f2": rng.randn(n),
        "f3": rng.randn(n),
    })
    y = pd.DataFrame({"isFraud": ((X["f1"] + 0.7 * X["f2"]) > 0.4).astype(int)})

    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    x_path = processed / "X_features.parquet"
    y_path = processed / "y_target.parquet"
    X.to_parquet(x_path, index=False)
    y.to_parquet(y_path, index=False)

    # --- temp artifacts dir ---
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    # --- temp config.yaml ---
    cfg_dir = tmp_path / "src" / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "config.yaml"

    cfg_path.write_text(
    f"""
data:
  silver_s3_prefix: "s3://dummy/ignored"   # not used in this integration test
  max_files: 5
  max_rows_per_file: 50000
  random_state: 42

paths:
  interim_preprocessed: "{(tmp_path / 'data' / 'interim' / 'preprocessed.parquet').as_posix()}"
  processed_dir: "{processed.as_posix()}"
  artifacts_dir: "{artifacts.as_posix()}"

mlflow:
  enabled: false
  experiment: "fraud-detection"
""".strip()
)

    # env override for pipeline (optional but makes it bulletproof)
    monkeypatch.setenv("X_PATH", str(x_path))
    monkeypatch.setenv("Y_PATH", str(y_path))

    # --- run ---
    run_pipeline(str(cfg_path))

    # --- assert artifacts exist ---
    assert (artifacts / "model.json").exists()
    assert (artifacts / "threshold.json").exists()
    assert (artifacts / "train_metrics.json").exists()
