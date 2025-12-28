# tests/smoke/test_smoke_training.py
from pathlib import Path
import pandas as pd
import numpy as np

from src.models.train_xgb import TrainConfig, run_training

def test_smoke_train_xgb(tmp_path):
    # create tiny synthetic dataset
    n = 200
    X = pd.DataFrame({
        "f1": np.random.randn(n),
        "f2": np.random.randn(n),
        "f3": np.random.randn(n),
    })
    y = pd.DataFrame({"isFraud": (X["f1"] + X["f2"] > 0.5).astype(int)})

    x_path = tmp_path / "X.parquet"
    y_path = tmp_path / "y.parquet"
    X.to_parquet(x_path, index=False)
    y.to_parquet(y_path, index=False)

    artifacts = tmp_path / "artifacts"
    cfg = TrainConfig(
        x_path=str(x_path),
        y_path=str(y_path),
        artifacts_dir=str(artifacts),
        num_boost_round=50,
        early_stopping_rounds=10,
    )

    run_training(cfg, enable_mlflow=False)

    assert (artifacts / "model.json").exists()
    assert (artifacts / "threshold.json").exists()
    assert (artifacts / "train_metrics.json").exists()
