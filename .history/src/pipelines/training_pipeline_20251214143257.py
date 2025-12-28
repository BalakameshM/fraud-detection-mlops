# src/pipelines/training_pipeline.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

from src.config.settings import load_settings
from src.models.train_xgb import TrainConfig, run_training
from src.models.model_utils import load_json


def _read_best_params(artifacts_dir: str) -> Dict[str, Any] | None:
    p = Path(artifacts_dir) / "best_params.json"
    if p.exists():
        return load_json(str(p))
    return None


def run_pipeline(config_path: str = "src/config/config.yaml") -> None:
    s = load_settings(config_path)

    # Allow tests to override data paths via env (integration-friendly)
    x_path = os.getenv("X_PATH", f"{s.processed_dir}/X_features.parquet")
    y_path = os.getenv("Y_PATH", f"{s.processed_dir}/y_target.parquet")

    cfg = TrainConfig(
        x_path=x_path,
        y_path=y_path,
        artifacts_dir=s.artifacts_dir,
        random_state=s.random_state,
        target_recall=getattr(s, "target_recall", 0.80),
        num_boost_round=getattr(s, "num_boost_round", 800),
        early_stopping_rounds=getattr(s, "early_stopping_rounds", 100),
        tree_method=getattr(s, "tree_method", "hist"),
    )

    # If Optuna best params exist, apply them
    best = _read_best_params(cfg.artifacts_dir)
    if best:
        # map optuna -> TrainConfig fields
        if "eta" in best:
            cfg.eta = float(best["eta"])
        if "max_depth" in best:
            cfg.max_depth = int(best["max_depth"])
        if "min_child_weight" in best:
            cfg.min_child_weight = int(best["min_child_weight"])
        if "subsample" in best:
            cfg.subsample = float(best["subsample"])
        if "colsample_bytree" in best:
            cfg.colsample_bytree = float(best["colsample_bytree"])
        if "gamma" in best:
            cfg.gamma = float(best["gamma"])
        if "reg_lambda" in best:
            cfg.reg_lambda = float(best["reg_lambda"])
        if "reg_alpha" in best:
            cfg.reg_alpha = float(best["reg_alpha"])
        if "num_boost_round" in best:
            cfg.num_boost_round = int(best["num_boost_round"])

    enable_mlflow = bool(getattr(s, "mlflow_enabled", True))
    mlflow_experiment = getattr(s, "mlflow_experiment", "fraud-detection")

    run_training(cfg, enable_mlflow=enable_mlflow, mlflow_experiment=mlflow_experiment)


if __name__ == "__main__":
    run_pipeline()
