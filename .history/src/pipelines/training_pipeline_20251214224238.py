# src/pipelines/training_pipeline.py
from __future__ import annotations

import os
from src.config.settings import load_settings
from src.models.train_xgb import TrainConfig, run_training


def run_pipeline(config_path: str = "src/config/config.yaml") -> None:
    """
    Orchestrates the end-to-end training pipeline.

    Responsibilities:
    - Load configuration
    - Resolve data paths (env override friendly)
    - Construct TrainConfig
    - Trigger model training

    NOTE:
    - Hyperparameter tuning (Optuna) is handled INSIDE train_xgb.py
    - This pipeline does NOT touch tuning logic
    """

    settings = load_settings(config_path)

    # Allow integration tests / CI to override paths
    x_path = os.getenv("X_PATH", f"{settings.processed_dir}/X_features.parquet")
    y_path = os.getenv("Y_PATH", f"{settings.processed_dir}/y_target.parquet")

    cfg = TrainConfig(
        x_path=x_path,
        y_path=y_path,
        artifacts_dir=settings.artifacts_dir,
        random_state=settings.random_state,
        target_recall=getattr(settings, "target_recall", 0.80),
        num_boost_round=getattr(settings, "num_boost_round", 800),
        early_stopping_rounds=getattr(settings, "early_stopping_rounds", 100),
        tree_method=getattr(settings, "tree_method", "hist"),
    )

    run_training(
        cfg,
        enable_mlflow=getattr(settings, "mlflow_enabled", True),
        mlflow_experiment=getattr(settings, "mlflow_experiment", "fraud-detection"),
    )


if __name__ == "__main__":
    run_pipeline()
