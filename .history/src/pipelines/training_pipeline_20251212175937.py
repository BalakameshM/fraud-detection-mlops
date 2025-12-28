# src/pipelines/training_pipeline.py
from __future__ import annotations

from pathlib import Path

from src.config.settings import load_settings
from src.tracking.mlflow_utils import set_tracking_uri_default

# reuse your existing modules
from src.data.preprocess import PreprocessConfig, run as run_preprocess
from src.data.features import FeatureConfig, run as run_features
from src.models.train_xgb import TrainConfig, run_training


def run_pipeline():
    s = load_settings("src/config/config.yaml")
    set_tracking_uri_default()

    # -----------------------------
    # 1) Preprocess (silver -> interim)
    # -----------------------------
    preprocess_cfg = PreprocessConfig(
        s3_silver_prefix=s.silver_s3_prefix,
        out_path=s.interim_preprocessed,
        max_files=s.max_files,
        max_rows_per_file=s.max_rows_per_file,
        random_state=s.random_state,
    )
    run_preprocess(preprocess_cfg)

    # -----------------------------
    # 2) Features (interim -> X/y + preprocess artifact + feature_names)
    # -----------------------------
    feat_cfg = FeatureConfig(
        in_path=s.interim_preprocessed,
        out_dir=s.processed_dir,
        artifacts_dir=s.artifacts_dir,
        feature_version="v1",
    )
    run_features(feat_cfg, enable_mlflow=s.mlflow_enabled, mlflow_experiment=s.mlflow_experiment)

    # -----------------------------
    # 3) Train model (X/y -> model + threshold + metrics + MLflow)
    # -----------------------------
    train_cfg = TrainConfig(
        x_path=f"{s.processed_dir}/X_features.parquet",
        y_path=f"{s.processed_dir}/y_target.parquet",
        artifacts_dir=s.artifacts_dir,
        random_state=s.random_state,
    )
    run_training(train_cfg, enable_mlflow=s.mlflow_enabled, mlflow_experiment=s.mlflow_experiment)

    print("\n Training pipeline completed")
    print("Artifacts folder:", Path(s.artifacts_dir).resolve())


if __name__ == "__main__":
    run_pipeline()
