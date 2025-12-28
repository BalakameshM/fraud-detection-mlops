# src/pipelines/inference_pipeline.py
from __future__ import annotations

from src.config.settings import load_settings
from src.models.predict import PredictConfig, run as run_predict


def run_pipeline():
    s = load_settings("src/config/config.yaml")

    cfg = PredictConfig(
        s3_silver_prefix=s.silver_s3_prefix,
        max_files=s.max_files,                 # or smaller for quick scoring
        max_rows_per_file=s.max_rows_per_file,
        artifacts_dir=s.artifacts_dir,
        out_path="data/predictions/preds.parquet",
    )

    run_predict(cfg, enable_mlflow=s.mlflow_enabled, mlflow_experiment=s.mlflow_experiment)


if __name__ == "__main__":
    run_pipeline()
