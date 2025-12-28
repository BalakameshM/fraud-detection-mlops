# src/models/predict.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

from src.config.settings import load_settings
from src.data.load_s3 import S3LoadConfig, load_parquet_sample
from src.data.features import add_safe_features  # re-use same feature logic


@dataclass
class PredictConfig:
    # Inputs
    s3_silver_prefix: str
    max_files: int = 10
    max_rows_per_file: Optional[int] = 50000

    # Artifacts
    artifacts_dir: str = "artifacts"
    model_filename: str = "model.json"
    threshold_filename: str = "threshold.json"
    preprocess_filename: str = "preprocess.joblib"
    feature_names_filename: str = "feature_names.json"

    # Output
    out_path: str = "data/predictions/preds.parquet"
    target_col: str = "isFraud"         # may exist or not in scoring data
    id_col: str = "TransactionID"


def _load_artifacts(cfg: PredictConfig):
    art = Path(cfg.artifacts_dir)
    model_path = art / cfg.model_filename
    thr_path = art / cfg.threshold_filename
    pre_path = art / cfg.preprocess_filename
    feat_path = art / cfg.feature_names_filename

    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")
    if not thr_path.exists():
        raise FileNotFoundError(f"Missing threshold: {thr_path}")
    if not pre_path.exists():
        raise FileNotFoundError(f"Missing preprocess: {pre_path}")
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing feature_names: {feat_path}")

    booster = xgb.Booster()
    booster.load_model(str(model_path))

    threshold = json.loads(thr_path.read_text())["threshold"]
    preprocessor = joblib.load(pre_path)
    feature_names = json.loads(feat_path.read_text())

    return booster, threshold, preprocessor, feature_names


def _prepare_features(df: pd.DataFrame, preprocessor, feature_names, target_col: str, id_col: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Builds features from raw silver data using:
    - same feature creation (add_safe_features)
    - saved preprocessor (ohe + imputers)
    - aligns columns to saved feature_names
    """
    df = add_safe_features(df.copy())

    # Keep id if present
    ids = df[id_col] if id_col in df.columns else pd.Series(np.arange(len(df)), name="row_id")

    # Build X_raw (drop target/id if present)
    drop_cols = [c for c in [target_col, id_col] if c in df.columns]
    X_raw = df.drop(columns=drop_cols, errors="ignore")

    # Transform using saved preprocessor
    X_arr = preprocessor.transform(X_raw)
    X_df = pd.DataFrame(X_arr, columns=feature_names)

    return X_df, ids


def run(cfg: PredictConfig, enable_mlflow: bool = True, mlflow_experiment: str = "fraud-detection"):
    # 1) Load some silver data for scoring
    df = load_parquet_sample(S3LoadConfig(
        s3_uri_prefix=cfg.s3_silver_prefix,
        max_files=cfg.max_files,
        max_rows_per_file=cfg.max_rows_per_file,
        random_state=42,
    ))

    # 2) Load artifacts
    booster, threshold, preprocessor, feature_names = _load_artifacts(cfg)

    # 3) Build features
    X_df, ids = _prepare_features(df, preprocessor, feature_names, cfg.target_col, cfg.id_col)

    # 4) Predict
    dmat = xgb.DMatrix(X_df)
    proba = booster.predict(dmat)
    pred = (proba >= threshold).astype(int)

    out = pd.DataFrame({
        cfg.id_col: ids.values,
        "proba": proba,
        "pred": pred,
    })

    # 5) Save output
    out_path = Path(cfg.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    # 6) MLflow (optional)
    if enable_mlflow:
        import mlflow
        mlflow.set_experiment(mlflow_experiment)
        with mlflow.start_run(run_name="inference_sample"):
            mlflow.log_param("s3_silver_prefix", cfg.s3_silver_prefix)
            mlflow.log_param("max_files", cfg.max_files)
            mlflow.log_param("max_rows_per_file", cfg.max_rows_per_file or 0)
            mlflow.log_metric("scored_rows", float(len(out)))
            mlflow.log_artifact(str(out_path), artifact_path="predictions")

    print(" Inference done")
    print("   Saved:", out_path)
    print(out.head())


if __name__ == "__main__":
    s = load_settings("src/config/config.yaml")

    cfg = PredictConfig(
        s3_silver_prefix=s.silver_s3_prefix,
        max_files=5,
        max_rows_per_file=s.max_rows_per_file,
        artifacts_dir=s.artifacts_dir,
        out_path="data/predictions/preds.parquet",
    )

    run(cfg, enable_mlflow=s.mlflow_enabled, mlflow_experiment=s.mlflow_experiment)
