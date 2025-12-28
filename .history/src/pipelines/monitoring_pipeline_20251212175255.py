# src/pipelines/monitoring_pipeline.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib

from src.config.settings import load_settings
from src.data.load_s3 import S3LoadConfig, load_parquet_sample
from src.data.features import add_safe_features
from src.evaluation.drift import DriftConfig, compute_feature_drift, summarize_drift


@dataclass
class MonitoringConfig:
    # baseline
    X_base_path: str = "data/processed/X_features.parquet"

    # current batch (from silver)
    s3_silver_prefix: str = ""
    max_files: int = 5
    max_rows_per_file: Optional[int] = 50000

    # artifacts
    artifacts_dir: str = "artifacts"
    preprocess_filename: str = "preprocess.joblib"
    feature_names_filename: str = "feature_names.json"

    # output
    out_dir: str = "data/monitoring"
    drift_csv: str = "feature_drift.csv"
    summary_json: str = "drift_summary.json"


def _load_feature_artifacts(cfg: MonitoringConfig):
    art = Path(cfg.artifacts_dir)
    pre = art / cfg.preprocess_filename
    fn = art / cfg.feature_names_filename
    if not pre.exists():
        raise FileNotFoundError(f"Missing preprocess: {pre}")
    if not fn.exists():
        raise FileNotFoundError(f"Missing feature names: {fn}")

    preprocessor = joblib.load(pre)
    feature_names = json.loads(fn.read_text())
    return preprocessor, feature_names


def _build_current_features(cfg: MonitoringConfig, preprocessor, feature_names) -> pd.DataFrame:
    df = load_parquet_sample(S3LoadConfig(
        s3_uri_prefix=cfg.s3_silver_prefix,
        max_files=cfg.max_files,
        max_rows_per_file=cfg.max_rows_per_file,
        random_state=42,
    ))

    df = add_safe_features(df)

    # drop id/target if exist; drift is on features only
    drop_cols = [c for c in ["TransactionID", "isFraud"] if c in df.columns]
    X_raw = df.drop(columns=drop_cols, errors="ignore")

    X_arr = preprocessor.transform(X_raw)
    X_curr = pd.DataFrame(X_arr, columns=feature_names)

    return X_curr


def run_pipeline():
    s = load_settings("src/config/config.yaml")

    cfg = MonitoringConfig(
        X_base_path=f"{s.processed_dir}/X_features.parquet",
        s3_silver_prefix=s.silver_s3_prefix,
        max_files=min(10, s.max_files),
        max_rows_per_file=s.max_rows_per_file,
        artifacts_dir=s.artifacts_dir,
        out_dir="data/monitoring",
    )

    # 1) Load baseline features (train)
    X_base = pd.read_parquet(cfg.X_base_path)

    # 2) Load preprocess + feature schema
    preprocessor, feature_names = _load_feature_artifacts(cfg)

    # 3) Build current features from latest silver sample
    X_curr = _build_current_features(cfg, preprocessor, feature_names)

    # 4) Compute drift
    freq_cols = [c for c in X_base.columns if c.endswith("_freq") and c in X_curr.columns]

    X_base_mon = X_base.drop(columns=freq_cols, errors="ignore")
    X_curr_mon = X_curr.drop(columns=freq_cols, errors="ignore")

    drift_cfg = DriftConfig(
        psi_bins=10,
        psi_warn=0.1,
        psi_alert=0.2
    )

    drift_df = compute_feature_drift(X_base_mon, X_curr_mon, drift_cfg)
    summary = summarize_drift(drift_df, drift_cfg)

    summary["excluded_freq_features_count"] = len(freq_cols)


    # 5) Save reports
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    drift_path = out_dir / cfg.drift_csv
    summary_path = out_dir / cfg.summary_json

    drift_df.to_csv(drift_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2))

    # 6) MLflow log (optional)



    if s.mlflow_enabled:
        import mlflow
        mlflow.set_experiment(s.mlflow_experiment)
        with mlflow.start_run(run_name="monitoring_drift"):
            mlflow.log_param("excluded_freq_features_count", len(freq_cols))
            mlflow.log_param("baseline_X", cfg.X_base_path)
            mlflow.log_param("silver_prefix", cfg.s3_silver_prefix)
            mlflow.log_param("psi_bins", drift_cfg.psi_bins)
            mlflow.log_param("psi_warn", drift_cfg.psi_warn)
            mlflow.log_param("psi_alert", drift_cfg.psi_alert)

            mlflow.log_metrics({
                "features_checked": float(summary["features_checked"]),
                "warn_count": float(summary["warn_count"]),
                "alert_count": float(summary["alert_count"]),
                "psi_mean": float(summary["psi_mean"]),
                "psi_p95": float(summary["psi_p95"]),
                "psi_max": float(summary["psi_max"]),
            })

            mlflow.log_artifact(str(drift_path), artifact_path="monitoring")
            mlflow.log_artifact(str(summary_path), artifact_path="monitoring")

    print(" Monitoring done")
    print("   Drift:", drift_path)
    print("   Summary:", summary_path)
    print("   Alerts:", summary["alert_count"], " Warn:", summary["warn_count"])


if __name__ == "__main__":
    run_pipeline()
