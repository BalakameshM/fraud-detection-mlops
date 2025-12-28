# src/data/features.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from src.config.settings import load_settings


@dataclass
class FeatureConfig:
    in_path: str
    out_dir: str
    artifacts_dir: str
    target_col: str = "isFraud"
    id_col: str = "TransactionID"
    feature_version: str = "v1"
    keep_cats: Tuple[str, ...] = ("ProductCD", "card4", "card6", "DeviceType", "P_emaildomain", "R_emaildomain")


def add_safe_features(df: pd.DataFrame) -> pd.DataFrame:
    if "TransactionAmt" in df.columns:
        df["TransactionAmt_log1p"] = np.log1p(df["TransactionAmt"].fillna(0))

    if "TransactionDT" in df.columns:
        df["dt_hour"] = ((df["TransactionDT"] // 3600) % 24).astype("int64")
        df["dt_day"]  = (df["TransactionDT"] // 86400).astype("int64")
        df["dt_dow"]  = (df["dt_day"] % 7).astype("int64")
        df["dt_week"] = (df["dt_day"] // 7).astype("int64")

    for c in ["ProductCD", "P_emaildomain", "R_emaildomain", "DeviceType", "card4", "card6"]:
        if c in df.columns:
            freq = df[c].value_counts(dropna=False)
            df[f"{c}_freq"] = df[c].map(freq).astype("float64")

    for c in ["card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2",
              "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo"]:
        if c in df.columns:
            df[f"{c}_was_missing"] = df[c].isna().astype("int64")

    if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
        df["email_domain_match"] = (df["P_emaildomain"] == df["R_emaildomain"]).astype("int64")

    return df


def run(cfg: FeatureConfig, enable_mlflow: bool, mlflow_experiment: str) -> None:
    df = pd.read_parquet(cfg.in_path)
    df = add_safe_features(df)

    y = df[cfg.target_col].astype("int64")
    X_raw = df.drop(columns=[cfg.target_col, cfg.id_col], errors="ignore")

    numeric_cols = X_raw.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = [c for c in X_raw.select_dtypes(include=["object"]).columns.tolist() if c in cfg.keep_cats]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), cat_cols),
        ],
        remainder="drop"
    )

    X = preprocessor.fit_transform(X_raw)

    ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"] if cat_cols else None
    ohe_names = ohe.get_feature_names_out(cat_cols).tolist() if ohe else []
    feature_names = numeric_cols + ohe_names

    X_df = pd.DataFrame(X, columns=feature_names)

    out_dir = Path(cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    X_path = out_dir / "X_features.parquet"
    y_path = out_dir / "y_target.parquet"
    X_df.to_parquet(X_path, index=False)
    y.to_frame(cfg.target_col).to_parquet(y_path, index=False)

    art = Path(cfg.artifacts_dir); art.mkdir(parents=True, exist_ok=True)
    (art / "feature_names.json").write_text(json.dumps(feature_names, indent=2))
    joblib.dump(preprocessor, art / "preprocess.joblib")

    if enable_mlflow:
        import mlflow
        mlflow.set_experiment(mlflow_experiment)
        with mlflow.start_run(run_name=f"features_{cfg.feature_version}"):
            mlflow.log_param("feature_version", cfg.feature_version)
            mlflow.log_param("input_path", cfg.in_path)
            mlflow.log_metric("fraud_rate", float(y.mean()))
            mlflow.log_artifact(str(X_path), artifact_path="data")
            mlflow.log_artifact(str(y_path), artifact_path="data")
            mlflow.log_artifact(str(art / "feature_names.json"), artifact_path="artifacts")
            mlflow.log_artifact(str(art / "preprocess.joblib"), artifact_path="artifacts")

    print(" Saved:", X_path, y_path)
    print(" Artifacts:", art / "feature_names.json", art / "preprocess.joblib")


if __name__ == "__main__":
    s = load_settings("src/config/config.yaml")

    cfg = FeatureConfig(
        in_path=s.interim_preprocessed,
        out_dir=s.processed_dir,
        artifacts_dir=s.artifacts_dir,
        feature_version="v1",
    )

    run(cfg, enable_mlflow=s.mlflow_enabled, mlflow_experiment=s.mlflow_experiment)