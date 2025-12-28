# src/data/features.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer


@dataclass
class FeatureConfig:
    in_path: str = "data/interim/silver_sample_preprocessed.parquet"
    out_dir: str = "data/processed"
    artifacts_dir: str = "artifacts"
    target_col: str = "isFraud"
    id_col: str = "TransactionID"
    feature_version: str = "v1"

    # keep categoricals small to avoid explosion
    keep_cats: Tuple[str, ...] = ("ProductCD", "card4", "card6", "DeviceType", "P_emaildomain", "R_emaildomain")


def add_safe_features(df: pd.DataFrame) -> pd.DataFrame:
    # Amount transform
    if "TransactionAmt" in df.columns:
        df["TransactionAmt_log1p"] = np.log1p(df["TransactionAmt"].fillna(0))

    # time features
    if "TransactionDT" in df.columns:
        df["dt_hour"] = ((df["TransactionDT"] // 3600) % 24).astype("int64")
        df["dt_day"]  = (df["TransactionDT"] // 86400).astype("int64")
        df["dt_dow"]  = (df["dt_day"] % 7).astype("int64")
        df["dt_week"] = (df["dt_day"] // 7).astype("int64")

    # frequency encoding (cheap + effective)
    for c in ["ProductCD", "P_emaildomain", "R_emaildomain", "DeviceType", "card4", "card6"]:
        if c in df.columns:
            freq = df[c].value_counts(dropna=False)
            df[f"{c}_freq"] = df[c].map(freq).astype("float64")

    # missing flags (ONLY isna, not ==0)
    for c in ["card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2",
              "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo"]:
        if c in df.columns:
            df[f"{c}_was_missing"] = df[c].isna().astype("int64")

    # email match
    if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
        df["email_domain_match"] = (df["P_emaildomain"] == df["R_emaildomain"]).astype("int64")

    return df


def build_preprocessor(X_raw: pd.DataFrame, keep_cats: List[str]) -> tuple[ColumnTransformer, List[str]]:
    numeric_cols = X_raw.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X_raw.select_dtypes(include=["object"]).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c in keep_cats]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median"))
            ]), numeric_cols),
            ("cat", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), categorical_cols),
        ],
        remainder="drop"
    )

    return preprocessor, (numeric_cols + categorical_cols)


def run(cfg: FeatureConfig, enable_mlflow: bool = False, mlflow_experiment: str = "fraud-detection") -> None:
    df = pd.read_parquet(cfg.in_path)

    # feature creation
    df = add_safe_features(df)

    # split X/y raw
    if cfg.target_col not in df.columns:
        raise ValueError(f"Missing target: {cfg.target_col}")

    y = df[cfg.target_col].astype("int64")
    drop_cols = [cfg.target_col]
    if cfg.id_col in df.columns:
        drop_cols.append(cfg.id_col)

    X_raw = df.drop(columns=drop_cols, errors="ignore")

    preprocessor, _ = build_preprocessor(X_raw, keep_cats=list(cfg.keep_cats))
    X = preprocessor.fit_transform(X_raw)

    # feature names
    numeric_cols = preprocessor.named_transformers_["num"].feature_names_in_.tolist()
    cat_cols = preprocessor.named_transformers_["cat"].feature_names_in_.tolist() if "cat" in preprocessor.named_transformers_ else []
    ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"] if cat_cols else None
    ohe_names = ohe.get_feature_names_out(cat_cols).tolist() if ohe else []
    feature_names = numeric_cols + ohe_names

    X_df = pd.DataFrame(X, columns=feature_names)

    # save outputs
    out_dir = Path(cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    X_path = out_dir / "X_features.parquet"
    y_path = out_dir / "y_target.parquet"

    X_df.to_parquet(X_path, index=False)
    y.to_frame(cfg.target_col).to_parquet(y_path, index=False)

    art_dir = Path(cfg.artifacts_dir); art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "feature_names.json").write_text(json.dumps(feature_names, indent=2))
    joblib.dump(preprocessor, art_dir / "preprocess.joblib")

    # optional: MLflow logging
    if enable_mlflow:
        import mlflow
        mlflow.set_experiment(mlflow_experiment)

        with mlflow.start_run(run_name=f"features_{cfg.feature_version}"):
            mlflow.log_param("feature_version", cfg.feature_version)
            mlflow.log_param("input_path", cfg.in_path)
            mlflow.log_param("rows", int(len(df)))
            mlflow.log_param("cols", int(df.shape[1]))
            mlflow.log_metric("fraud_rate", float(y.mean()))

            mlflow.log_artifact(str(X_path), artifact_path="data")
            mlflow.log_artifact(str(y_path), artifact_path="data")
            mlflow.log_artifact(str(art_dir / "feature_names.json"), artifact_path="artifacts")
            mlflow.log_artifact(str(art_dir / "preprocess.joblib"), artifact_path="artifacts")

    print(" Saved features:")
    print("   ", X_path)
    print("   ", y_path)
    print(" Saved artifacts:")
    print("   ", art_dir / "feature_names.json")
    print("   ", art_dir / "preprocess.joblib")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--in_path", default="data/interim/silver_sample_preprocessed.parquet")
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--artifacts_dir", default="artifacts")
    p.add_argument("--feature_version", default="v1")
    p.add_argument("--mlflow", type=int, default=0)
    p.add_argument("--mlflow_experiment", default="fraud-detection")
    args = p.parse_args()

    cfg = FeatureConfig(
        in_path=args.in_path,
        out_dir=args.out_dir,
        artifacts_dir=args.artifacts_dir,
        feature_version=args.feature_version,
    )

    run(cfg, enable_mlflow=bool(args.mlflow), mlflow_experiment=args.mlflow_experiment)
