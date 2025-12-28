# src/data/preprocess.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import pandas as pd

from src.config.settings import load_settings
from src.data.load_s3 import S3LoadConfig, load_parquet_sample


@dataclass
class PreprocessConfig:
    s3_silver_prefix: str
    out_path: str
    target_col: str = "isFraud"
    id_col: str = "TransactionID"
    max_files: int = 50
    max_rows_per_file: Optional[int] = None
    random_state: int = 42


def preprocess_df(df: pd.DataFrame, target_col: str, id_col: str) -> pd.DataFrame:
    if target_col not in df.columns:
        raise ValueError(f"Missing target column: {target_col}")

    if id_col in df.columns:
        df = df.drop_duplicates(subset=[id_col], keep="last").copy()
    else:
        df = df.drop_duplicates().copy()

    df.loc[:, target_col] = df[target_col].astype("int64")
    return df



def run(cfg: PreprocessConfig) -> str:
    df = load_parquet_sample(S3LoadConfig(
        s3_uri_prefix=cfg.s3_silver_prefix,
        max_files=cfg.max_files,
        max_rows_per_file=cfg.max_rows_per_file,
        random_state=cfg.random_state
    ))

    df = preprocess_df(df, target_col=cfg.target_col, id_col=cfg.id_col)

    out_path = Path(cfg.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return str(out_path)


if __name__ == "__main__":
    s = load_settings("src/config/config.yaml")

    cfg = PreprocessConfig(
        s3_silver_prefix=s.silver_s3_prefix,
        out_path=s.interim_preprocessed,
        max_files=s.max_files,
        max_rows_per_file=s.max_rows_per_file,
        random_state=s.random_state,
    )

    out = run(cfg)
    print(" Saved preprocessed:", out)
