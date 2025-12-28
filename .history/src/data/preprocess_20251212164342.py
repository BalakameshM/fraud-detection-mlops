# src/data/preprocess.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import pandas as pd

from src.data.load_s3 import S3LoadConfig, load_parquet_sample


@dataclass
class PreprocessConfig:
    s3_silver_prefix: str
    out_path: str = "data/interim/silver_sample_preprocessed.parquet"
    target_col: str = "isFraud"
    id_col: str = "TransactionID"
    max_files: int = 50
    max_rows_per_file: Optional[int] = None
    random_state: int = 42


def preprocess_df(df: pd.DataFrame, target_col: str, id_col: str) -> pd.DataFrame:
    # basic column sanity
    if target_col not in df.columns:
        raise ValueError(f"Missing target column: {target_col}")

    # drop exact duplicates (safe)
    if id_col in df.columns:
        df = df.drop_duplicates(subset=[id_col], keep="last")
    else:
        df = df.drop_duplicates()

    # enforce target as int 0/1
    df[target_col] = df[target_col].astype("int64")

    # optional: fix obvious negatives if any (rare)
    if "TransactionAmt" in df.columns:
        df.loc[df["TransactionAmt"] < 0, "TransactionAmt"] = pd.NA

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
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--s3_silver_prefix", required=True)
    p.add_argument("--out_path", default="data/interim/silver_sample_preprocessed.parquet")
    p.add_argument("--max_files", type=int, default=50)
    p.add_argument("--max_rows_per_file", type=int, default=0)
    args = p.parse_args()

    cfg = PreprocessConfig(
        s3_silver_prefix=args.s3_silver_prefix,
        out_path=args.out_path,
        max_files=args.max_files,
        max_rows_per_file=(None if args.max_rows_per_file == 0 else args.max_rows_per_file),
    )

    out = run(cfg)
    print("✅ Saved preprocessed:", out)
