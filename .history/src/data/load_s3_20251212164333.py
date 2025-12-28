# src/data/load_s3.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import pandas as pd
import s3fs


@dataclass
class S3LoadConfig:
    s3_uri_prefix: str                 # e.g. s3://bucket/silver/train_joined/
    max_files: int = 50
    max_rows_per_file: Optional[int] = None
    random_state: int = 42


def list_parquet_files(s3_uri_prefix: str) -> List[str]:
    """
    Returns a list of parquet file URIs under the given S3 prefix.
    Works for 's3://bucket/prefix/'.
    """
    if not s3_uri_prefix.startswith("s3://"):
        raise ValueError("s3_uri_prefix must start with s3://")

    # strip s3:// and split into bucket + key prefix
    no_scheme = s3_uri_prefix.replace("s3://", "", 1).rstrip("/")
    bucket, *key_parts = no_scheme.split("/", 1)
    key_prefix = key_parts[0] if key_parts else ""

    fs = s3fs.S3FileSystem()
    # glob is safer than ls for nested partitions
    files = fs.glob(f"{bucket}/{key_prefix}/**")

    parquet = [f"s3://{f}" for f in files if f.endswith(".parquet")]
    if not parquet:
        raise FileNotFoundError(f"No .parquet files found under: {s3_uri_prefix}")
    return parquet


def load_parquet_sample(cfg: S3LoadConfig) -> pd.DataFrame:
    """
    Reproducible load from S3 parquet parts:
    - list parquet files
    - shuffle with seed
    - take first cfg.max_files
    - optionally sample rows per file
    """
    files = list_parquet_files(cfg.s3_uri_prefix)

    rng = np.random.RandomState(cfg.random_state)
    rng.shuffle(files)
    files = files[: cfg.max_files]

    dfs: List[pd.DataFrame] = []
    for path in files:
        df = pd.read_parquet(path, engine="pyarrow")
        if cfg.max_rows_per_file is not None and len(df) > cfg.max_rows_per_file:
            df = df.sample(n=cfg.max_rows_per_file, random_state=cfg.random_state)
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)
    return out
