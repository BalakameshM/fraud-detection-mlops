from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class Settings:
    silver_s3_prefix: str
    max_files: int
    max_rows_per_file: int
    random_state: int
    interim_preprocessed: str
    processed_dir: str
    artifacts_dir: str
    mlflow_experiment: str
    mlflow_enabled: bool


def load_settings(path: str = "src/config/config.yaml") -> Settings:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing config file: {p}")

    cfg = yaml.safe_load(p.read_text())

    return Settings(
        silver_s3_prefix=cfg["data"]["silver_s3_prefix"],
        max_files=int(cfg["data"]["max_files"]),
        max_rows_per_file=int(cfg["data"]["max_rows_per_file"]),
        random_state=int(cfg["data"]["random_state"]),
        interim_preprocessed=cfg["paths"]["interim_preprocessed"],
        processed_dir=cfg["paths"]["processed_dir"],
        artifacts_dir=cfg["paths"]["artifacts_dir"],
        mlflow_experiment=cfg["mlflow"]["experiment"],
        mlflow_enabled=bool(cfg["mlflow"]["enabled"]),
    )
