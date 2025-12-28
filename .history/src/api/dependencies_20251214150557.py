# src/api/dependencies.py
from __future__ import annotations

import os

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.config.settings import load_settings
from src.data.features import add_safe_features


@dataclass(frozen=True)
class ModelBundle:
    booster: xgb.Booster
    preprocessor: Any
    feature_names: List[str]
    threshold: float
    artifacts_dir: str


def _load_threshold(artifacts_dir: Path) -> float:
    p = artifacts_dir / "threshold.json"
    if not p.exists():
        return 0.5
    payload = json.loads(p.read_text())
    return float(payload.get("threshold", 0.5))


@lru_cache(maxsize=1)
def get_model_bundle() -> ModelBundle:
    config_path = os.getenv("CONFIG_PATH", "src/config/config.yaml")
    s = load_settings(config_path)
    artifacts_dir = Path(s.artifacts_dir)
    model_path = artifacts_dir / "model.json"
    pre_path = artifacts_dir / "preprocess.joblib"
    fn_path = artifacts_dir / "feature_names.json"

    for p in [model_path, pre_path, fn_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing artifact: {p}")

    booster = xgb.Booster()
    booster.load_model(str(model_path))

    preprocessor = joblib.load(pre_path)
    feature_names = json.loads(fn_path.read_text())
    threshold = _load_threshold(artifacts_dir)

    return ModelBundle(
        booster=booster,
        preprocessor=preprocessor,
        feature_names=feature_names,
        threshold=threshold,
        artifacts_dir=str(artifacts_dir),
    )

def _align_raw_columns(X_raw: pd.DataFrame, preprocessor) -> pd.DataFrame:
    """
    Ensures X_raw has ALL columns the preprocessor was trained with.
    Missing columns are created as NaN.
    Extra columns are dropped.
    """
    if hasattr(preprocessor, "feature_names_in_"):
        expected = list(preprocessor.feature_names_in_)
    else:
        raise RuntimeError(
            "Preprocessor does not expose feature_names_in_. "
            "Re-train with sklearn>=1.0 or save expected raw columns separately."
        )

    # add missing as NaN
    missing = [c for c in expected if c not in X_raw.columns]
    for c in missing:
        X_raw[c] = np.nan

    # keep only expected order
    return X_raw[expected]

def predict_one(row: Dict[str, Any], bundle: ModelBundle) -> Tuple[float, int]:
    df = pd.DataFrame([row])
    df = add_safe_features(df)

    drop_cols = [c for c in ["TransactionID", "isFraud"] if c in df.columns]
    X_raw = df.drop(columns=drop_cols, errors="ignore")

    #  FIX: align schema to training schema
    X_raw = _align_raw_columns(X_raw, bundle.preprocessor)

    X_arr = bundle.preprocessor.transform(X_raw)
    X = pd.DataFrame(X_arr, columns=bundle.feature_names)

    dmat = xgb.DMatrix(X)
    proba = float(bundle.booster.predict(dmat)[0])
    pred = int(proba >= bundle.threshold)
    return proba, pred


def predict_batch(rows: List[Dict[str, Any]], bundle: ModelBundle) -> List[Tuple[float, int]]:
    if not rows:
        return []

    df = pd.DataFrame(rows)
    df = add_safe_features(df)

    drop_cols = [c for c in ["TransactionID", "isFraud"] if c in df.columns]
    X_raw = df.drop(columns=drop_cols, errors="ignore")

    X_raw = _align_raw_columns(X_raw, bundle.preprocessor)

    X_arr = bundle.preprocessor.transform(X_raw)
    X = pd.DataFrame(X_arr, columns=bundle.feature_names)

    dmat = xgb.DMatrix(X)
    probs = bundle.booster.predict(dmat).astype(float)

    return [(float(p), int(p >= bundle.threshold)) for p in probs]