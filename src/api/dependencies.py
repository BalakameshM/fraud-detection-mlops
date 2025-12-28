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
from feast import FeatureStore

from src.config.settings import load_settings

# Initialize Feast Feature Store
# Note: In production/ECS, ensure 'feature_repo/' is included in your Docker image
# or point to the S3 bucket where your feature_store.yaml resides.
store = FeatureStore(repo_path="feature_repo/")

@dataclass(frozen=True)
class ModelBundle:
    booster: xgb.Booster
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
    fn_path = artifacts_dir / "feature_names.json"

    # Check for core artifacts
    for p in [model_path, fn_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing artifact: {p}")

    # Load XGBoost Model
    booster = xgb.Booster()
    booster.load_model(str(model_path))

    # Load expected feature names and threshold
    feature_names = json.loads(fn_path.read_text())
    threshold = _load_threshold(artifacts_dir)

    return ModelBundle(
        booster=booster,
        feature_names=feature_names,
        threshold=threshold,
        artifacts_dir=str(artifacts_dir),
    )

def predict_one(row: Dict[str, Any], bundle: ModelBundle) -> Tuple[float, int]:
    """
    Fetches real-time features from Feast and predicts.
    """
    entity_id = row.get("TransactionID")
    if entity_id is None:
        raise ValueError("TransactionID is required for Feature Store lookup.")

    # 1. Fetch features from Feast Online Store
    # We use the list of feature_names defined during training to ensure consistency
    feature_refs = [f"transaction_stats:{name}" for name in bundle.feature_names 
                    if not name.startswith("ohe_")] # Skip OHE if handled by Feast
    
    feature_vector = store.get_online_features(
        features=feature_refs,
        entity_rows=[{"TransactionID": entity_id}]
    ).to_dict()

    # 2. Convert to DataFrame and ensure exact column order
    # Feast returns a dict of lists; we take the first index [0]
    X = pd.DataFrame(feature_vector)
    X = X.reindex(columns=bundle.feature_names)

    # 3. Predict
    dmat = xgb.DMatrix(X)
    proba = float(bundle.booster.predict(dmat)[0])
    pred = int(proba >= bundle.threshold)
    
    return proba, pred

def predict_batch(rows: List[Dict[str, Any]], bundle: ModelBundle) -> List[Tuple[float, int]]:
    """
    Fetches features for multiple entities from Feast and predicts.
    """
    if not rows:
        return []

    entity_ids = [{"TransactionID": r["TransactionID"]} for r in rows if "TransactionID" in r]
    if len(entity_ids) != len(rows):
        raise ValueError("All rows must contain a TransactionID for batch lookup.")

    # 1. Batch fetch from Feast
    feature_refs = [f"transaction_stats:{name}" for name in bundle.feature_names]
    feature_vector = store.get_online_features(
        features=feature_refs,
        entity_rows=entity_ids
    ).to_dict()

    # 2. Process
    X = pd.DataFrame(feature_vector)
    X = X.reindex(columns=bundle.feature_names)

    # 3. Predict
    dmat = xgb.DMatrix(X)
    probs = bundle.booster.predict(dmat).astype(float)

    return [(float(p), int(p >= bundle.threshold)) for p in probs]