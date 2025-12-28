# src/models/model_utils.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import xgboost as xgb


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Dict[str, Any], path: str):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2))


def load_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def save_xgb_model(booster: xgb.Booster, path: str):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(p))


def load_xgb_model(path: str) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster
