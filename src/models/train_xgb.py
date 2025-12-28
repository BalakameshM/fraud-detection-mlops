# src/models/train_xgb.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix, classification_report

from src.config.settings import load_settings
from src.models.threshold import choose_threshold_at_recall
from src.models.model_utils import load_json


@dataclass
class TrainConfig:
    x_path: str = "data/processed/X_features.parquet"
    y_path: str = "data/processed/y_target.parquet"
    target_col: str = "isFraud"

    artifacts_dir: str = "artifacts"
    model_filename: str = "model.json"
    threshold_filename: str = "threshold.json"
    metrics_filename: str = "train_metrics.json"

    test_size: float = 0.2
    random_state: int = 42
    target_recall: float = 0.80

    # XGBoost defaults (baseline)
    num_boost_round: int = 800
    early_stopping_rounds: int = 100
    eta: float = 0.05
    max_depth: int = 6
    min_child_weight: int = 1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    reg_alpha: float = 0.0
    gamma: float = 0.0
    tree_method: str = "hist"


def _maybe_load_optuna_params(artifacts_dir: str) -> Optional[Dict[str, Any]]:
    """
    Expected format saved by tune_optuna.py:
    {
      "best_value_pr_auc": ...,
      "params": {...},
      "num_boost_round": ...,
      "early_stopping_rounds": ...
    }
    """
    p = Path(artifacts_dir) / "best_params.json"
    if p.exists():
        return load_json(str(p))
    return None


def run_training(cfg: TrainConfig, enable_mlflow: bool = True, mlflow_experiment: str = "fraud-detection"):
    # ---------- Load data ----------
    X = pd.read_parquet(cfg.x_path)
    y = pd.read_parquet(cfg.y_path)[cfg.target_col].astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
    )

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = float(neg / max(pos, 1))

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    # ---------- Base params ----------
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": cfg.tree_method,
        "seed": cfg.random_state,
        "eta": cfg.eta,
        "max_depth": cfg.max_depth,
        "min_child_weight": cfg.min_child_weight,
        "subsample": cfg.subsample,
        "colsample_bytree": cfg.colsample_bytree,
        "lambda": cfg.reg_lambda,
        "alpha": cfg.reg_alpha,
        "gamma": cfg.gamma,
        "scale_pos_weight": scale_pos_weight,
    }

    num_boost_round = cfg.num_boost_round
    early_stopping_rounds = cfg.early_stopping_rounds
    used_optuna = False

    # ---------- Override from Optuna if exists ----------
    opt = _maybe_load_optuna_params(cfg.artifacts_dir)
    if opt is not None:
        used_optuna = True
        bp = opt.get("params", {})

        # map optuna keys safely
        params.update({
            "eta": float(bp.get("eta", params["eta"])),
            "max_depth": int(bp.get("max_depth", params["max_depth"])),
            "min_child_weight": int(bp.get("min_child_weight", params["min_child_weight"])),
            "subsample": float(bp.get("subsample", params["subsample"])),
            "colsample_bytree": float(bp.get("colsample_bytree", params["colsample_bytree"])),
            "gamma": float(bp.get("gamma", params["gamma"])),
            "lambda": float(bp.get("reg_lambda", params["lambda"])),
            "alpha": float(bp.get("reg_alpha", params["alpha"])),
        })

        num_boost_round = int(opt.get("num_boost_round", num_boost_round))
        early_stopping_rounds = int(opt.get("early_stopping_rounds", early_stopping_rounds))

    # ---------- Train ----------
    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=num_boost_round,
        evals=[(dval, "val")],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=False,
    )

    # ---------- Evaluate ----------
    p = booster.predict(dval)
    pr_auc = float(average_precision_score(y_val, p))
    roc_auc = float(roc_auc_score(y_val, p))

    thr, p_at, r_at = choose_threshold_at_recall(y_val, p, target_recall=cfg.target_recall)
    yhat = (p >= thr).astype(int)

    cm = confusion_matrix(y_val, yhat).tolist()
    report = classification_report(y_val, yhat, digits=4)

    # ---------- Save artifacts ----------
    art_dir = Path(cfg.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    model_path = art_dir / cfg.model_filename
    booster.save_model(str(model_path))

    (art_dir / cfg.threshold_filename).write_text(json.dumps({
        "threshold": thr,
        "target_recall": cfg.target_recall,
        "precision_at": p_at,
        "recall_at": r_at
    }, indent=2))

    (art_dir / cfg.metrics_filename).write_text(json.dumps({
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "scale_pos_weight": scale_pos_weight,
        "best_iteration": int(getattr(booster, "best_iteration", num_boost_round)),
        "best_score": float(getattr(booster, "best_score", pr_auc)),
        "used_optuna": used_optuna,
        "num_boost_round": num_boost_round,
        "early_stopping_rounds": early_stopping_rounds,
    }, indent=2))

    # ---------- [FIXED] Save Validation Predictions for Dashboard ----------
    # This is now outside the MLflow block so it runs every time.
    val_df = pd.DataFrame({
        "y_true": y_val,
        "y_proba": p
    })
    val_out_path = Path("data/processed/val_predictions.parquet")
    val_out_path.parent.mkdir(parents=True, exist_ok=True)
    val_df.to_parquet(val_out_path, index=False)
    print(f"  Saved validation preds: {val_out_path}")

    # ---------- MLflow ----------
    if enable_mlflow:
        import mlflow
        mlflow.set_experiment(mlflow_experiment)
        with mlflow.start_run(run_name="train_xgb_optuna" if used_optuna else "train_xgb_baseline"):
            mlflow.log_param("used_optuna", used_optuna)
            mlflow.log_params({
                "eta": params["eta"],
                "max_depth": params["max_depth"],
                "min_child_weight": params["min_child_weight"],
                "subsample": params["subsample"],
                "colsample_bytree": params["colsample_bytree"],
                "reg_lambda": params["lambda"],
                "reg_alpha": params["alpha"],
                "gamma": params["gamma"],
                "num_boost_round": num_boost_round,
                "early_stopping_rounds": early_stopping_rounds,
                "scale_pos_weight": scale_pos_weight,
                "target_recall": cfg.target_recall,
            })
            mlflow.log_metrics({
                "pr_auc": pr_auc,
                "roc_auc": roc_auc,
                "precision_at_target_recall": p_at,
                "recall_at_target_recall": r_at,
            })
            mlflow.log_artifact(str(model_path), artifact_path="artifacts")
            mlflow.log_artifact(str(art_dir / cfg.threshold_filename), artifact_path="artifacts")
            mlflow.log_artifact(str(art_dir / cfg.metrics_filename), artifact_path="artifacts")

    print(" TRAIN DONE")
    print("   used_optuna:", used_optuna)
    print("   Model:", model_path)
    print("   Threshold:", art_dir / cfg.threshold_filename)
    print("   Metrics:", art_dir / cfg.metrics_filename)
    print("\nClassification report:\n", report)


if __name__ == "__main__":
    s = load_settings("src/config/config.yaml")

    cfg = TrainConfig(
        x_path=f"{s.processed_dir}/X_features.parquet",
        y_path=f"{s.processed_dir}/y_target.parquet",
        artifacts_dir=s.artifacts_dir,
        random_state=s.random_state,
    )

    run_training(cfg, enable_mlflow=s.mlflow_enabled, mlflow_experiment=s.mlflow_experiment)