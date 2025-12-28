# src/models/tune_optuna.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

from src.config.settings import load_settings
from src.tracking.mlflow_utils import set_tracking_uri_default
from src.models.model_utils import save_json


@dataclass
class OptunaConfig:
    x_path: str = "data/processed/X_features.parquet"
    y_path: str = "data/processed/y_target.parquet"
    target_col: str = "isFraud"

    artifacts_dir: str = "artifacts"
    out_params_file: str = "best_params.json"

    test_size: float = 0.2
    random_state: int = 42

    n_trials: int = 30
    timeout_sec: Optional[int] = None  # e.g. 1800

    # objective
    metric: str = "aucpr"   # optimize PR-AUC (best for fraud)
    tree_method: str = "hist"


def run_optuna(cfg: OptunaConfig, enable_mlflow: bool = True, mlflow_experiment: str = "fraud-detection"):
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

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": cfg.tree_method,
            "seed": cfg.random_state,
            "scale_pos_weight": scale_pos_weight,

            # search space
            "eta": trial.suggest_float("eta", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
            "alpha": trial.suggest_float("reg_alpha", 1e-3, 20.0, log=True),
        }

        num_boost_round = trial.suggest_int("num_boost_round", 300, 1500)
        early_stopping_rounds = 50

        booster = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=num_boost_round,
            evals=[(dval, "val")],
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=False,
        )

        p = booster.predict(dval)
        pr_auc = float(average_precision_score(y_val, p))
        return pr_auc

    sampler = optuna.samplers.TPESampler(seed=cfg.random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=cfg.n_trials, timeout=cfg.timeout_sec)

    best = dict(study.best_params)
    # keep extra items we need for training
    best_payload = {
        "best_value_pr_auc": float(study.best_value),
        "params": {
            "eta": best["eta"],
            "max_depth": int(best["max_depth"]),
            "min_child_weight": int(best["min_child_weight"]),
            "subsample": float(best["subsample"]),
            "colsample_bytree": float(best["colsample_bytree"]),
            "gamma": float(best["gamma"]),
            "reg_lambda": float(best["reg_lambda"]),
            "reg_alpha": float(best["reg_alpha"]),
        },
        "num_boost_round": int(best["num_boost_round"]),
        "early_stopping_rounds": 50,
    }

    out_path = Path(cfg.artifacts_dir) / cfg.out_params_file
    save_json(best_payload, str(out_path))

    if enable_mlflow:
        import mlflow
        mlflow.set_experiment(mlflow_experiment)
        with mlflow.start_run(run_name="optuna_tune_xgb"):
            mlflow.log_param("n_trials", cfg.n_trials)
            mlflow.log_param("scale_pos_weight", scale_pos_weight)
            mlflow.log_metric("best_pr_auc", float(study.best_value))
            for k, v in best_payload["params"].items():
                mlflow.log_param(k, v)
            mlflow.log_param("num_boost_round", best_payload["num_boost_round"])
            mlflow.log_param("early_stopping_rounds", best_payload["early_stopping_rounds"])
            mlflow.log_artifact(str(out_path), artifact_path="artifacts")

    print(" Optuna done")
    print("Best PR-AUC:", best_payload["best_value_pr_auc"])
    print("Saved best params:", out_path)


if __name__ == "__main__":
    s = load_settings("src/config/config.yaml")
    set_tracking_uri_default()

    cfg = OptunaConfig(
        x_path=f"{s.processed_dir}/X_features.parquet",
        y_path=f"{s.processed_dir}/y_target.parquet",
        artifacts_dir=s.artifacts_dir,
        random_state=s.random_state,
        n_trials=5,  # change 5/10 for quick test
    )

    run_optuna(cfg, enable_mlflow=s.mlflow_enabled, mlflow_experiment=s.mlflow_experiment)
