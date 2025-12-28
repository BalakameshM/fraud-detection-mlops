# src/evaluation/drift.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


def _safe_probs(counts: np.ndarray) -> np.ndarray:
    p = counts.astype(float)
    s = p.sum()
    if s == 0:
        return np.ones_like(p) / len(p)
    return p / s


def psi_for_numeric(
    base: np.ndarray,
    curr: np.ndarray,
    bins: int = 10,
    eps: float = 1e-6
) -> float:
    base = base.astype(float)
    curr = curr.astype(float)

    base = base[np.isfinite(base)]
    curr = curr[np.isfinite(curr)]

    if len(base) == 0 or len(curr) == 0:
        return float("nan")

    # Use quantile bins from baseline (stable)
    try:
        q = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
        if len(q) < 3:  # constant-ish
            return 0.0
        base_counts, _ = np.histogram(base, bins=q)
        curr_counts, _ = np.histogram(curr, bins=q)
    except Exception:
        return float("nan")

    p = _safe_probs(base_counts) + eps
    qv = _safe_probs(curr_counts) + eps
    return float(np.sum((p - qv) * np.log(p / qv)))


def ks_for_numeric(base: np.ndarray, curr: np.ndarray) -> float:
    # Simple KS without scipy
    base = base.astype(float)
    curr = curr.astype(float)
    base = base[np.isfinite(base)]
    curr = curr[np.isfinite(curr)]
    if len(base) == 0 or len(curr) == 0:
        return float("nan")

    base_sorted = np.sort(base)
    curr_sorted = np.sort(curr)

    all_vals = np.sort(np.unique(np.concatenate([base_sorted, curr_sorted])))
    # ECDFs
    base_cdf = np.searchsorted(base_sorted, all_vals, side="right") / len(base_sorted)
    curr_cdf = np.searchsorted(curr_sorted, all_vals, side="right") / len(curr_sorted)
    return float(np.max(np.abs(base_cdf - curr_cdf)))


@dataclass
class DriftConfig:
    psi_bins: int = 10
    max_features: Optional[int] = None  # limit if huge
    psi_warn: float = 0.1
    psi_alert: float = 0.2


def compute_feature_drift(
    X_base: pd.DataFrame,
    X_curr: pd.DataFrame,
    cfg: DriftConfig
) -> pd.DataFrame:
    # align columns
    common = [c for c in X_base.columns if c in X_curr.columns]
    Xb = X_base[common]
    Xc = X_curr[common]

    if cfg.max_features is not None:
        common = common[: cfg.max_features]
        Xb = Xb[common]
        Xc = Xc[common]

    rows = []
    for col in common:
        b = Xb[col].to_numpy()
        c = Xc[col].to_numpy()

        psi = psi_for_numeric(b, c, bins=cfg.psi_bins)
        ks = ks_for_numeric(b, c)

        status = "ok"
        if np.isfinite(psi):
            if psi >= cfg.psi_alert:
                status = "alert"
            elif psi >= cfg.psi_warn:
                status = "warn"

        rows.append({
            "feature": col,
            "psi": psi,
            "ks": ks,
            "status": status,
            "base_mean": float(np.nanmean(b)),
            "curr_mean": float(np.nanmean(c)),
            "base_std": float(np.nanstd(b)),
            "curr_std": float(np.nanstd(c)),
        })

    out = pd.DataFrame(rows).sort_values(["status", "psi"], ascending=[True, False])
    # Put alert/warn first
    status_order = {"alert": 0, "warn": 1, "ok": 2}
    out["status_rank"] = out["status"].map(status_order).fillna(9).astype(int)
    out = out.sort_values(["status_rank", "psi"], ascending=[True, False]).drop(columns=["status_rank"])
    return out


def summarize_drift(drift_df: pd.DataFrame, cfg: DriftConfig) -> dict:
    psi = drift_df["psi"]
    finite = psi[np.isfinite(psi)]

    summary = {
        "features_checked": int(len(drift_df)),
        "psi_mean": float(finite.mean()) if len(finite) else float("nan"),
        "psi_p95": float(np.nanpercentile(finite, 95)) if len(finite) else float("nan"),
        "psi_max": float(finite.max()) if len(finite) else float("nan"),
        "warn_count": int((drift_df["status"] == "warn").sum()),
        "alert_count": int((drift_df["status"] == "alert").sum()),
        "threshold_warn": cfg.psi_warn,
        "threshold_alert": cfg.psi_alert,
    }
    return summary
