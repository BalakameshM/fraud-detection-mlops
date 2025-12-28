# src/models/threshold.py
from __future__ import annotations
import numpy as np
from sklearn.metrics import precision_recall_curve


def choose_threshold_at_recall(y_true, y_proba, target_recall: float = 0.80):
    """
    Returns: (threshold, precision_at, recall_at)
    """
    prec, rec, thr = precision_recall_curve(y_true, y_proba)

    # thr aligns with prec[1:], rec[1:]
    prec2, rec2 = prec[1:], rec[1:]

    idx = np.where(rec2 >= target_recall)[0]
    if len(idx) == 0:
        best = int(np.argmax(rec2))
    else:
        best = int(idx[np.argmax(prec2[idx])])

    return float(thr[best]), float(prec2[best]), float(rec2[best])
