# src/evaluation/plots.py
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve


def save_pr_curve(y_true, y_proba, out_path: str):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    prec, rec, _ = precision_recall_curve(y_true, y_proba)

    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def save_roc_curve(y_true, y_proba, out_path: str):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_proba)

    plt.figure()
    plt.plot(fpr, tpr)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def save_score_hist(y_proba, out_path: str, bins: int = 50):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.hist(np.asarray(y_proba), bins=bins)
    plt.xlabel("Predicted Probability")
    plt.ylabel("Count")
    plt.title("Score Distribution")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
