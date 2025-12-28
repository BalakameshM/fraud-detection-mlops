# tests/unit/test_metrics.py
import numpy as np
from src.evaluation.metrics import compute_binary_metrics

def test_compute_binary_metrics_smoke():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_binary_metrics(y_true, y_proba, threshold=0.5)

    assert "roc_auc" in m
    assert "pr_auc" in m
    assert m["threshold"] == 0.5
    assert isinstance(m["confusion_matrix"], list)
