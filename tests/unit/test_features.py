import pandas as pd
import numpy as np

from src.data.features import add_safe_features


def test_add_safe_features_creates_expected_cols():
    df = pd.DataFrame({
        "TransactionAmt": [100.0, 200.0],
        "TransactionDT": [3600, 7200],
        "ProductCD": ["W", "C"],
        "isFraud": [0, 1],
    })

    out = add_safe_features(df)

    assert "TransactionAmt_log1p" in out.columns
    assert "dt_hour" in out.columns
    assert len(out) == 2
