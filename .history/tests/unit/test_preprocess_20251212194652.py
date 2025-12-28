import pandas as pd
import numpy as np

from src.data.preprocess import clean_types_and_fix  # <-- rename if your function name differs


def test_clean_types_and_fix_basic():
    df = pd.DataFrame({
        "TransactionID": [1, 2],
        "TransactionAmt": ["100.5", "200.0"],
        "isFraud": [0, 1],
    })

    out = clean_types_and_fix(df)

    assert out["TransactionAmt"].dtype.kind in ("f", "i")
    assert out["isFraud"].dtype.kind in ("i",)
    assert len(out) == 2
