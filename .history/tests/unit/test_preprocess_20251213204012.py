# tests/unit/test_preprocess.py
import pandas as pd
import pytest

from src.data.preprocess import preprocess_df


def test_preprocess_df_requires_target():
    df = pd.DataFrame({"TransactionID": [1, 2], "TransactionAmt": [10.0, 20.0]})
    with pytest.raises(ValueError):
        preprocess_df(df, target_col="isFraud", id_col="TransactionID")


def test_preprocess_df_dedup_by_id_and_cast_target():
    df = pd.DataFrame({
        "TransactionID": [1, 1, 2],
        "isFraud": [0, 1, 0],
        "TransactionAmt": [10.0, 11.0, 20.0],
    })

    out = preprocess_df(df, target_col="isFraud", id_col="TransactionID")

    # Should keep last record for TransactionID=1
    assert len(out) == 2
    assert out.loc[out["TransactionID"] == 1, "TransactionAmt"].iloc[0] == 11.0
    assert out["isFraud"].dtype.kind in ("i",)  # int type
