import pytest
from src.data.load_s3 import list_parquet_files


def test_list_parquet_files_requires_s3_prefix():
    with pytest.raises(ValueError):
        list_parquet_files("bala-bucket/silver/")

def test_list_parquet_files_accepts_s3_uri_format():
    # We can't actually list without AWS, but we can validate format parsing.
    # This just checks it doesn't throw ValueError for correct format.
    try:
        list_parquet_files("s3://some-bucket/silver/train_joined/")
    except ValueError:
        pytest.fail("Should accept valid s3:// prefix")
    except Exception:
        # any other error is OK here because AWS isn't available in unit tests
        pass
