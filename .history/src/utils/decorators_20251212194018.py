# src/utils/decorators.py
from __future__ import annotations

import time
from functools import wraps
from typing import Callable, TypeVar, Any

from src.utils.logger import get_logger

F = TypeVar("F", bound=Callable[..., Any])
log = get_logger("fraud-mlops")


def timed(fn: F) -> F:
    """Log runtime of a function."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        out = fn(*args, **kwargs)
        dt = time.time() - t0
        log.info(f"{fn.__name__} took {dt:.2f}s")
        return out
    return wrapper  # type: ignore
