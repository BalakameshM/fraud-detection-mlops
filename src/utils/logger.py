# src/utils/logger.py
from __future__ import annotations

import logging
import os
from typing import Optional


def get_logger(name: str = "fraud-mlops", level: Optional[str] = None) -> logging.Logger:
    """
    Consistent logger across repo.
    Usage:
        from src.utils.logger import get_logger
        log = get_logger(__name__)
        log.info("...")
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger  # already configured

    lvl = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    logger.setLevel(getattr(logging, lvl, logging.INFO))

    handler = logging.StreamHandler()
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False
    return logger
