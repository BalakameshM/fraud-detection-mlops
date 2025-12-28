# src/api/schemas.py
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    artifacts_dir: str


class PredictRequest(BaseModel):
    # raw input row as dict (TransactionAmt, ProductCD, card*, addr*, etc.)
    row: Dict[str, Any] = Field(..., description="Single transaction record as key-value pairs")


class PredictBatchRequest(BaseModel):
    rows: List[Dict[str, Any]]


class PredictResponse(BaseModel):
    proba: float
    pred: int
    threshold: float


class PredictBatchResponse(BaseModel):
    threshold: float
    results: List[PredictResponse]
