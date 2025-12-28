# src/api/router.py
from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.schemas import (
    HealthResponse,
    PredictRequest,
    PredictBatchRequest,
    PredictResponse,
    PredictBatchResponse,
)
from src.api.dependencies import get_model_bundle, predict_one, predict_batch, ModelBundle

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(bundle: ModelBundle = Depends(get_model_bundle)):
    return HealthResponse(
        status="ok",
        model_loaded=True,
        artifacts_dir=bundle.artifacts_dir,
    )


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, bundle: ModelBundle = Depends(get_model_bundle)):
    proba, pred = predict_one(req.row, bundle)
    return PredictResponse(proba=proba, pred=pred, threshold=bundle.threshold)


@router.post("/predict_batch", response_model=PredictBatchResponse)
def predict_batch_api(req: PredictBatchRequest, bundle: ModelBundle = Depends(get_model_bundle)):
    preds = predict_batch(req.rows, bundle)
    results = [PredictResponse(proba=p, pred=y, threshold=bundle.threshold) for p, y in preds]
    return PredictBatchResponse(threshold=bundle.threshold, results=results)
