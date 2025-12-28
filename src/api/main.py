# src/api/main.py
from __future__ import annotations

from fastapi import FastAPI
from src.api.router import router

app = FastAPI(title="Fraud Detection MLOps API", version="1.0.0")
app.include_router(router)
