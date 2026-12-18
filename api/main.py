"""FastAPI REST inference service for FAKTRIX — AI-Based Fake News Detector."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.predict import FaktrixPredictor

app = FastAPI(
    title="FAKTRIX — AI-Based Fake News Detector API",
    description="Real-time fake news classification and explainability API by Team Manila (DOOMSNIGHT ML Sprint 2026).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ArticleRequest(BaseModel):
    title: str = Field(default="", description="Optional news headline")
    text: str = Field(..., min_length=10, description="Article body or claim text to verify")


class BatchArticleRequest(BaseModel):
    articles: List[ArticleRequest] = Field(..., min_length=1, max_length=50)


class PredictionResponse(BaseModel):
    verdict: str
    confidence: float
    fake_probability: float
    real_probability: float
    engine: str
    stylometric_cues: Dict[str, float]
    top_signals: List[Dict[str, Any]]


@lru_cache(maxsize=1)
def get_predictor() -> FaktrixPredictor:
    return FaktrixPredictor()


@app.get("/health")
def health_check() -> Dict[str, str]:
    try:
        pred = get_predictor()
        return {"status": "ok", "engine": pred.engine}
    except FileNotFoundError as exc:
        return {"status": "model_not_trained", "detail": str(exc)}


@app.post("/predict", response_model=PredictionResponse)
def predict_article(payload: ArticleRequest) -> Dict[str, Any]:
    try:
        predictor = get_predictor()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return predictor.predict(text=payload.text, title=payload.title).to_dict()


@app.post("/predict/batch")
def predict_batch(payload: BatchArticleRequest) -> Dict[str, List[Dict[str, Any]]]:
    try:
        predictor = get_predictor()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "results": [
            predictor.predict(text=item.text, title=item.title).to_dict()
            for item in payload.articles
        ]
    }
