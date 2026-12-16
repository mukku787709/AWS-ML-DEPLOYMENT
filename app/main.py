from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status

from app.config import settings
from app.model import Predictor, SentimentModel
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictionResult,
    PredictRequest,
    PredictResponse,
)

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the ML model on startup unless one was injected for testing."""
    os.environ.setdefault("HF_HOME", settings.hf_home)

    if getattr(app.state, "model", None) is None:
        model = SentimentModel(
            model_name=settings.model_name,
            device=settings.device,
            max_length=settings.max_length,
        )
        model.load()
        app.state.model = model

    yield


def create_app(model: Predictor | None = None) -> FastAPI:
    """Application factory enabling clean dependency injection in tests."""
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="PyTorch + Hugging Face NLP sentiment inference API deployed on AWS EC2.",
        lifespan=lifespan,
    )
    if model is not None:
        application.state.model = model

    def get_model(request: Request) -> Predictor:
        loaded_model: Predictor | None = getattr(request.app.state, "model", None)
        if loaded_model is None or not loaded_model.is_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not loaded yet.",
            )
        return loaded_model

    @application.get("/", tags=["meta"])
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/health",
        }

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health(request: Request) -> HealthResponse:
        loaded_model: Predictor | None = getattr(request.app.state, "model", None)
        is_ready = bool(loaded_model and loaded_model.is_loaded)
        if not is_ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not ready.",
            )
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_name=loaded_model.model_name,
            device=loaded_model.device,
        )

    @application.post("/predict", response_model=PredictResponse, tags=["inference"])
    def predict(
        payload: PredictRequest,
        predictor: Predictor = Depends(get_model),
    ) -> PredictResponse:
        start = time.perf_counter()
        raw = predictor.predict(payload.text)
        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        return PredictResponse(
            model=predictor.model_name,
            prediction=PredictionResult(**raw),
            latency_ms=latency_ms,
        )

    @application.post(
        "/predict/batch",
        response_model=BatchPredictResponse,
        tags=["inference"],
    )
    def predict_batch(
        payload: BatchPredictRequest,
        predictor: Predictor = Depends(get_model),
    ) -> BatchPredictResponse:
        if len(payload.texts) > settings.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Batch size exceeds maximum of {settings.max_batch_size}.",
            )

        start = time.perf_counter()
        raw_results = predictor.predict_batch(payload.texts)
        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        return BatchPredictResponse(
            model=predictor.model_name,
            predictions=[PredictionResult(**item) for item in raw_results],
            count=len(raw_results),
            latency_ms=latency_ms,
        )

    return application


app = create_app()
