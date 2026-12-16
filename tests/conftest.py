from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


class FakeSentimentModel:
    """Lightweight deterministic predictor used for fast unit tests."""

    def __init__(self, loaded: bool = True) -> None:
        self.model_name = "mock/distilbert-sst2"
        self.device = "cpu"
        self._loaded = loaded

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def predict(self, text: str) -> dict[str, Any]:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for text in texts:
            is_negative = any(word in text.lower() for word in ("bad", "terrible", "hate"))
            if is_negative:
                results.append(
                    {
                        "label": "NEGATIVE",
                        "confidence": 0.96,
                        "scores": {"NEGATIVE": 0.96, "POSITIVE": 0.04},
                    }
                )
            else:
                results.append(
                    {
                        "label": "POSITIVE",
                        "confidence": 0.98,
                        "scores": {"POSITIVE": 0.98, "NEGATIVE": 0.02},
                    }
                )
        return results


@pytest.fixture
def client() -> TestClient:
    app = create_app(model=FakeSentimentModel(loaded=True))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def unloaded_client() -> TestClient:
    app = create_app(model=FakeSentimentModel(loaded=False))
    with TestClient(app) as test_client:
        yield test_client
