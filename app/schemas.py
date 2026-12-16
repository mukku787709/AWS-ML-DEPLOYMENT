from pydantic import BaseModel, Field, field_validator


def _validate_non_empty_text(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("Text must not be empty or whitespace only.")
    return stripped


class PredictRequest(BaseModel):
    """Single-text inference request payload."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Input text to classify.",
        examples=["Deploying ML models on AWS EC2 with FastAPI is super clean!"],
    )

    @field_validator("text")
    @classmethod
    def check_text_not_blank(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class BatchPredictRequest(BaseModel):
    """Batch inference request payload."""

    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=32,
        description="List of input texts to classify.",
        examples=[["I love this product!", "The service was terrible."]],
    )

    @field_validator("texts")
    @classmethod
    def check_texts_not_blank(cls, values: list[str]) -> list[str]:
        return [_validate_non_empty_text(item) for item in values]


class PredictionResult(BaseModel):
    """Sentiment classification output for a single input."""

    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    scores: dict[str, float]


class PredictResponse(BaseModel):
    """Response for single-text prediction."""

    model: str
    prediction: PredictionResult
    latency_ms: float


class BatchPredictResponse(BaseModel):
    """Response for batch prediction."""

    model: str
    predictions: list[PredictionResult]
    count: int
    latency_ms: float


class HealthResponse(BaseModel):
    """Service health and model readiness response."""

    status: str
    model_loaded: bool
    model_name: str
    device: str
