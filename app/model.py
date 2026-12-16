from __future__ import annotations

import logging
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class Predictor(Protocol):
    """Interface implemented by ML model wrappers for inference."""

    model_name: str
    device: str

    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def predict(self, text: str) -> dict[str, Any]: ...

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]: ...


class SentimentModel:
    """PyTorch + Hugging Face sequence classification wrapper."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self._requested_device = device
        self.device = device
        self.max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Load Hugging Face tokenizer and PyTorch model into memory."""
        if self.is_loaded:
            return

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        if self._requested_device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self._requested_device

        logger.info("Loading model '%s' on device '%s'...", self.model_name, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()
        logger.info("Model '%s' loaded successfully.", self.model_name)

    def predict(self, text: str) -> dict[str, Any]:
        """Run sentiment classification on a single text."""
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Run sentiment classification on a batch of texts."""
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded. Call load() before predicting.")
        if not texts:
            return []

        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: tensor.to(self.device) for key, tensor in encoded.items()}

        with self._torch.inference_mode():
            outputs = self._model(**encoded)
            probabilities = self._torch.softmax(outputs.logits, dim=-1).cpu().tolist()

        id2label: dict[int, str] = self._model.config.id2label
        results: list[dict[str, Any]] = []

        for probs in probabilities:
            scores = {
                str(id2label[idx]): round(float(score), 6)
                for idx, score in enumerate(probs)
            }
            best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
            results.append(
                {
                    "label": str(id2label[best_idx]),
                    "confidence": round(float(probs[best_idx]), 6),
                    "scores": scores,
                }
            )

        return results
