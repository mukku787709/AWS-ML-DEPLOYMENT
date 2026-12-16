"""Pre-download the configured Hugging Face model into the local cache."""

import os

from app.config import settings
from app.model import SentimentModel


def main() -> None:
    os.environ.setdefault("HF_HOME", settings.hf_home)
    model = SentimentModel(
        model_name=settings.model_name,
        device=settings.device,
        max_length=settings.max_length,
    )
    model.load()
    print(f"Cached model '{model.model_name}' in '{settings.hf_home}'.")


if __name__ == "__main__":
    main()
