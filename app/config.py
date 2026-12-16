from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AWS ML Sentiment API"
    app_version: str = "1.0.0"
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"
    device: str = "auto"  # "auto", "cpu", or "cuda"
    max_length: int = 512
    max_batch_size: int = 32
    hf_home: str = str(Path.home() / ".cache" / "huggingface")
    log_level: str = "INFO"


settings = Settings()
