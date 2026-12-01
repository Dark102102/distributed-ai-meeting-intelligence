"""Service configuration, read from environment variables (and an optional .env file)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Infrastructure endpoints
    database_url: str = "postgresql+psycopg://meetflow:meetflow@localhost:5432/meetflow"
    redis_url: str = "redis://localhost:6379/0"

    # Object storage
    storage_backend: Literal["local", "gcs"] = "local"
    local_storage_dir: str = "./data/storage"
    gcs_bucket: str | None = None

    # Upload validation. The service targets 5-15 minute meetings; the lower bound is
    # configurable so short clips can be used in tests and demos.
    max_upload_mb: int = 100
    min_duration_seconds: float = 10.0
    max_duration_seconds: float = 960.0

    # Chunking
    chunk_seconds: float = 60.0
    chunk_overlap_seconds: float = 2.0
    min_last_chunk_seconds: float = 5.0

    # Inference
    inference_backend: Literal["fake", "hf"] = "fake"
    fake_transcribe_delay_seconds: float = 0.0
    fake_extract_delay_seconds: float = 0.0
    asr_model: str = "openai/whisper-base.en"
    llm_model: str = "Qwen/Qwen3-1.7B"
    llm_dtype: Literal["float32", "bfloat16"] = "float32"
    llm_max_new_tokens: int = 1024
    torch_threads: int = 0  # 0 = let PyTorch decide
    asr_silence_rms: float = 0.002
    # The transcript is sent to the extraction model in windows of this many seconds
    # (0 = the whole transcript in one call). Smaller windows bound latency and context length.
    extract_window_seconds: float = 120.0

    # Reliability
    task_max_retries: int = 3
    lock_timeout_seconds: int = 30  # lease: a crashed holder releases the lock after this long
    lock_wait_seconds: float = 10.0  # a contender gives up after this long and the task is retried
    broker_visibility_timeout: int = 900

    # Testing: run Celery tasks inline instead of through the broker
    celery_task_always_eager: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
