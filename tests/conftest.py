"""Test fixtures: SQLite + fakeredis + local storage + Celery eager mode (no Docker needed)."""

from __future__ import annotations

import shutil
import wave
from pathlib import Path

import fakeredis
import pytest

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def write_wav(path: Path, seconds: float, rate: int = 16_000, sampwidth: int = 2) -> Path:
    """Silent mono WAV. The fake transcriber ignores audio content, so silence is enough."""
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(sampwidth)
        handle.setframerate(rate)
        handle.writeframes(b"\x00" * sampwidth * int(seconds * rate))
    return path


@pytest.fixture()
def app_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("REDIS_URL", "redis://not-used-in-tests:6379/0")
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("INFERENCE_BACKEND", "fake")
    monkeypatch.setenv("MIN_DURATION_SECONDS", "1")
    monkeypatch.setenv("LOCK_WAIT_SECONDS", "0.3")

    from meetflow import db, inference, redis_client, storage
    from meetflow.config import get_settings
    from meetflow.worker.celery_app import celery_app

    get_settings.cache_clear()
    db.reset_engine()
    storage.reset_storage()
    inference.reset_backends()
    redis_client.set_redis(fakeredis.FakeRedis(decode_responses=True))
    celery_app.conf.task_always_eager = True
    db.init_db()
    yield tmp_path
    db.reset_engine()
    storage.reset_storage()
    inference.reset_backends()
    redis_client.set_redis(None)
    get_settings.cache_clear()


@pytest.fixture()
def client(app_env):
    from fastapi.testclient import TestClient

    from meetflow.api.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def wav_factory(tmp_path):
    def make(seconds: float, name: str = "meeting.wav", rate: int = 16_000, sampwidth: int = 2) -> Path:
        return write_wav(tmp_path / name, seconds, rate, sampwidth)

    return make
