"""Inference backend selection. One instance per worker process (models load once)."""

from __future__ import annotations

from meetflow.config import get_settings
from meetflow.inference.base import Extractor, Segment, Transcriber

__all__ = [
    "Extractor", "Segment", "Transcriber", "extractor_name", "get_extractor", "get_transcriber",
    "reset_backends", "transcriber_name",
]

_transcriber: Transcriber | None = None
_extractor: Extractor | None = None


def get_transcriber() -> Transcriber:
    global _transcriber
    if _transcriber is None:
        settings = get_settings()
        if settings.inference_backend == "fake":
            from meetflow.inference.fake import FakeTranscriber

            _transcriber = FakeTranscriber(delay_seconds=settings.fake_transcribe_delay_seconds)
        else:
            from meetflow.inference.hf import WhisperTranscriber

            _transcriber = WhisperTranscriber(
                settings.asr_model, threads=settings.torch_threads, silence_rms=settings.asr_silence_rms
            )
    return _transcriber


def get_extractor() -> Extractor:
    global _extractor
    if _extractor is None:
        settings = get_settings()
        if settings.inference_backend == "fake":
            from meetflow.inference.fake import FakeExtractor

            _extractor = FakeExtractor(delay_seconds=settings.fake_extract_delay_seconds)
        else:
            from meetflow.inference.hf import LLMExtractor

            _extractor = LLMExtractor(
                settings.llm_model, threads=settings.torch_threads,
                max_new_tokens=settings.llm_max_new_tokens, dtype=settings.llm_dtype,
            )
    return _extractor


def transcriber_name() -> str:
    """Model name without loading the model (the LLM worker should never load Whisper)."""
    settings = get_settings()
    return "fake-transcriber" if settings.inference_backend == "fake" else settings.asr_model


def extractor_name() -> str:
    settings = get_settings()
    return "rules-extractor" if settings.inference_backend == "fake" else settings.llm_model


def reset_backends() -> None:
    global _transcriber, _extractor
    _transcriber = None
    _extractor = None
