"""Interfaces that every inference backend (fake or Hugging Face) implements."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol


@dataclass(frozen=True)
class Segment:
    """A piece of transcript with absolute times (seconds from the start of the meeting)."""

    start: float
    end: float
    text: str
    chunk_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "text": self.text}

    @classmethod
    def from_dict(cls, data: dict[str, Any], chunk_index: int | None = None) -> Segment:
        return cls(float(data["start"]), float(data["end"]), str(data["text"]), chunk_index)


class Transcriber(Protocol):
    name: str

    def transcribe(self, audio_path: str, offset_seconds: float, duration_seconds: float) -> list[Segment]:
        """Transcribe one chunk file; return segments shifted by offset_seconds."""


class Extractor(Protocol):
    name: str

    def extract(self, segments: Sequence[Segment], meeting_date: date | None) -> str:
        """Return the model's raw text output, expected to contain a JSON object."""
