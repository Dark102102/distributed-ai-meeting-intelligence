"""Deterministic stand-ins for Whisper and the LLM.

Used by the test suite and by load experiments, where a fixed, configurable delay isolates
queue/worker behaviour from model latency.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from datetime import date

from meetflow.inference.base import Segment
from meetflow.inference.rules import extract_with_rules

FAKE_SCRIPT = (
    "Good morning everyone, let's get started with the weekly sync.",
    "Alex, please finish the database migration by Friday.",
    "We decided to ship the beta to the pilot customers next week.",
    "Sarah will review the API documentation.",
    "Can someone look into the flaky login test?",
    "Priya needs to update the onboarding guide by December 4.",
    "We agreed to move the retro to Thursday afternoon.",
    "Let's move on to the next item.",
)
SEGMENT_SECONDS = 5.0


class FakeTranscriber:
    """Emits one scripted line every 5 seconds of absolute meeting time.

    Output depends only on absolute time, so two overlapping chunks produce the same segments in
    their overlap: exactly the duplication the stitcher must remove.
    """

    name = "fake-transcriber"

    def __init__(self, delay_seconds: float = 0.0):
        self.delay_seconds = delay_seconds

    def transcribe(self, audio_path: str, offset_seconds: float, duration_seconds: float) -> list[Segment]:
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        end = offset_seconds + duration_seconds
        t = math.ceil(offset_seconds / SEGMENT_SECONDS - 1e-9) * SEGMENT_SECONDS
        segments = []
        while t < end - 1e-6:
            line = FAKE_SCRIPT[int(round(t / SEGMENT_SECONDS)) % len(FAKE_SCRIPT)]
            segments.append(Segment(start=t, end=min(t + SEGMENT_SECONDS, end), text=line))
            t += SEGMENT_SECONDS
        return segments


class FakeExtractor:
    """Rule-based extractor that returns JSON text, like an LLM would."""

    name = "rules-extractor"

    def __init__(self, delay_seconds: float = 0.0):
        self.delay_seconds = delay_seconds

    def extract(self, segments: Sequence[Segment], meeting_date: date | None) -> str:
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        return json.dumps(extract_with_rules(segments))
