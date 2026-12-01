"""Hugging Face backend helpers, tested without downloading any model."""

from datetime import date

import numpy as np
import pytest

from meetflow.extraction import merge_parsed, parse_model_output, split_windows
from meetflow.inference.base import Segment

hf = pytest.importorskip("meetflow.inference.hf", reason="numpy/torch extras not installed")


def test_whisper_output_becomes_absolute_segments_and_silence_is_dropped():
    rate = 16_000
    samples = np.zeros(10 * rate, dtype=np.float32)
    samples[: 5 * rate] = 0.1  # speech-level energy in the first 5 s, silence afterwards
    output = {"text": "Hello team. Thank you.", "chunks": [
        {"timestamp": (0.0, 4.5), "text": " Hello team."},
        {"timestamp": (6.0, None), "text": " Thank you."},  # hallucinated over silence
        {"timestamp": (4.5, 5.0), "text": "  "},
    ]}
    segments = hf.segments_from_whisper(output, samples, rate, offset=120.0, duration=10.0, silence_rms=0.002)
    assert segments == [Segment(120.0, 124.5, "Hello team.")]


def test_open_ended_last_timestamp_is_clamped_to_chunk_end():
    rate = 16_000
    samples = np.full(4 * rate, 0.1, dtype=np.float32)
    output = {"chunks": [{"timestamp": (1.0, None), "text": "and that's all"}]}
    assert hf.segments_from_whisper(output, samples, rate, 58.0, 4.0, 0.002) == [Segment(59.0, 62.0, "and that's all")]


def test_transcript_formatting_and_prompt_include_meeting_date():
    segments = [Segment(82.4, 88.0, "Alex, please finish the migration by Friday.")]
    assert hf.format_transcript(segments) == "[82.4] Alex, please finish the migration by Friday."
    extractor = object.__new__(hf.LLMExtractor)  # no model load needed for prompt building
    messages = extractor.build_messages(segments, date(2026, 11, 23))
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]  # one worked example
    assert "Never guess" in messages[0]["content"]
    assert messages[-1]["content"].startswith("Meeting date: 2026-11-23\nTranscript:\n[82.4] Alex")


def test_transcript_is_split_into_time_windows():
    segments = [Segment(t, t + 5, f"line {t}") for t in (0, 100, 299, 300, 650)]
    windows = split_windows(segments, 300)
    assert [[s.start for s in w] for w in windows] == [[0, 100, 299], [300], [650]]
    assert split_windows(segments, 0) == [segments]
    assert split_windows([], 300) == []


def test_window_results_are_merged():
    a = parse_model_output('{"actions": [{"description": "Do one", "source_start_seconds": 1}], "decisions": []}')
    b = parse_model_output('{"actions": [{"description": "Do two", "source_start_seconds": 400}, {"x": 1}]}')
    merged = merge_parsed([a, b])
    assert [x.description for x in merged.actions] == ["Do one", "Do two"] and merged.dropped == 1
