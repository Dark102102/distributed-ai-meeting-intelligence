"""Merge chunk transcripts into one chronological transcript without overlap duplicates."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from meetflow.errors import StitchError
from meetflow.inference.base import Segment
from meetflow.textutil import normalize_text


@dataclass
class ChunkTranscript:
    index: int
    start: float
    end: float
    owned_start: float
    owned_end: float
    segments: list[Segment]


def stitch_chunks(chunks: Sequence[ChunkTranscript]) -> list[Segment]:
    """Combine chunk results that may arrive in any order.

    1. Sort by chunk index and require a complete 0..n-1 sequence.
    2. Keep a segment only from the chunk that owns its midpoint (see audio.plan_chunks), which
       removes the copies produced by the overlap.
    3. Where a boundary still repeats a few words ("...by Friday" / "Friday. Sarah will..."),
       trim the repeated words from the later segment.
    """
    if not chunks:
        return []
    ordered = sorted(chunks, key=lambda c: c.index)
    indexes = [c.index for c in ordered]
    if indexes != list(range(len(ordered))):
        raise StitchError(f"expected chunks 0..{len(ordered) - 1}, got {indexes}")

    last_index = ordered[-1].index
    kept: list[Segment] = []
    for chunk in ordered:
        for seg in chunk.segments:
            mid = (seg.start + seg.end) / 2
            owns = chunk.owned_start <= mid < chunk.owned_end
            if chunk.index == 0 and mid < chunk.owned_start:
                owns = True
            if chunk.index == last_index and mid >= chunk.owned_end:
                owns = True
            if owns:
                kept.append(Segment(seg.start, seg.end, seg.text, chunk.index))
    kept.sort(key=lambda s: (s.start, s.end))
    return _trim_boundary_repeats(kept)


def _trim_boundary_repeats(segments: list[Segment], max_words: int = 8) -> list[Segment]:
    out: list[Segment] = []
    for seg in segments:
        if out and seg.chunk_index != out[-1].chunk_index:
            prev = out[-1]
            if normalize_text(seg.text) == normalize_text(prev.text) and seg.start < prev.end:
                continue  # the same utterance heard by both chunks
            trimmed = _drop_repeated_prefix(prev.text, seg.text, max_words)
            if not trimmed.strip():
                continue
            seg = Segment(seg.start, seg.end, trimmed, seg.chunk_index)
        out.append(seg)
    return out


def _word_key(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.lower())


def _drop_repeated_prefix(prev: str, nxt: str, max_words: int) -> str:
    prev_words, next_words = prev.split(), nxt.split()
    # Require at least two repeated words so common single words are never trimmed.
    for k in range(min(max_words, len(prev_words), len(next_words)), 1, -1):
        if [_word_key(w) for w in prev_words[-k:]] == [_word_key(w) for w in next_words[:k]]:
            return " ".join(next_words[k:])
    return nxt
