"""A small pattern-based action/decision extractor.

It powers the fake backend and serves as a "basic" baseline to compare the LLM against.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from meetflow.inference.base import Segment

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_DUE = r"(?:\s+by\s+(?P<due>[^.?!,;]+?))?"
_END = r"\s*[.?!]?\s*$"

ACTION_PATTERNS = (
    # "Alex, please finish the migration by Friday."
    re.compile(r"^(?P<owner>[A-Z][a-zA-Z'-]+),\s*(?:please|can you|could you)\s+(?P<task>.+?)" + _DUE + _END),
    # "Sarah will review the API documentation."
    re.compile(
        r"^(?P<owner>[A-Z][a-zA-Z'-]+)\s+(?:will|needs to|is going to|should|has to)\s+(?P<task>.+?)" + _DUE + _END
    ),
    # "Can someone look into the flaky login test?"
    re.compile(r"^(?:can|could)\s+(?:someone|somebody|anyone)\s+(?P<task>.+?)" + _DUE + _END, re.I),
)
DECISION_PATTERN = re.compile(r"^(?:we|the team)\s+(?:decided|agreed)\s+(?:to|that)\s+(?P<text>.+?)" + _END, re.I)


def _capitalize(text: str) -> str:
    text = text.strip().rstrip(".!?")
    return text[:1].upper() + text[1:]


def extract_with_rules(segments: Sequence[Segment]) -> dict[str, list[dict[str, Any]]]:
    actions: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for seg in segments:
        for sentence in _SENTENCE_SPLIT.split(seg.text.strip()):
            sentence = sentence.strip()
            if not sentence:
                continue
            decision = DECISION_PATTERN.match(sentence)
            if decision:
                decisions.append({
                    "description": _capitalize(decision["text"]),
                    "source_start_seconds": seg.start,
                    "source_end_seconds": seg.end,
                })
                continue
            for pattern in ACTION_PATTERNS:
                match = pattern.match(sentence)
                if match:
                    groups = match.groupdict()
                    due = (groups.get("due") or "").strip() or None
                    actions.append({
                        "description": _capitalize(groups["task"]),
                        "owner": groups.get("owner"),
                        "due_date_text": due,
                        "source_start_seconds": seg.start,
                        "source_end_seconds": seg.end,
                    })
                    break
    return {"actions": actions, "decisions": decisions}
