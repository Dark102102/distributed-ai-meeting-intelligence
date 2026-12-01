"""Parse and validate extraction-model output. Unknown facts stay unknown.

The model's text is untrusted: it may wrap JSON in prose, return malformed items, invent an owner
who never spoke, or cite a timestamp that does not exist. This module turns raw output into
proposed records that only contain facts grounded in the transcript, plus review flags.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from meetflow.errors import MalformedModelOutput
from meetflow.inference.base import Segment
from meetflow.textutil import contains_phrase, normalize_text

_NULLISH = {"", "null", "none", "unknown", "n/a", "na", "tbd", "unassigned"}
_OWNER_PLACEHOLDERS = {
    "someone", "somebody", "anyone", "everyone", "everybody", "team", "the team", "we", "us",
    "they", "i", "me", "myself", "you", "all", "all of us",
}
_WEEKDAYS = {name: i for i, name in enumerate(
    ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"])}
_MONTHS = {name: i + 1 for i, name in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"])}
_MONTHS.update({name[:3]: num for name, num in list(_MONTHS.items())})
_MONTHS["sept"] = 9

# Flags recomputed from the current field values (after model output or reviewer edits).
DERIVED_FLAGS = ("missing_owner", "missing_due_date", "due_date_unresolved")


class RawAction(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    description: str = Field(min_length=3, max_length=500)
    owner: str | None = Field(default=None, max_length=100)
    due_date_text: str | None = Field(default=None, max_length=100)
    source_start_seconds: float = Field(ge=0)
    source_end_seconds: float | None = Field(default=None, ge=0)

    @field_validator("owner", "due_date_text", mode="before")
    @classmethod
    def _nullish_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().lower() in _NULLISH:
            return None
        return value


class RawDecision(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    description: str = Field(min_length=3, max_length=500)
    source_start_seconds: float = Field(ge=0)
    source_end_seconds: float | None = Field(default=None, ge=0)


@dataclass
class ParsedExtraction:
    actions: list[RawAction]
    decisions: list[RawDecision]
    dropped: int = 0  # items that failed schema validation


@dataclass
class ProposedAction:
    description: str
    owner: str | None
    due_date: date | None
    due_date_text: str | None
    source_start_seconds: float
    source_end_seconds: float | None
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["due_date"] = self.due_date.isoformat() if self.due_date else None
        return data


@dataclass
class ProposedDecision:
    description: str
    source_start_seconds: float
    source_end_seconds: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def parse_model_output(raw: str) -> ParsedExtraction:
    """Find the JSON object in the model's text and validate each item separately."""
    if not raw or not raw.strip():
        raise MalformedModelOutput("the model returned empty output")
    text = raw.strip()
    fence = _FENCE.search(text)
    if fence:
        text = fence.group(1).strip()
    if not text.startswith("{"):
        first, last = text.find("{"), text.rfind("}")
        if first == -1 or last <= first:
            raise MalformedModelOutput("no JSON object found in the model output")
        text = text[first:last + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MalformedModelOutput(f"invalid JSON ({exc.msg} at character {exc.pos})") from None
    if not isinstance(data, dict):
        raise MalformedModelOutput("the top-level JSON value must be an object")
    raw_actions, raw_decisions = data.get("actions", []), data.get("decisions", [])
    if not isinstance(raw_actions, list) or not isinstance(raw_decisions, list):
        raise MalformedModelOutput("'actions' and 'decisions' must be lists")

    actions, decisions, dropped = [], [], 0
    for item in raw_actions:
        try:
            actions.append(RawAction.model_validate(item))
        except ValidationError:
            dropped += 1
    for item in raw_decisions:
        try:
            decisions.append(RawDecision.model_validate(item))
        except ValidationError:
            dropped += 1
    if dropped and not actions and not decisions:
        raise MalformedModelOutput(f"all {dropped} items in the model output failed schema validation")
    return ParsedExtraction(actions, decisions, dropped)


def split_windows(segments: Sequence[Segment], window_seconds: float) -> list[list[Segment]]:
    """Group transcript segments into consecutive time windows for the extraction model."""
    if not segments:
        return []
    if window_seconds <= 0:
        return [list(segments)]
    windows: dict[int, list[Segment]] = {}
    for seg in segments:
        windows.setdefault(int(seg.start // window_seconds), []).append(seg)
    return [windows[key] for key in sorted(windows)]


def merge_parsed(parts: Sequence[ParsedExtraction]) -> ParsedExtraction:
    return ParsedExtraction(
        actions=[a for p in parts for a in p.actions],
        decisions=[d for p in parts for d in p.decisions],
        dropped=sum(p.dropped for p in parts),
    )


def resolve_due_date(text: str | None, meeting_date: date | None) -> date | None:
    """Turn due-date text into a date only when that is unambiguous; otherwise return None."""
    if not text or meeting_date is None:
        return None
    iso = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text.strip())
    if iso:
        try:
            return date(int(iso[1]), int(iso[2]), int(iso[3]))
        except ValueError:
            return None
    phrase = normalize_text(text)
    if phrase == "today":
        return meeting_date
    if phrase == "tomorrow":
        return meeting_date + timedelta(days=1)
    if phrase in _WEEKDAYS:
        delta = (_WEEKDAYS[phrase] - meeting_date.weekday()) % 7
        # "Friday" said on a Friday could mean today or next week: leave it for the reviewer.
        return None if delta == 0 else meeting_date + timedelta(days=delta)
    month_day = re.fullmatch(r"([a-z]+) (\d{1,2})(?:st|nd|rd|th)?", phrase)
    if month_day and month_day[1] in _MONTHS:
        try:
            resolved = date(meeting_date.year, _MONTHS[month_day[1]], int(month_day[2]))
        except ValueError:
            return None
        return resolved if resolved >= meeting_date else None
    return None


def derived_flags(owner: str | None, due_date: date | None, due_date_text: str | None) -> list[str]:
    flags = []
    if not owner:
        flags.append("missing_owner")
    if not due_date and not due_date_text:
        flags.append("missing_due_date")
    if due_date_text and not due_date:
        flags.append("due_date_unresolved")
    return flags


def merge_flags(existing: Sequence[str], owner: str | None, due_date: date | None, due_date_text: str | None) -> list[str]:
    kept = [f for f in existing if f not in DERIVED_FLAGS]
    return sorted(set(kept) | set(derived_flags(owner, due_date, due_date_text)))


def _snap_timestamp(t: float, segments: Sequence[Segment]) -> tuple[float, bool]:
    """Make sure a cited timestamp points at real transcript; snap to the nearest segment if not."""
    if not segments:
        return t, False
    for seg in segments:
        if seg.start - 0.5 <= t <= seg.end + 0.5:
            return t, False
    nearest = min(segments, key=lambda s: abs(s.start - t))
    return nearest.start, True


def _clean_description(text: str, owner: str | None = None, due_text: str | None = None) -> str:
    """Tidy a model-written description: drop a leading owner name and a trailing 'by <deadline>'."""
    text = " ".join(text.split()).rstrip(".!?")
    if owner and text.lower().startswith(owner.lower() + " "):
        text = text[len(owner) + 1:]
    if due_text and text.lower().endswith(f" by {due_text.lower()}"):
        text = text[: -len(due_text) - 4]
    return text[:1].upper() + text[1:]


_GROUNDING_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "about", "their", "your", "our", "his", "her",
    "will", "please", "each", "them", "they", "into", "onto", "all", "new", "any", "some", "its",
}


def _key_terms(text: str) -> set[str]:
    # The first five letters act as a crude stem: "explains" ~ "explaining", "costs" ~ "cost".
    return {w[:5] for w in normalize_text(text).split() if len(w) > 2 and w not in _GROUNDING_STOPWORDS}


def is_grounded(description: str, segments: Sequence[Segment], around: float,
                radius: float = 90.0, threshold: float = 0.5) -> bool:
    """True if most key words of the description were actually said near the cited time.

    This catches items a model invents or copies from its prompt example.
    """
    terms = _key_terms(description)
    if not terms or not segments:
        return bool(terms)
    nearby = [s for s in segments if s.start <= around + radius and s.end >= around - radius] or list(segments)
    context = set().union(*(_key_terms(s.text) for s in nearby))
    return len(terms & context) / len(terms) >= threshold


_TRAILING_DEADLINE = re.compile(r"^(?P<task>.+?),?\s+(?:by|on|before)\s+(?P<due>[^,]+)$", re.I)


_DATE_WORDS = re.compile(
    r"\b(?:today|tonight|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|weekend|"
    r"month|quarter|year|eod|eow|jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|"
    r"march|april|june|july|august|september|october|november|december|\d+(?:st|nd|rd|th)?)\b",
    re.I,
)


def _split_trailing_deadline(description: str, transcript: str) -> tuple[str, str | None]:
    """'Send the email on Thursday' -> ('Send the email', 'Thursday') if 'Thursday' was said.

    Only date-like phrases are moved ('...stand on onboarding' stays as it is).
    """
    match = _TRAILING_DEADLINE.match(description)
    if (match and _DATE_WORDS.search(match["due"]) and contains_phrase(match["due"], transcript)
            and len(match["task"].split()) >= 2):
        return match["task"], match["due"].strip()
    return description, None


def _term_overlap(a: str, b: str) -> float:
    ta, tb = _key_terms(a), _key_terms(b)
    return len(ta & tb) / min(len(ta), len(tb)) if ta and tb else 0.0


def _same_task(existing: ProposedAction, description: str, owner: str | None, start: float) -> bool:
    """Is this a restatement of an action already found (request + acceptance, recap, window overlap)?"""
    if existing.owner and owner and normalize_text(existing.owner) != normalize_text(owner):
        return False  # different people: "Lena and Marcus, each write a job description"
    overlap = _term_overlap(existing.description, description)
    if normalize_text(existing.description) == normalize_text(description) or overlap >= 0.6:
        return True
    return abs(existing.source_start_seconds - start) <= 30 and overlap >= 0.3 and bool(existing.owner and owner)


def postprocess(
    parsed: ParsedExtraction, segments: Sequence[Segment], meeting_date: date | None = None,
    report: dict | None = None,
) -> tuple[list[ProposedAction], list[ProposedDecision]]:
    """Ground, validate and de-duplicate model output. `report` (if given) receives counts."""
    transcript = normalize_text(" ".join(s.text for s in segments))
    ungrounded = 0

    ordered: list[ProposedAction] = []
    for item in sorted(parsed.actions, key=lambda a: a.source_start_seconds):
        flags: list[str] = []
        owner = item.owner
        if owner and normalize_text(owner) in _OWNER_PLACEHOLDERS:
            owner, flags = None, flags + ["owner_unclear"]
        elif owner and not contains_phrase(owner, transcript):
            owner, flags = None, flags + ["owner_not_in_transcript"]
        due_text = item.due_date_text
        if due_text and not contains_phrase(due_text, transcript):
            due_text, flags = None, flags + ["due_date_not_in_transcript"]
        due = resolve_due_date(due_text, meeting_date)
        start, adjusted = _snap_timestamp(item.source_start_seconds, segments)
        end = item.source_end_seconds
        if adjusted:
            flags.append("timestamp_adjusted")
            end = None
        if end is not None and end < start:
            end = None
        description = _clean_description(item.description, item.owner, item.due_date_text)
        if not due_text:
            description, due_text = _split_trailing_deadline(description, transcript)
            due = resolve_due_date(due_text, meeting_date)
        if not is_grounded(description, segments, start):
            ungrounded += 1
            continue

        # The same task stated again (request then acceptance, a recap, overlapping windows) is
        # merged into the first mention, keeping any owner or deadline the restatement adds.
        existing = next((a for a in ordered if _same_task(a, description, owner, start)), None)
        if existing is not None:
            existing.owner = existing.owner or owner
            if not existing.due_date_text and due_text:
                existing.due_date_text, existing.due_date = due_text, due
            existing.flags = sorted(set(existing.flags) | set(flags) | {"merged_duplicate"})
            continue
        ordered.append(ProposedAction(description, owner, due, due_text, round(start, 3), end, flags))

    decisions: list[ProposedDecision] = []
    for item in sorted(parsed.decisions, key=lambda d: d.source_start_seconds):
        description = re.sub(r"^(?:we\s+)?(?:decided|agreed)(?:\s+to|\s+that)?\s+", "",
                             _clean_description(item.description), flags=re.I)
        description = _clean_description(description)
        start, adjusted = _snap_timestamp(item.source_start_seconds, segments)
        if not is_grounded(description, segments, start):
            ungrounded += 1
            continue
        # The same decision restated ("add a reset page" / "agreed to build a reset page") is kept once.
        if any(_term_overlap(d.description, description) >= 0.6 for d in decisions):
            continue
        end = None if adjusted else item.source_end_seconds
        decisions.append(ProposedDecision(description, round(start, 3), end))

    # An "action" that just restates a decision ("Hire one data engineer...") is not a task. One with a
    # deadline is a real commitment that follows from the decision ("Marcus builds it by January"), so stays.
    restated = [a for a in ordered if re.match(r"^decide\b", a.description, re.I) or (
        not a.due_date_text and any(_term_overlap(a.description, d.description) >= 0.8 for d in decisions))]
    ordered = [a for a in ordered if a not in restated]

    for action in ordered:
        action.flags = merge_flags(action.flags, action.owner, action.due_date, action.due_date_text)
    if report is not None:
        report["ungrounded_items"] = ungrounded
        report["actions_restating_decisions"] = len(restated)
    return ordered, decisions
