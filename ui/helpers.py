"""Pure helpers for the review dashboard (no Streamlit calls, so they can be unit-tested)."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

ACTIVE = ("queued", "preprocessing", "transcribing", "stitching", "extracting")
STAGES = {
    "queued": ("Waiting in the queue", "gray"),
    "preprocessing": ("Converting the audio and cutting it into pieces", "blue"),
    "transcribing": ("Transcribing the pieces in parallel", "blue"),
    "stitching": ("Stitching the transcript back together", "blue"),
    "extracting": ("AI is finding tasks and decisions (the slowest step)", "violet"),
    "ready_for_review": ("Ready for review", "orange"),
    "completed": ("Review completed", "green"),
    "failed": ("Failed", "red"),
}
REVIEW_LABELS = {"needs_review": "🟡 To review", "approved": "✅ Approved", "rejected": "❌ Rejected"}
REVIEW_VALUES = {label: value for value, label in REVIEW_LABELS.items()}
FLAG_LABELS = {
    "missing_owner": "who?",
    "owner_unclear": "owner unclear",
    "owner_not_in_transcript": "owner not heard",
    "missing_due_date": "no deadline",
    "due_date_unresolved": "check date",
    "due_date_not_in_transcript": "deadline not heard",
    "timestamp_adjusted": "time adjusted",
    "merged_duplicate": "said more than once",
}
STAGE_STEPS = (
    ("Waiting in queue", "uploaded_at", "preprocess_started_at"),
    ("Preprocessing (ffmpeg + chunking)", "preprocess_started_at", "preprocess_finished_at"),
    ("Transcription (parallel workers)", "preprocess_finished_at", "transcribe_finished_at"),
    ("Stitching", "transcribe_finished_at", "stitch_finished_at"),
    ("AI extraction", "stitch_finished_at", "ready_for_review_at"),
)


def clock(seconds: float | None) -> str:
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return ""
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def ago(iso: str, now: datetime | None = None) -> str:
    then = datetime.fromisoformat(iso)
    delta = ((now or datetime.now(timezone.utc)) - then).total_seconds()
    if delta < 60:
        return "just now"
    if delta < 3600:
        return f"{int(delta // 60)} min ago"
    if delta < 86400:
        return f"{int(delta // 3600)} h ago"
    return then.strftime("%b %d")


def stage_durations(timings: dict[str, str]) -> list[tuple[str, float]]:
    out = []
    for label, start, end in STAGE_STEPS:
        if start in timings and end in timings:
            seconds = (datetime.fromisoformat(timings[end]) - datetime.fromisoformat(timings[start])).total_seconds()
            out.append((label, max(0.0, seconds)))
    return out


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def as_iso_date(value: Any) -> str | None:
    if is_blank(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    return str(value)[:10]


def task_rows(actions: list[dict]) -> pd.DataFrame:
    """API action items -> the editable review table."""
    return pd.DataFrame([{
        "id": a["id"],
        "Status": REVIEW_LABELS[a["review_status"]],
        "Task": a["description"],
        "Owner": a["owner"] or "",
        "Deadline (as said)": a["due_date_text"] or "",
        "Due date": date.fromisoformat(a["due_date"]) if a["due_date"] else None,
        "Said at": clock(a["source_start_seconds"]),
        "Check": ", ".join(FLAG_LABELS[f] for f in a["flags"] if f in FLAG_LABELS),
    } for a in actions], columns=["id", "Status", "Task", "Owner", "Deadline (as said)", "Due date", "Said at",
                                  "Check"])


def collect_changes(original: dict[str, dict], edited: pd.DataFrame) -> list[dict]:
    """The edited review table -> PATCH /tasks updates (changed fields only, plus added rows).

    Rows the reviewer deleted are sent as rejected, so nothing silently disappears.
    """
    changes: list[dict] = []
    seen = set()
    for row in edited.to_dict("records"):
        values = {
            "review_status": REVIEW_VALUES.get(row.get("Status"), "approved"),
            "description": "" if is_blank(row.get("Task")) else str(row["Task"]).strip(),
            "owner": None if is_blank(row.get("Owner")) else str(row["Owner"]).strip(),
            "due_date_text": None if is_blank(row.get("Deadline (as said)")) else str(row["Deadline (as said)"]).strip(),
            "due_date": as_iso_date(row.get("Due date")),
        }
        task_id = row.get("id")
        if is_blank(task_id):
            if values["description"]:
                changes.append(values)
            continue
        seen.add(task_id)
        before = original[task_id]
        diff = {k: v for k, v in values.items() if v != before.get(k) and not (k == "description" and not v)}
        if diff:
            changes.append({"id": task_id, **diff})
    for task_id in original.keys() - seen:
        if original[task_id]["review_status"] != "rejected":
            changes.append({"id": task_id, "review_status": "rejected"})
    return changes
