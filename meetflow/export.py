"""Render approved action items as CSV or JSON."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from datetime import datetime, timezone

from meetflow.models import ActionItem, MeetingJob

EXPORT_FIELDS = (
    "id", "description", "owner", "due_date", "due_date_text",
    "source_start_seconds", "source_end_seconds", "origin",
)


def _row(item: ActionItem) -> dict:
    return {
        "id": str(item.id),
        "description": item.description,
        "owner": item.owner,
        "due_date": item.due_date.isoformat() if item.due_date else None,
        "due_date_text": item.due_date_text,
        "source_start_seconds": item.source_start_seconds,
        "source_end_seconds": item.source_end_seconds,
        "origin": item.origin,
    }


def render_csv(items: Sequence[ActionItem]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_FIELDS)
    writer.writeheader()
    for item in items:
        writer.writerow({k: ("" if v is None else v) for k, v in _row(item).items()})
    return buffer.getvalue()


def render_json(job: MeetingJob, items: Sequence[ActionItem]) -> str:
    return json.dumps({
        "meeting_id": str(job.id),
        "filename": job.filename,
        "meeting_date": job.meeting_date.isoformat() if job.meeting_date else None,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "tasks": [_row(item) for item in items],
    }, indent=2)
