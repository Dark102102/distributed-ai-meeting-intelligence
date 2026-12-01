"""Review-dashboard logic: turning table edits into API updates."""

from datetime import date, datetime, timezone

import pandas as pd

from ui.helpers import ago, clock, collect_changes, stage_durations, task_rows

ACTIONS = [
    {"id": "a1", "description": "Finish the migration", "owner": "Alex", "due_date": "2026-11-27",
     "due_date_text": "Friday", "source_start_seconds": 82.4, "review_status": "needs_review",
     "flags": ["merged_duplicate"]},
    {"id": "a2", "description": "Look into the flaky test", "owner": None, "due_date": None,
     "due_date_text": None, "source_start_seconds": 95.0, "review_status": "needs_review",
     "flags": ["missing_owner", "missing_due_date"]},
]


def _original():
    return {a["id"]: a for a in ACTIONS}


def test_unchanged_table_produces_no_updates():
    assert collect_changes(_original(), task_rows(ACTIONS)) == []


def test_edits_become_minimal_updates():
    table = task_rows(ACTIONS)
    table.loc[0, "Status"] = "✅ Approved"
    table.loc[1, "Owner"] = "Priya"
    table.loc[1, "Due date"] = pd.Timestamp("2026-12-01")
    assert collect_changes(_original(), table) == [
        {"id": "a1", "review_status": "approved"},
        {"id": "a2", "owner": "Priya", "due_date": "2026-12-01"},
    ]


def test_added_rows_become_new_tasks_and_deleted_rows_are_rejected():
    table = task_rows(ACTIONS).iloc[[0]]  # the reviewer deleted the second row
    new_row = {"id": None, "Status": "✅ Approved", "Task": "Book the retro room", "Owner": "Sam",
               "Deadline (as said)": None, "Due date": None, "Said at": None, "Check": None}
    blank_row = {**new_row, "Task": "  "}  # an empty row the editor left behind is ignored
    table = pd.concat([table, pd.DataFrame([new_row, blank_row])], ignore_index=True)
    assert collect_changes(_original(), table) == [
        {"review_status": "approved", "description": "Book the retro room", "owner": "Sam",
         "due_date_text": None, "due_date": None},
        {"id": "a2", "review_status": "rejected"},
    ]


def test_formatting_helpers():
    assert task_rows(ACTIONS).loc[1, "Check"] == "who?, no deadline"
    assert task_rows(ACTIONS).loc[0, "Due date"] == date(2026, 11, 27)
    assert clock(82.4) == "1:22" and clock(None) == ""
    now = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)
    assert ago("2026-11-23T11:50:00+00:00", now) == "10 min ago"
    assert stage_durations({"uploaded_at": "2026-11-23T12:00:00+00:00",
                            "preprocess_started_at": "2026-11-23T12:00:02+00:00"}) == [("Waiting in queue", 2.0)]
