"""Review dashboard for the Meeting-to-Workflow service.

A thin client of the REST API (it never touches the database, queue or storage directly):
upload a recording, watch the distributed pipeline work, review the proposed tasks with the
audio evidence, and export the approved ones.

    API_URL=http://localhost:8000 streamlit run ui/app.py
"""

from __future__ import annotations

import os
from datetime import date
from typing import Any

import httpx
import pandas as pd
import streamlit as st
from helpers import (
    ACTIVE,
    REVIEW_LABELS,
    STAGES,
    ago,
    clock,
    collect_changes,
    stage_durations,
    task_rows,
)

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Meeting-to-Workflow", page_icon="📝", layout="wide")


# ---------------------------------------------------------------------------
# API access
# ---------------------------------------------------------------------------
class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def api(method: str, path: str, **kwargs: Any) -> httpx.Response:
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=120, **kwargs)
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the API at {API_URL} ({type(exc).__name__}). Is the service running?")
        st.stop()
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(response.status_code, str(detail))
    return response


@st.cache_data(max_entries=4, show_spinner="Loading the recording…")
def recording(meeting_id: str) -> tuple[bytes, str]:
    response = api("GET", f"/meetings/{meeting_id}/audio")
    return response.content, response.headers.get("content-type", "audio/mpeg")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def upload_page() -> None:
    st.header("Upload a meeting recording")
    st.caption("WAV or MP3, up to 16 minutes. Processing runs in the background on the server; "
               "you get a job ID immediately and can leave this page.")
    file = st.file_uploader("Recording", type=["wav", "mp3"])
    known = st.checkbox("I know the meeting date (so “Friday” can become a real date)", value=True)
    meeting_date = st.date_input("Meeting date", value=date.today(), disabled=not known)
    if st.button("Process meeting", type="primary", disabled=file is None):
        files = {"file": (file.name, file.getvalue(), file.type or "application/octet-stream")}
        data = {"meeting_date": meeting_date.isoformat()} if known else {}
        try:
            created = api("POST", "/meetings", files=files, data=data).json()
        except ApiError as exc:
            st.error(f"The upload was rejected: {exc.detail}")
            return
        st.session_state["meeting_id"] = created["id"]
        st.session_state["goto"] = "Meetings"
        st.rerun()


def meetings_page() -> None:
    meetings = api("GET", "/meetings", params={"limit": 50}).json()
    if not meetings:
        st.info("No meetings yet. Upload a recording to get started.")
        return
    ids = [m["id"] for m in meetings]
    labels = {m["id"]: f"{m['filename']} · {STAGES.get(m['status'], (m['status'],))[0]} · {ago(m['created_at'])}"
              for m in meetings}
    current = st.session_state.get("meeting_id")
    meeting_id = st.selectbox("Meeting", ids, index=ids.index(current) if current in ids else 0,
                              format_func=labels.get)
    st.session_state["meeting_id"] = meeting_id
    meeting_view(meeting_id)


def meeting_view(meeting_id: str) -> None:
    meeting = api("GET", f"/meetings/{meeting_id}").json()
    text, color = STAGES.get(meeting["status"], (meeting["status"], "gray"))
    st.subheader(meeting["filename"])
    st.badge(text, color=color)
    cols = st.columns(4)
    cols[0].metric("Length", clock(meeting["duration_seconds"]))
    cols[1].metric("Meeting date", meeting["meeting_date"] or "unknown")
    cols[2].metric("Audio pieces", meeting["progress"]["chunks_total"] or "–")
    cols[3].metric("Uploaded", ago(meeting["created_at"]))

    if meeting["status"] in ACTIVE:
        live_progress(meeting_id)
    elif meeting["status"] == "failed":
        st.error(f"Processing failed: {meeting['error_message']}")
        pipeline_details(meeting_id, meeting)
    else:
        review(meeting_id)


@st.fragment(run_every="2s")
def live_progress(meeting_id: str) -> None:
    meeting = api("GET", f"/meetings/{meeting_id}").json()
    if meeting["status"] not in ACTIVE:
        st.rerun()  # processing finished: redraw the whole page with the review screen
    progress = meeting["progress"]
    text = STAGES[meeting["status"]][0]
    st.progress(progress["percent"] / 100, text=f"{text} · {progress['percent']:.0f}%")
    chunk_table(meeting_id)
    st.caption("This page refreshes every 2 seconds. Each audio piece is a separate message on the "
               "queue; any free transcription worker can pick it up.")


def chunk_table(meeting_id: str) -> None:
    chunks = api("GET", f"/meetings/{meeting_id}/chunks").json()
    if not chunks:
        return
    icons = {"pending": "⏳ waiting", "running": "🎙️ transcribing", "done": "✅ done"}
    st.dataframe(
        pd.DataFrame([{
            "Piece": c["chunk_index"] + 1,
            "Audio": f"{clock(c['start_seconds'])}–{clock(c['end_seconds'])}",
            "Status": icons.get(c["status"], c["status"]),
            "Worker": (c["worker"] or "")[:12],
            "Attempts": c["attempt_count"],
            "Seconds": None if c["processing_seconds"] is None else round(c["processing_seconds"], 1),
        } for c in chunks]),
        hide_index=True, use_container_width=True,
    )


def review(meeting_id: str) -> None:
    results = api("GET", f"/meetings/{meeting_id}/results").json()
    meeting = results["meeting"]
    total = sum(seconds for _, seconds in stage_durations(meeting["timings"]))
    if total:
        st.caption(f"Processed in {total:.0f} s · transcription by {meeting['stats'].get('transcriber', '?')} · "
                   f"extraction by {meeting['stats'].get('extractor', '?')}")
    tasks_tab, decisions_tab, transcript_tab, details_tab = st.tabs(
        [f"Tasks ({len(results['actions'])})", f"Decisions ({len(results['decisions'])})", "Transcript",
         "Pipeline details"])
    with tasks_tab:
        task_editor(meeting_id, results)
    with decisions_tab:
        if not results["decisions"]:
            st.info("No decisions were found.")
        for decision in results["decisions"]:
            st.markdown(f"**{clock(decision['source_start_seconds'])}** · {decision['description']}")
    with transcript_tab:
        audio, media_type = recording(meeting_id)
        st.audio(audio, format=media_type)
        st.dataframe(pd.DataFrame([{"At": clock(s["start_seconds"]), "Text": s["text"]}
                                   for s in results["transcript"]]), hide_index=True, use_container_width=True)
    with details_tab:
        pipeline_details(meeting_id, meeting)


def task_editor(meeting_id: str, results: dict) -> None:
    actions = results["actions"]
    completed = results["meeting"]["status"] == "completed"
    st.markdown("Check each task the AI proposed: fix the owner or deadline, approve or reject it, "
                "or add a task it missed in the empty last row. Only **approved** tasks are exported.")
    original = {a["id"]: a for a in actions}
    table = task_rows(actions)
    version = st.session_state.setdefault("editor_version", 0)
    edited = st.data_editor(
        table,
        key=f"tasks-{meeting_id}-{version}",
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        column_config={
            "id": None,
            "Status": st.column_config.SelectboxColumn(options=list(REVIEW_LABELS.values()), required=True,
                                                       default=REVIEW_LABELS["approved"], width="medium"),
            "Task": st.column_config.TextColumn(required=True, width="large"),
            "Owner": st.column_config.TextColumn(width="small"),
            "Deadline (as said)": st.column_config.TextColumn(width="small"),
            "Due date": st.column_config.DateColumn(format="YYYY-MM-DD", width="small"),
            "Said at": st.column_config.TextColumn(disabled=True, width="small"),
            "Check": st.column_config.TextColumn(disabled=True, help="Why a person should double-check this task"),
        },
    )

    changes = collect_changes(original, edited)
    left, middle, right = st.columns([1, 1, 2])
    if left.button(f"Save {len(changes)} change(s)" if changes else "Saved", type="primary", disabled=not changes):
        try:
            api("PATCH", f"/meetings/{meeting_id}/tasks", json={"tasks": changes})
        except ApiError as exc:
            st.error(exc.detail)
        else:
            st.session_state["editor_version"] = version + 1
            st.toast(f"Saved {len(changes)} change(s)")
            st.rerun()
    pending = sum(a["review_status"] == "needs_review" for a in actions)
    if middle.button("Finish review", disabled=bool(changes) or completed,
                     help="Every task must be approved or rejected first" if pending else None):
        try:
            api("PATCH", f"/meetings/{meeting_id}/tasks", json={"finalize": True})
        except ApiError as exc:
            st.warning(exc.detail)
        else:
            st.rerun()
    with right:
        approved = sum(a["review_status"] == "approved" for a in actions)
        if approved and not changes:
            c1, c2 = st.columns(2)
            c1.download_button("Download CSV", api("GET", f"/meetings/{meeting_id}/export",
                                                   params={"format": "csv"}).content,
                               file_name=f"{results['meeting']['filename']}-tasks.csv", mime="text/csv")
            c2.download_button("Download JSON", api("GET", f"/meetings/{meeting_id}/export",
                                                    params={"format": "json"}).content,
                               file_name=f"{results['meeting']['filename']}-tasks.json", mime="application/json")
        else:
            st.caption("Save your changes and approve at least one task to export." if changes or not approved
                       else "")
    if completed:
        st.success("Review completed. You can still make corrections and export again.")

    evidence(meeting_id, actions, results["transcript"])


def evidence(meeting_id: str, actions: list[dict], transcript: list[dict]) -> None:
    timed = [a for a in actions if a["source_start_seconds"] is not None]
    if not timed:
        return
    st.divider()
    st.markdown("#### 🎧 Check the evidence")
    choice = st.selectbox("Task", timed, format_func=lambda a: f"{clock(a['source_start_seconds'])} · {a['description']}")
    start = choice["source_start_seconds"]
    audio, media_type = recording(meeting_id)
    st.audio(audio, format=media_type, start_time=max(0, int(start) - 1))
    for seg in transcript:
        if start - 12 <= seg["start_seconds"] <= start + 12:
            line = f"`{clock(seg['start_seconds'])}` {seg['text']}"
            st.markdown(f"**{line}**" if abs(seg["start_seconds"] - start) < 0.6 else line)


def pipeline_details(meeting_id: str, meeting: dict) -> None:
    st.markdown("**Time spent in each stage**")
    durations = stage_durations(meeting["timings"])
    if durations:
        longest = max(seconds for _, seconds in durations) or 1.0
        st.dataframe(
            pd.DataFrame([{"Stage": label, "Seconds": round(seconds, 1), "Share": seconds}
                          for label, seconds in durations]),
            hide_index=True,
            column_config={"Share": st.column_config.ProgressColumn(" ", min_value=0, max_value=longest,
                                                                    format=" ")},
        )
    st.markdown("**Audio pieces and the workers that transcribed them**")
    chunk_table(meeting_id)
    stats = meeting["stats"]
    if stats:
        st.markdown("**Extraction details**")
        st.json({k: v for k, v in stats.items()}, expanded=False)


@st.fragment(run_every="3s")
def system_page() -> None:
    st.header("System status")
    try:
        health = httpx.get(f"{API_URL}/health", timeout=10).json()
    except (httpx.HTTPError, ValueError):
        st.error(f"Cannot reach the API at {API_URL}.")
        return
    cols = st.columns(len(health["checks"]) + 1)
    cols[0].metric("API", "ok")
    for col, (name, value) in zip(cols[1:], health["checks"].items()):
        col.metric(name.capitalize(), "ok" if value == "ok" else "down")
    st.markdown("**Messages waiting in each queue**")
    queues = api("GET", "/system/queues").json()
    for col, (name, depth) in zip(st.columns(len(queues)), queues.items()):
        col.metric(name, depth)
    active = [m for m in api("GET", "/meetings", params={"limit": 50}).json() if m["status"] in ACTIVE]
    st.markdown(f"**Meetings being processed: {len(active)}**")
    for m in active:
        st.progress(m["progress"]["percent"] / 100, text=f"{m['filename']} · {STAGES[m['status']][0]}")
    st.caption("Refreshes every 3 seconds.")


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
if "goto" in st.session_state:
    st.session_state["page"] = st.session_state.pop("goto")
with st.sidebar:
    st.title("📝 Meeting-to-Workflow")
    st.caption("Meeting recordings in, reviewed action items out.")
    page = st.radio("Go to", ["New meeting", "Meetings", "System"], key="page", label_visibility="collapsed")
    st.divider()
    st.caption(f"API: {API_URL}")

if page == "New meeting":
    upload_page()
elif page == "Meetings":
    meetings_page()
else:
    system_page()
