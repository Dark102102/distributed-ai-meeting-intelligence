import csv
import io
import uuid

from meetflow.config import get_settings
from tests.conftest import needs_ffmpeg


def _upload(client, path, **data):
    with open(path, "rb") as handle:
        return client.post("/meetings", files={"file": (path.name, handle, "audio/wav")}, data=data)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "checks": {"database": "ok", "redis": "ok", "storage": "ok"}}


def test_rejects_unsupported_file_type(client):
    response = client.post("/meetings", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_rejects_empty_file(client):
    response = client.post("/meetings", files={"file": ("empty.wav", b"", "audio/wav")})
    assert response.status_code == 422 and "empty" in response.json()["detail"]


def test_rejects_file_that_is_not_audio(client):
    response = client.post("/meetings", files={"file": ("fake.wav", b"definitely not audio " * 50, "audio/wav")})
    assert response.status_code == 422 and "header" in response.json()["detail"]


def test_rejects_too_short_and_too_long_recordings(client, wav_factory):
    assert _upload(client, wav_factory(0.5, "short.wav")).status_code == 422
    # 20 minutes at a tiny sample rate keeps the test file small.
    response = _upload(client, wav_factory(20 * 60, "long.wav", rate=1000, sampwidth=1))
    assert response.status_code == 422 and "supported length" in response.json()["detail"]


def test_rejects_oversized_upload(client, wav_factory, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()
    assert _upload(client, wav_factory(40)).status_code == 413  # ~1.3 MB


def test_rejects_bad_meeting_date(client, wav_factory):
    assert _upload(client, wav_factory(30), meeting_date="next friday").status_code == 422


def test_unknown_meeting_returns_404(client):
    meeting_id = uuid.uuid4()
    assert client.get(f"/meetings/{meeting_id}").status_code == 404
    assert client.get(f"/meetings/{meeting_id}/results").status_code == 404
    assert client.get(f"/meetings/{meeting_id}/export").status_code == 404


def test_review_is_rejected_before_processing_finishes(client, app_env):
    from meetflow.db import session_scope
    from meetflow.models import MeetingJob

    meeting_id = uuid.uuid4()
    with session_scope() as session:
        session.add(MeetingJob(id=meeting_id, filename="x.wav", audio_key="k", status="transcribing"))
    assert client.patch(f"/meetings/{meeting_id}/tasks", json={"tasks": []}).status_code == 409
    assert client.get(f"/meetings/{meeting_id}/export").status_code == 409
    assert client.get(f"/meetings/{meeting_id}/results").json()["partial"] is True


@needs_ffmpeg
def test_upload_process_review_and_export(client, wav_factory, app_env):
    response = _upload(client, wav_factory(130, "standup.wav"), meeting_date="2026-11-23")
    assert response.status_code == 202
    created = response.json()
    assert created["status"] == "queued" and response.headers["location"] == f"/meetings/{created['id']}"
    meeting_id = created["id"]

    # Celery runs eagerly in tests, so the whole pipeline has finished by now.
    meeting = client.get(f"/meetings/{meeting_id}").json()
    assert meeting["status"] == "ready_for_review", meeting["error_message"]
    assert meeting["progress"] == {"stage": "ready_for_review", "percent": 100.0, "chunks_total": 3,
                                   "chunks_done": 3}
    assert {"uploaded_at", "preprocess_finished_at", "transcribe_finished_at", "ready_for_review_at"} <= set(
        meeting["timings"])

    chunks = client.get(f"/meetings/{meeting_id}/chunks").json()
    assert [(c["chunk_index"], c["status"], c["attempt_count"]) for c in chunks] == [(0, "done", 1), (1, "done", 1),
                                                                                       (2, "done", 1)]
    recording = client.get(f"/meetings/{meeting_id}/audio")
    assert recording.headers["content-type"] == "audio/wav"
    assert recording.content == (app_env / "standup.wav").read_bytes()

    results = client.get(f"/meetings/{meeting_id}/results").json()
    assert results["partial"] is False
    starts = [s["start_seconds"] for s in results["transcript"]]
    assert starts == sorted(starts) and len(starts) == 26  # one fake line every 5 s, no overlap duplicates
    actions = {a["description"]: a for a in results["actions"]}
    assert set(actions) == {"Finish the database migration", "Review the API documentation",
                            "Look into the flaky login test", "Update the onboarding guide"}
    assert actions["Finish the database migration"]["owner"] == "Alex"
    assert actions["Finish the database migration"]["due_date"] == "2026-11-27"  # "Friday" after Monday 11/23
    assert actions["Update the onboarding guide"]["due_date"] == "2026-12-04"
    assert actions["Look into the flaky login test"]["owner"] is None
    assert "missing_owner" in actions["Look into the flaky login test"]["flags"]
    assert all(a["review_status"] == "needs_review" for a in results["actions"])
    assert len(results["decisions"]) == 2

    # Nothing is exported until a reviewer approves it.
    assert client.get(f"/meetings/{meeting_id}/export?format=json").json()["tasks"] == []

    alex, sarah = actions["Finish the database migration"], actions["Review the API documentation"]
    someone, priya = actions["Look into the flaky login test"], actions["Update the onboarding guide"]
    response = client.patch(f"/meetings/{meeting_id}/tasks", json={"tasks": [
        {"id": alex["id"], "review_status": "approved"},
        {"id": someone["id"], "owner": "Priya", "review_status": "approved"},
        {"id": sarah["id"], "review_status": "rejected"},
        {"description": "Book a room for the retro", "owner": "Sam", "review_status": "approved"},
    ]})
    assert response.status_code == 200
    reviewed = {a["description"]: a for a in response.json()["actions"]}
    assert reviewed["Look into the flaky login test"]["owner"] == "Priya"
    assert "missing_owner" not in reviewed["Look into the flaky login test"]["flags"]
    assert reviewed["Book a room for the retro"]["origin"] == "reviewer"

    rows = list(csv.DictReader(io.StringIO(client.get(f"/meetings/{meeting_id}/export?format=csv").text)))
    assert [r["description"] for r in rows] == [
        "Finish the database migration", "Look into the flaky login test", "Book a room for the retro"]

    # Cannot finalize while a task still needs review; the failed request changes nothing.
    response = client.patch(f"/meetings/{meeting_id}/tasks", json={"finalize": True})
    assert response.status_code == 409
    assert client.get(f"/meetings/{meeting_id}").json()["status"] == "ready_for_review"

    response = client.patch(f"/meetings/{meeting_id}/tasks",
                            json={"tasks": [{"id": priya["id"], "review_status": "approved"}], "finalize": True})
    assert response.status_code == 200 and response.json()["meeting"]["status"] == "completed"

    exported = client.get(f"/meetings/{meeting_id}/export?format=json")
    assert len(exported.json()["tasks"]) == 4
    archived = app_env / "storage" / "meetings" / meeting_id / "exports" / "approved_tasks.json"
    assert archived.exists() and exported.headers["x-export-uri"] == archived.as_uri()


def test_reviewer_edits_clear_the_matching_warnings(client, app_env):
    from meetflow.db import session_scope
    from meetflow.models import ActionItem, MeetingJob

    meeting_id, task_id = uuid.uuid4(), uuid.uuid4()
    with session_scope() as session:
        session.add(MeetingJob(id=meeting_id, filename="x.wav", audio_key="k", status="ready_for_review"))
        session.flush()
        session.add(ActionItem(id=task_id, meeting_id=meeting_id, description="Write the tests",
                               flags=["owner_unclear", "missing_owner", "missing_due_date", "merged_duplicate"]))
    response = client.patch(f"/meetings/{meeting_id}/tasks",
                            json={"tasks": [{"id": str(task_id), "owner": "Grace", "due_date": "2026-12-01"}]})
    assert response.json()["actions"][0]["flags"] == ["merged_duplicate"]


def test_unknown_task_id_and_empty_description_are_rejected(client, app_env):
    from meetflow.db import session_scope
    from meetflow.models import MeetingJob

    meeting_id = uuid.uuid4()
    with session_scope() as session:
        session.add(MeetingJob(id=meeting_id, filename="x.wav", audio_key="k", status="ready_for_review"))
    url = f"/meetings/{meeting_id}/tasks"
    assert client.patch(url, json={"tasks": [{"id": str(uuid.uuid4()), "review_status": "approved"}]}).status_code == 404
    assert client.patch(url, json={"tasks": [{"owner": "Sam"}]}).status_code == 422
    assert client.patch(url, json={"tasks": [{"description": "x", "surprise": 1}]}).status_code == 422
