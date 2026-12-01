"""Distributed-systems failure modes: duplicate/out-of-order delivery, races, worker errors."""

import uuid

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select

from meetflow import coordination
from meetflow.db import session_scope
from meetflow.errors import LockNotAcquired
from meetflow.models import ActionItem, AudioChunk, MeetingJob, TranscriptSegment
from meetflow.schemas import ChunkMessage
from meetflow.storage import get_storage
from meetflow.worker import tasks
from tests.conftest import needs_ffmpeg


def _upload(client, path):
    with open(path, "rb") as handle:
        response = client.post("/meetings", files={"file": (path.name, handle, "audio/wav")})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def _counts(meeting_id):
    with session_scope() as session:
        mid = uuid.UUID(meeting_id)
        return (
            session.scalar(select(func.count()).select_from(TranscriptSegment).where(TranscriptSegment.meeting_id == mid)),
            session.scalar(select(func.count()).select_from(ActionItem).where(ActionItem.meeting_id == mid)),
        )


@needs_ffmpeg
def test_out_of_order_and_duplicate_chunk_deliveries(client, wav_factory, monkeypatch):
    """Hold the transcription messages, then deliver them last-first and twice."""
    held = []
    real_send = tasks._send

    def holding_send(task, message):
        if task.name == "meetflow.transcribe_chunk":
            held.append(message)
        else:
            real_send(task, message)

    monkeypatch.setattr(tasks, "_send", holding_send)
    meeting_id = _upload(client, wav_factory(130))
    status = lambda: client.get(f"/meetings/{meeting_id}").json()  # noqa: E731
    assert status()["status"] == "transcribing" and len(held) == 3

    deliver = lambda message: tasks.transcribe_chunk.apply(args=[message])  # noqa: E731
    deliver(held[2])
    deliver(held[2])  # duplicate delivery
    assert status()["progress"]["chunks_done"] == 1  # Redis SADD did not double count
    with session_scope() as session:
        chunk = session.get(AudioChunk, uuid.UUID(held[2]["chunk_id"]))
        assert chunk.attempt_count == 1  # the duplicate did no work
    deliver(held[1])
    assert status()["status"] == "transcribing"  # still waiting for chunk 0

    deliver(held[0])  # the last chunk triggers stitch -> extract
    assert status()["status"] == "ready_for_review"
    results = client.get(f"/meetings/{meeting_id}/results").json()
    starts = [s["start_seconds"] for s in results["transcript"]]
    assert starts == sorted(starts) and len(starts) == len(set(starts)) == 26

    before = _counts(meeting_id)
    deliver(held[0])  # a very late duplicate
    tasks.stitch.apply(args=[{"meeting_id": meeting_id}])
    tasks.extract.apply(args=[{"meeting_id": meeting_id}])
    assert _counts(meeting_id) == before  # re-running stages never duplicates rows
    assert status()["status"] == "ready_for_review"


def test_status_compare_and_set_wins_only_once(app_env):
    meeting_id = uuid.uuid4()
    with session_scope() as session:
        session.add(MeetingJob(id=meeting_id, filename="x.wav", audio_key="k", status="transcribing"))
    with session_scope() as session:
        first = coordination.advance_status(session, meeting_id, ["transcribing"], "stitching")
    with session_scope() as session:
        second = coordination.advance_status(session, meeting_id, ["transcribing"], "stitching")
    assert first is True and second is False


def test_coordinator_lock_is_exclusive(app_env):
    meeting_id = uuid.uuid4()
    with coordination.meeting_lock(meeting_id):
        with pytest.raises(LockNotAcquired):
            with coordination.meeting_lock(meeting_id):
                pass
    with coordination.meeting_lock(meeting_id):  # released afterwards
        pass


@needs_ffmpeg
def test_undecodable_audio_fails_the_job_with_a_clear_error(app_env):
    """A file that passed header validation but cannot be decoded is caught by the worker."""
    meeting_id = uuid.uuid4()
    key = f"meetings/{meeting_id}/original.wav"
    get_storage().put_bytes(key, b"RIFF....WAVEgarbage" * 64)
    with session_scope() as session:
        session.add(MeetingJob(id=meeting_id, filename="bad.wav", audio_key=key, status="queued"))
    tasks.preprocess.apply(args=[{"meeting_id": str(meeting_id)}])
    with session_scope() as session:
        job = session.get(MeetingJob, meeting_id)
        assert job.status == "failed"
        assert job.error_message.startswith("preprocess failed: ffmpeg could not decode")


@needs_ffmpeg
def test_malformed_model_output_fails_the_job_and_keeps_the_raw_output(client, wav_factory, monkeypatch, app_env):
    from meetflow import inference

    class ChattyModel:
        name = "chatty"

        def extract(self, segments, meeting_date):
            return "Sure! I found a few tasks, but I forgot to use JSON."

    monkeypatch.setattr(inference, "_extractor", ChattyModel())
    meeting_id = _upload(client, wav_factory(30))
    meeting = client.get(f"/meetings/{meeting_id}").json()
    assert meeting["status"] == "failed"
    assert "no JSON object found" in meeting["error_message"]
    assert (app_env / "storage" / "meetings" / meeting_id / "extraction" / "raw_output.txt").exists()


def test_task_messages_reject_unknown_fields():
    with pytest.raises(ValidationError):
        ChunkMessage.model_validate({"meeting_id": str(uuid.uuid4()), "chunk_id": str(uuid.uuid4()),
                                     "chunk_index": 0, "unexpected": True})
