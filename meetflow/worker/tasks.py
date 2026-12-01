"""Pipeline stages: preprocess -> transcribe_chunk (fan-out) -> stitch -> extract.

Every stage follows the same retry-safe pattern:

1. Read state in a short transaction and return early if this message is stale or a duplicate.
2. Do the slow work (ffmpeg, inference) outside any transaction; write artifacts to object
   storage under deterministic keys, so a rerun overwrites rather than duplicates.
3. In one transaction, compare-and-set the meeting status first, then write the results. If the
   CAS fails another delivery already did the work, and nothing is written.
4. Enqueue the next stage only after that commit.
"""

from __future__ import annotations

import socket
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import redis
from celery import Task
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import OperationalError

from meetflow import audio, coordination, extraction
from meetflow.config import get_settings
from meetflow.db import session_scope
from meetflow.errors import MalformedModelOutput, PermanentError, TransientError
from meetflow.inference import Segment, get_extractor, get_transcriber, transcriber_name
from meetflow.logging_utils import get_logger
from meetflow.models import (
    ActionItem,
    AudioChunk,
    ChunkStatus,
    Decision,
    MeetingJob,
    MeetingStatus,
    TranscriptSegment,
    utcnow,
)
from meetflow.schemas import ChunkMessage, MeetingMessage
from meetflow.stitch import ChunkTranscript, stitch_chunks
from meetflow.storage import get_storage
from meetflow.worker.celery_app import celery_app

HOSTNAME = socket.gethostname()
RETRYABLE_ERRORS = (
    TransientError,
    OperationalError,
    redis.exceptions.ConnectionError,
    redis.exceptions.TimeoutError,
    ConnectionError,
    TimeoutError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _send(task: Task, message: dict[str, Any]) -> None:
    """Single place where the pipeline enqueues work (tests intercept it)."""
    task.delay(message)


def _stamp(session, meeting_id: uuid.UUID, **events: Any) -> None:
    """Merge stage timestamps/stats into the meeting's JSON columns."""
    job = session.get(MeetingJob, meeting_id, populate_existing=True)
    if job is None:
        return
    timings = dict(job.timings or {})
    stats = dict(job.stats or {})
    for key, value in events.items():
        if isinstance(value, datetime):
            timings[key] = value.isoformat()
        else:
            stats[key] = value
    job.timings, job.stats = timings, stats


def mark_failed(meeting_id: uuid.UUID | str, message: str) -> None:
    with session_scope() as session:
        session.execute(
            update(MeetingJob)
            .where(MeetingJob.id == uuid.UUID(str(meeting_id)), MeetingJob.status.notin_(MeetingStatus.TERMINAL))
            .values(status=MeetingStatus.FAILED, error_message=message[:2000], updated_at=utcnow())
        )


def _meeting_id_from(args: tuple, kwargs: dict) -> str | None:
    message = kwargs.get("message") or (args[0] if args else None)
    return message.get("meeting_id") if isinstance(message, dict) else None


class PipelineTask(Task):
    """Retries transient errors with exponential backoff; marks the meeting failed otherwise."""

    autoretry_for = RETRYABLE_ERRORS
    retry_backoff = True
    retry_backoff_max = 60
    retry_jitter = True
    max_retries = get_settings().task_max_retries

    def on_failure(self, exc, task_id, args, kwargs, einfo) -> None:
        meeting_id = _meeting_id_from(args, kwargs)
        stage = self.name.rsplit(".", 1)[-1]
        get_logger(__name__, meeting_id=meeting_id, stage=stage, task_id=task_id).error(
            "task failed permanently: %s: %s", type(exc).__name__, exc
        )
        if meeting_id:
            try:
                mark_failed(meeting_id, f"{stage} failed: {exc}")
            except Exception:  # never mask the original failure
                get_logger(__name__, meeting_id=meeting_id).exception("could not record failure")


# ---------------------------------------------------------------------------
# Stage 1: validate/normalize audio and split it into overlapping chunks
# ---------------------------------------------------------------------------
@celery_app.task(base=PipelineTask, name="meetflow.preprocess")
def preprocess(message: dict[str, Any]) -> None:
    msg = MeetingMessage.model_validate(message)
    meeting_id = msg.meeting_id
    log = get_logger(__name__, meeting_id=meeting_id, stage="preprocess")
    settings = get_settings()

    with session_scope() as session:
        job = session.get(MeetingJob, meeting_id)
        if job is None:
            log.warning("meeting not found; dropping message")
            return
        state, audio_key = job.status, job.audio_key
        if state in (MeetingStatus.QUEUED, MeetingStatus.PREPROCESSING):
            coordination.advance_status(
                session, meeting_id, [MeetingStatus.QUEUED, MeetingStatus.PREPROCESSING], MeetingStatus.PREPROCESSING
            )
            _stamp(session, meeting_id, preprocess_started_at=utcnow())

    if state == MeetingStatus.TRANSCRIBING:
        # Redelivered after chunks were committed (e.g. the worker died before enqueuing them).
        log.info("redelivered after chunking; re-enqueueing unfinished chunks")
        _enqueue_pending_chunks(meeting_id)
        return
    if state not in (MeetingStatus.QUEUED, MeetingStatus.PREPROCESSING):
        log.info("skipping: meeting is already %s", state)
        return

    storage = get_storage()
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="meetflow-pre-") as tmp:
        tmpdir = Path(tmp)
        original = storage.download_file(audio_key, tmpdir / f"original{Path(audio_key).suffix}")
        normalized = audio.normalize_to_wav(original, tmpdir / "normalized.wav")
        duration = audio.wav_duration(normalized)
        plan = audio.plan_chunks(
            duration, settings.chunk_seconds, settings.chunk_overlap_seconds, settings.min_last_chunk_seconds
        )
        chunk_keys: dict[int, str] = {}
        for chunk in plan:
            local = audio.slice_wav(normalized, tmpdir / f"chunk_{chunk.index:04d}.wav", chunk.start, chunk.end)
            key = f"meetings/{meeting_id}/chunks/{chunk.index:04d}.wav"
            storage.upload_file(local, key, "audio/wav")
            chunk_keys[chunk.index] = key
    log.info("normalized %.1fs of audio into %d chunks in %.2fs", duration, len(plan), time.perf_counter() - started)

    with session_scope() as session:
        if not coordination.advance_status(
            session, meeting_id, [MeetingStatus.PREPROCESSING], MeetingStatus.TRANSCRIBING,
            duration_seconds=duration, chunks_total=len(plan),
        ):
            log.info("another delivery already finished preprocessing")
            return
        existing = set(session.scalars(select(AudioChunk.chunk_index).where(AudioChunk.meeting_id == meeting_id)))
        for chunk in plan:
            if chunk.index in existing:
                continue
            session.add(AudioChunk(
                meeting_id=meeting_id,
                chunk_index=chunk.index,
                start_seconds=chunk.start,
                end_seconds=chunk.end,
                owned_start_seconds=chunk.owned_start,
                owned_end_seconds=chunk.owned_end,
                audio_key=chunk_keys[chunk.index],
                status=ChunkStatus.PENDING,
            ))
        _stamp(session, meeting_id, preprocess_finished_at=utcnow())

    _enqueue_pending_chunks(meeting_id)


def _enqueue_pending_chunks(meeting_id: uuid.UUID) -> None:
    with session_scope() as session:
        pending = session.execute(
            select(AudioChunk.id, AudioChunk.chunk_index)
            .where(AudioChunk.meeting_id == meeting_id, AudioChunk.status != ChunkStatus.DONE)
            .order_by(AudioChunk.chunk_index)
        ).all()
    for chunk_id, index in pending:
        _send(transcribe_chunk, ChunkMessage(meeting_id=meeting_id, chunk_id=chunk_id, chunk_index=index)
              .model_dump(mode="json"))
    if not pending:
        _maybe_start_stitch(meeting_id)


# ---------------------------------------------------------------------------
# Stage 2: transcribe one chunk (many run in parallel across ASR workers)
# ---------------------------------------------------------------------------
@celery_app.task(base=PipelineTask, name="meetflow.transcribe_chunk")
def transcribe_chunk(message: dict[str, Any]) -> None:
    msg = ChunkMessage.model_validate(message)
    meeting_id, chunk_id = msg.meeting_id, msg.chunk_id
    log = get_logger(__name__, meeting_id=meeting_id, chunk_id=chunk_id, chunk_index=msg.chunk_index,
                     stage="transcribe")

    with session_scope() as session:
        row = session.execute(
            select(AudioChunk, MeetingJob.status)
            .join(MeetingJob, MeetingJob.id == AudioChunk.meeting_id)
            .where(AudioChunk.id == chunk_id)
        ).first()
        if row is None:
            log.warning("chunk not found; dropping message")
            return
        chunk, meeting_status = row
        if meeting_status == MeetingStatus.FAILED:
            log.info("meeting already failed; skipping chunk")
            return
        already_done = chunk.status == ChunkStatus.DONE
        index, start, end, audio_key = chunk.chunk_index, chunk.start_seconds, chunk.end_seconds, chunk.audio_key
        if not already_done:
            session.execute(
                update(AudioChunk).where(AudioChunk.id == chunk_id).values(
                    status=ChunkStatus.RUNNING,
                    attempt_count=AudioChunk.attempt_count + 1,
                    started_at=utcnow(),
                    worker=HOSTNAME,
                )
            )

    if already_done:
        log.info("duplicate delivery: chunk was already transcribed")
    else:
        transcriber = get_transcriber()
        storage = get_storage()
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="meetflow-asr-") as tmp:
            local = storage.download_file(audio_key, Path(tmp) / "chunk.wav")
            segments = transcriber.transcribe(str(local), offset_seconds=start, duration_seconds=end - start)
        elapsed = time.perf_counter() - started
        transcript_key = f"meetings/{meeting_id}/transcripts/chunk_{index:04d}.json"
        storage.put_json(transcript_key, {
            "meeting_id": str(meeting_id),
            "chunk_id": str(chunk_id),
            "chunk_index": index,
            "start_seconds": start,
            "end_seconds": end,
            "model": transcriber.name,
            "worker": HOSTNAME,
            "processing_seconds": round(elapsed, 3),
            "segments": [seg.to_dict() for seg in segments],
        })
        with session_scope() as session:
            session.execute(
                update(AudioChunk).where(AudioChunk.id == chunk_id).values(
                    status=ChunkStatus.DONE,
                    transcript_key=transcript_key,
                    finished_at=utcnow(),
                    processing_seconds=round(elapsed, 3),
                )
            )
        log.info("transcribed %d segments in %.2fs", len(segments), elapsed)

    try:
        done = coordination.record_chunk_done(meeting_id, index)
        log.info("progress: %d chunks done", done)
    except redis.exceptions.RedisError:
        log.warning("could not update the Redis progress counter (database remains authoritative)")

    # Run the completion check even for duplicates: it repairs the case where an earlier attempt
    # crashed after marking the chunk done but before checking.
    _maybe_start_stitch(meeting_id)


def _maybe_start_stitch(meeting_id: uuid.UUID) -> None:
    log = get_logger(__name__, meeting_id=meeting_id, stage="coordinate")
    with coordination.meeting_lock(meeting_id):
        with session_scope() as session:
            remaining = session.scalar(
                select(func.count()).select_from(AudioChunk)
                .where(AudioChunk.meeting_id == meeting_id, AudioChunk.status != ChunkStatus.DONE)
            )
            total = session.scalar(select(MeetingJob.chunks_total).where(MeetingJob.id == meeting_id))
            won = bool(total) and remaining == 0 and coordination.advance_status(
                session, meeting_id, [MeetingStatus.TRANSCRIBING], MeetingStatus.STITCHING
            )
            if won:
                _stamp(session, meeting_id, transcribe_finished_at=utcnow())
    if won:
        log.info("all %d chunks transcribed; scheduling stitch", total)
        _send(stitch, MeetingMessage(meeting_id=meeting_id).model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Stage 3: merge chunk transcripts in time order, removing overlap duplicates
# ---------------------------------------------------------------------------
@celery_app.task(base=PipelineTask, name="meetflow.stitch")
def stitch(message: dict[str, Any]) -> None:
    msg = MeetingMessage.model_validate(message)
    meeting_id = msg.meeting_id
    log = get_logger(__name__, meeting_id=meeting_id, stage="stitch")

    with session_scope() as session:
        status = session.scalar(select(MeetingJob.status).where(MeetingJob.id == meeting_id))
        chunks = [
            ChunkTranscript(c.chunk_index, c.start_seconds, c.end_seconds, c.owned_start_seconds,
                            c.owned_end_seconds, segments=[])
            for c in session.scalars(
                select(AudioChunk).where(AudioChunk.meeting_id == meeting_id).order_by(AudioChunk.chunk_index))
        ]
        keys = dict(session.execute(
            select(AudioChunk.chunk_index, AudioChunk.transcript_key).where(AudioChunk.meeting_id == meeting_id)
        ).all())
    if status == MeetingStatus.EXTRACTING:
        log.info("redelivered after stitching; re-enqueueing extraction")
        _send(extract, msg.model_dump(mode="json"))
        return
    if status != MeetingStatus.STITCHING:
        log.info("skipping: meeting is %s", status)
        return

    storage = get_storage()
    for chunk in chunks:
        key = keys.get(chunk.index)
        if not key:
            raise PermanentError(f"chunk {chunk.index} has no transcript")
        chunk.segments = [Segment.from_dict(s, chunk.index) for s in storage.get_json(key)["segments"]]
    merged = stitch_chunks(chunks)
    raw_count = sum(len(c.segments) for c in chunks)

    with session_scope() as session:
        if not coordination.advance_status(session, meeting_id, [MeetingStatus.STITCHING], MeetingStatus.EXTRACTING):
            log.info("another delivery already stitched this meeting")
            return
        session.execute(delete(TranscriptSegment).where(TranscriptSegment.meeting_id == meeting_id))
        session.add_all(
            TranscriptSegment(meeting_id=meeting_id, chunk_index=s.chunk_index, start_seconds=s.start,
                              end_seconds=s.end, text=s.text)
            for s in merged
        )
        _stamp(session, meeting_id, stitch_finished_at=utcnow(),
               segments_before_stitch=raw_count, segments_after_stitch=len(merged))
    storage.put_json(f"meetings/{meeting_id}/transcript.json", {
        "meeting_id": str(meeting_id),
        "segments": [{**s.to_dict(), "chunk_index": s.chunk_index} for s in merged],
    })
    log.info("stitched %d chunk segments into %d transcript segments", raw_count, len(merged))
    _send(extract, msg.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Stage 4: extract action items and decisions, validate, store for review
# ---------------------------------------------------------------------------
@celery_app.task(base=PipelineTask, name="meetflow.extract")
def extract(message: dict[str, Any]) -> None:
    msg = MeetingMessage.model_validate(message)
    meeting_id = msg.meeting_id
    log = get_logger(__name__, meeting_id=meeting_id, stage="extract")

    with session_scope() as session:
        job = session.get(MeetingJob, meeting_id)
        if job is None or job.status != MeetingStatus.EXTRACTING:
            log.info("skipping: meeting is %s", job.status if job else "missing")
            return
        meeting_date = job.meeting_date
        segments = [
            Segment(s.start_seconds, s.end_seconds, s.text, s.chunk_index)
            for s in session.scalars(
                select(TranscriptSegment).where(TranscriptSegment.meeting_id == meeting_id)
                .order_by(TranscriptSegment.start_seconds, TranscriptSegment.id))
        ]

    extractor = get_extractor()
    storage = get_storage()
    windows = extraction.split_windows(segments, get_settings().extract_window_seconds)
    started = time.perf_counter()
    raw_outputs = [extractor.extract(window, meeting_date) for window in windows]
    elapsed = time.perf_counter() - started
    raw_key = f"meetings/{meeting_id}/extraction/raw_output.txt"
    storage.put_bytes(raw_key, "\n\n----- next window -----\n\n".join(raw_outputs).encode("utf-8"), "text/plain")

    parts, malformed = [], []
    for number, raw_output in enumerate(raw_outputs):
        try:
            parts.append(extraction.parse_model_output(raw_output))
        except MalformedModelOutput as exc:
            malformed.append(f"window {number}: {exc}")
    if malformed and not parts:
        raise MalformedModelOutput(f"{'; '.join(malformed)}; raw model output saved at {storage.uri(raw_key)}")
    if malformed:
        log.warning("ignoring %d malformed window(s): %s", len(malformed), "; ".join(malformed))
    parsed = extraction.merge_parsed(parts)
    report: dict[str, int] = {}
    actions, decisions = extraction.postprocess(parsed, segments, meeting_date=meeting_date, report=report)

    with session_scope() as session:
        if not coordination.advance_status(session, meeting_id, [MeetingStatus.EXTRACTING],
                                           MeetingStatus.READY_FOR_REVIEW):
            log.info("another delivery already extracted this meeting")
            return
        session.execute(delete(ActionItem).where(ActionItem.meeting_id == meeting_id, ActionItem.origin == "model"))
        session.execute(delete(Decision).where(Decision.meeting_id == meeting_id))
        session.add_all(
            ActionItem(meeting_id=meeting_id, description=a.description, owner=a.owner, due_date=a.due_date,
                       due_date_text=a.due_date_text, source_start_seconds=a.source_start_seconds,
                       source_end_seconds=a.source_end_seconds, flags=a.flags, origin="model")
            for a in actions
        )
        session.add_all(
            Decision(meeting_id=meeting_id, description=d.description, source_start_seconds=d.source_start_seconds,
                     source_end_seconds=d.source_end_seconds)
            for d in decisions
        )
        _stamp(session, meeting_id, ready_for_review_at=utcnow(), transcriber=transcriber_name(),
               extractor=extractor.name, extract_seconds=round(elapsed, 3), extraction_windows=len(windows),
               malformed_windows=len(malformed), extraction_dropped_items=parsed.dropped,
               extraction_ungrounded_items=report.get("ungrounded_items", 0))
    storage.put_json(f"meetings/{meeting_id}/extraction/proposed.json", {
        "meeting_id": str(meeting_id),
        "actions": [a.to_dict() for a in actions],
        "decisions": [d.to_dict() for d in decisions],
    })
    log.info("extracted %d actions and %d decisions in %.2fs (%d invalid items dropped)",
             len(actions), len(decisions), elapsed, parsed.dropped)
