"""REST API: upload recordings, poll status, read results, review tasks, export.

Uploading never waits for inference: the API validates and stores the file, records the job,
enqueues the first pipeline stage and returns 202 with a job ID.
"""

from __future__ import annotations

import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import redis
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from meetflow import __version__, audio, coordination, export, redis_client
from meetflow.config import get_settings
from meetflow.db import get_session, init_db, session_scope
from meetflow.errors import AudioValidationError
from meetflow.extraction import merge_flags
from meetflow.logging_utils import configure_logging, get_logger
from meetflow.models import (
    ActionItem,
    AudioChunk,
    ChunkStatus,
    Decision,
    MeetingJob,
    MeetingStatus,
    ReviewStatus,
    TranscriptSegment,
    utcnow,
)
from meetflow.schemas import (
    ActionItemOut,
    ChunkOut,
    DecisionOut,
    MeetingCreated,
    MeetingMessage,
    MeetingOut,
    Progress,
    ResultsOut,
    SegmentOut,
    TasksPatch,
)
from meetflow.storage import get_storage
from meetflow.worker.celery_app import QUEUES
from meetflow.worker.tasks import preprocess

log = get_logger("meetflow.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging()
    init_db()
    yield


app = FastAPI(
    title="Meeting-to-Workflow API",
    version=__version__,
    description="Upload meeting audio, track asynchronous processing, review and export action items.",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_STAGE_PERCENT = {
    MeetingStatus.QUEUED: 0.0,
    MeetingStatus.PREPROCESSING: 5.0,
    MeetingStatus.TRANSCRIBING: 10.0,
    MeetingStatus.STITCHING: 85.0,
    MeetingStatus.EXTRACTING: 90.0,
    MeetingStatus.READY_FOR_REVIEW: 100.0,
    MeetingStatus.COMPLETED: 100.0,
    MeetingStatus.FAILED: 0.0,
}


def _chunks_done(db: Session, job: MeetingJob) -> int:
    """Fast path from the Redis progress set while transcribing; the database otherwise."""
    if job.status == MeetingStatus.TRANSCRIBING:
        try:
            return coordination.chunks_done(job.id)
        except redis.exceptions.RedisError:
            pass
    return int(db.scalar(
        select(func.count()).select_from(AudioChunk)
        .where(AudioChunk.meeting_id == job.id, AudioChunk.status == ChunkStatus.DONE)
    ) or 0)


def _meeting_out(db: Session, job: MeetingJob) -> MeetingOut:
    done = _chunks_done(db, job)
    percent = _STAGE_PERCENT.get(job.status, 0.0)
    if job.status == MeetingStatus.TRANSCRIBING and job.chunks_total:
        percent = 10.0 + 75.0 * min(done, job.chunks_total) / job.chunks_total
    return MeetingOut(
        id=job.id,
        filename=job.filename,
        status=job.status,
        meeting_date=job.meeting_date,
        duration_seconds=job.duration_seconds,
        size_bytes=job.size_bytes,
        progress=Progress(stage=job.status, percent=round(percent, 1), chunks_total=job.chunks_total,
                          chunks_done=done),
        error_message=job.error_message,
        timings=job.timings or {},
        stats=job.stats or {},
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


def _get_job(db: Session, meeting_id: uuid.UUID) -> MeetingJob:
    job = db.get(MeetingJob, meeting_id)
    if job is None:
        raise HTTPException(404, f"meeting {meeting_id} not found")
    return job


def _results(db: Session, job: MeetingJob) -> ResultsOut:
    segments = db.scalars(
        select(TranscriptSegment).where(TranscriptSegment.meeting_id == job.id)
        .order_by(TranscriptSegment.start_seconds, TranscriptSegment.id)
    ).all()
    actions = db.scalars(
        select(ActionItem).where(ActionItem.meeting_id == job.id)
        .order_by(ActionItem.source_start_seconds.asc().nulls_last(), ActionItem.created_at)
    ).all()
    decisions = db.scalars(
        select(Decision).where(Decision.meeting_id == job.id).order_by(Decision.source_start_seconds)
    ).all()
    return ResultsOut(
        meeting=_meeting_out(db, job),
        partial=job.status not in MeetingStatus.REVIEWABLE,
        transcript=[SegmentOut.model_validate(s) for s in segments],
        actions=[ActionItemOut.model_validate(a) for a in actions],
        decisions=[DecisionOut.model_validate(d) for d in decisions],
    )


def _parse_meeting_date(value: str | None) -> date | None:
    if value is None or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        raise HTTPException(422, "meeting_date must be an ISO date such as 2026-11-23") from None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> JSONResponse:
    checks: dict[str, str] = {}
    try:
        with session_scope() as session:
            session.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {type(exc).__name__}"
    try:
        redis_client.get_redis().ping()
        checks["redis"] = "ok"
    except Exception as exc:
        checks["redis"] = f"error: {type(exc).__name__}"
    try:
        get_storage().healthcheck()
        checks["storage"] = "ok"
    except Exception as exc:
        checks["storage"] = f"error: {type(exc).__name__}"
    healthy = all(v == "ok" for v in checks.values())
    return JSONResponse({"status": "ok" if healthy else "degraded", "checks": checks},
                        status_code=200 if healthy else 503)


@app.post("/meetings", status_code=202, response_model=MeetingCreated)
def create_meeting(
    response: Response,
    file: UploadFile = File(..., description="WAV or MP3 recording"),
    meeting_date: str | None = Form(None, description="Optional ISO date, used to resolve 'Friday' etc."),
    db: Session = Depends(get_session),
) -> MeetingCreated:
    settings = get_settings()
    parsed_date = _parse_meeting_date(meeting_date)
    filename = Path(file.filename or "upload").name
    ext = Path(filename).suffix.lower()
    if ext not in audio.ALLOWED_EXTENSIONS:
        raise HTTPException(415, f"unsupported file type '{ext or 'none'}'; upload a .wav or .mp3 file")

    meeting_id = uuid.uuid4()
    key = f"meetings/{meeting_id}/original{ext}"
    max_bytes = settings.max_upload_mb * 1024 * 1024
    with tempfile.TemporaryDirectory(prefix="meetflow-upload-") as tmp:
        local = Path(tmp) / f"upload{ext}"
        size = 0
        with local.open("wb") as out:
            while block := file.file.read(1024 * 1024):
                size += len(block)
                if size > max_bytes:
                    raise HTTPException(413, f"file is larger than the {settings.max_upload_mb} MB limit")
                out.write(block)
        if size == 0:
            raise HTTPException(422, "the uploaded file is empty")
        try:
            duration = audio.header_duration(local)
        except AudioValidationError as exc:
            raise HTTPException(422, str(exc)) from None
        if not settings.min_duration_seconds <= duration <= settings.max_duration_seconds:
            raise HTTPException(
                422,
                f"recording is {duration:.0f}s long; supported length is "
                f"{settings.min_duration_seconds:.0f}-{settings.max_duration_seconds:.0f}s",
            )
        try:
            get_storage().upload_file(local, key, audio.ALLOWED_EXTENSIONS[ext])
        except Exception:
            log.exception("could not store upload for meeting %s", meeting_id)
            raise HTTPException(503, "could not store the uploaded file; please try again") from None

    job = MeetingJob(
        id=meeting_id,
        filename=filename,
        content_type=file.content_type,
        size_bytes=size,
        meeting_date=parsed_date,
        status=MeetingStatus.QUEUED,
        audio_key=key,
        duration_seconds=round(duration, 3),
        timings={"uploaded_at": utcnow().isoformat()},
        stats={},
    )
    db.add(job)
    db.commit()  # commit before enqueueing so the worker can always find the row

    try:
        preprocess.delay(MeetingMessage(meeting_id=meeting_id).model_dump(mode="json"))
    except Exception:
        log.exception("could not enqueue meeting %s", meeting_id)
        job.status = MeetingStatus.FAILED
        job.error_message = "could not queue the job (message broker unavailable); please upload again"
        db.commit()
        raise HTTPException(503, job.error_message) from None

    get_logger("meetflow.api", meeting_id=meeting_id).info(
        "accepted upload %s (%d bytes, %.1fs)", filename, size, duration)
    response.headers["Location"] = f"/meetings/{meeting_id}"
    return MeetingCreated(
        id=meeting_id,
        status=MeetingStatus.QUEUED,
        status_url=f"/meetings/{meeting_id}",
        results_url=f"/meetings/{meeting_id}/results",
    )


@app.get("/meetings", response_model=list[MeetingOut])
def list_meetings(limit: int = Query(20, ge=1, le=200), db: Session = Depends(get_session)) -> list[MeetingOut]:
    jobs = db.scalars(select(MeetingJob).order_by(MeetingJob.created_at.desc()).limit(limit)).all()
    return [_meeting_out(db, job) for job in jobs]


@app.get("/meetings/{meeting_id}", response_model=MeetingOut)
def get_meeting(meeting_id: uuid.UUID, db: Session = Depends(get_session)) -> MeetingOut:
    return _meeting_out(db, _get_job(db, meeting_id))


@app.get("/meetings/{meeting_id}/chunks", response_model=list[ChunkOut])
def list_chunks(meeting_id: uuid.UUID, db: Session = Depends(get_session)) -> list[ChunkOut]:
    """Per-chunk state: which worker transcribed it, how many attempts, how long it took."""
    _get_job(db, meeting_id)
    chunks = db.scalars(
        select(AudioChunk).where(AudioChunk.meeting_id == meeting_id).order_by(AudioChunk.chunk_index)
    ).all()
    return [ChunkOut.model_validate(c) for c in chunks]


@app.get("/meetings/{meeting_id}/audio")
def get_audio(meeting_id: uuid.UUID, db: Session = Depends(get_session)) -> Response:
    """The original recording, so a reviewer can listen to the evidence for a task."""
    job = _get_job(db, meeting_id)
    try:
        data = get_storage().get_bytes(job.audio_key)
    except FileNotFoundError:
        raise HTTPException(404, "the recording is no longer in storage") from None
    media_type = audio.ALLOWED_EXTENSIONS.get(Path(job.audio_key).suffix.lower(), "application/octet-stream")
    safe_name = job.filename.replace('"', "")
    return Response(content=data, media_type=media_type,
                    headers={"Content-Disposition": f'inline; filename="{safe_name}"'})


@app.get("/meetings/{meeting_id}/results", response_model=ResultsOut)
def get_results(meeting_id: uuid.UUID, db: Session = Depends(get_session)) -> ResultsOut:
    return _results(db, _get_job(db, meeting_id))


@app.patch("/meetings/{meeting_id}/tasks", response_model=ResultsOut)
def update_tasks(meeting_id: uuid.UUID, body: TasksPatch, db: Session = Depends(get_session)) -> ResultsOut:
    job = _get_job(db, meeting_id)
    if job.status not in MeetingStatus.REVIEWABLE:
        raise HTTPException(409, f"meeting is {job.status}; tasks can be reviewed once it is ready_for_review")

    items = {a.id: a for a in db.scalars(select(ActionItem).where(ActionItem.meeting_id == meeting_id))}
    for update in body.tasks:
        fields = update.model_dump(exclude_unset=True, exclude={"id"})
        if "description" in fields and not fields["description"]:
            raise HTTPException(422, "description cannot be empty")
        if "review_status" in fields and fields["review_status"] is None:
            raise HTTPException(422, "review_status cannot be null")
        if update.id is None:
            if not fields.get("description"):
                raise HTTPException(422, "new tasks need a description")
            item = ActionItem(meeting_id=meeting_id, origin="reviewer", edited=True, flags=[],
                              review_status=ReviewStatus.NEEDS_REVIEW)
            db.add(item)
        else:
            item = items.get(update.id)
            if item is None:
                raise HTTPException(404, f"task {update.id} not found in meeting {meeting_id}")
            item.edited = True
        for name, value in fields.items():
            setattr(item, name, value)
        flags = list(item.flags or [])
        # A person has now set these fields, so the model-output warnings about them no longer apply.
        if "owner" in fields:
            flags = [f for f in flags if not f.startswith("owner_")]
        if fields.keys() & {"due_date", "due_date_text"}:
            flags = [f for f in flags if f != "due_date_not_in_transcript"]
        item.flags = merge_flags(flags, item.owner, item.due_date, item.due_date_text)

    if body.finalize:
        db.flush()
        pending = db.scalar(
            select(func.count()).select_from(ActionItem)
            .where(ActionItem.meeting_id == meeting_id, ActionItem.review_status == ReviewStatus.NEEDS_REVIEW)
        )
        if pending:
            db.rollback()
            raise HTTPException(409, f"{pending} task(s) still need review; approve or reject them before finalizing")
        job.status = MeetingStatus.COMPLETED
        job.timings = {**(job.timings or {}), "completed_at": utcnow().isoformat()}
    db.commit()
    return _results(db, job)


@app.get("/meetings/{meeting_id}/export")
def export_tasks(
    meeting_id: uuid.UUID,
    export_format: str = Query("csv", alias="format", pattern="^(csv|json)$"),
    db: Session = Depends(get_session),
) -> Response:
    job = _get_job(db, meeting_id)
    if job.status not in MeetingStatus.REVIEWABLE:
        raise HTTPException(409, f"meeting is {job.status}; nothing to export yet")
    approved = db.scalars(
        select(ActionItem)
        .where(ActionItem.meeting_id == meeting_id, ActionItem.review_status == ReviewStatus.APPROVED)
        .order_by(ActionItem.source_start_seconds.asc().nulls_last(), ActionItem.created_at)
    ).all()
    if export_format == "csv":
        body, media_type = export.render_csv(approved), "text/csv"
    else:
        body, media_type = export.render_json(job, approved), "application/json"

    headers = {"Content-Disposition": f'attachment; filename="meeting-{meeting_id}-approved-tasks.{export_format}"'}
    try:
        headers["X-Export-URI"] = get_storage().put_bytes(
            f"meetings/{meeting_id}/exports/approved_tasks.{export_format}", body.encode("utf-8"), media_type)
    except Exception:
        log.exception("could not archive export for meeting %s", meeting_id)
    return Response(content=body, media_type=media_type, headers=headers)


@app.get("/system/queues")
def queue_depths() -> dict[str, int]:
    """Messages waiting in each Celery queue (for load tests and debugging)."""
    client = redis_client.get_redis()
    try:
        return {queue: int(client.llen(queue)) for queue in QUEUES}
    except redis.exceptions.RedisError as exc:
        raise HTTPException(503, f"redis unavailable: {type(exc).__name__}") from None
