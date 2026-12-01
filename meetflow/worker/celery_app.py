"""Celery application: Redis broker, JSON messages, one queue per pipeline stage.

Separate queues let each stage scale on its own, e.g. `docker compose up --scale asr-worker=4`
adds transcription capacity without loading more copies of the extraction model.
"""

from __future__ import annotations

import logging
import os

from celery import Celery, signals

from meetflow.config import get_settings
from meetflow.logging_utils import configure_logging

settings = get_settings()

QUEUES = ("preprocess", "transcribe", "coordinate", "extract")

celery_app = Celery("meetflow", broker=settings.redis_url, include=["meetflow.worker.tasks"])
celery_app.conf.update(
    # Message marshalling: JSON only (no pickle), validated again by Pydantic in each task.
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_ignore_result=True,
    # At-least-once delivery: a message is acknowledged only after the task finishes, and is
    # redelivered if the worker process dies. Tasks are written to be safe to run twice.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    # Long tasks: take one message at a time so idle workers are not starved.
    worker_prefetch_multiplier=1,
    task_default_queue="preprocess",
    task_routes={
        "meetflow.preprocess": {"queue": "preprocess"},
        "meetflow.transcribe_chunk": {"queue": "transcribe"},
        "meetflow.stitch": {"queue": "coordinate"},
        "meetflow.extract": {"queue": "extract"},
    },
    # Unacknowledged messages return to the queue after this many seconds (e.g. a VM crash).
    broker_transport_options={"visibility_timeout": settings.broker_visibility_timeout},
    broker_connection_retry_on_startup=True,
    worker_hijack_root_logger=False,
    task_always_eager=settings.celery_task_always_eager,
    task_eager_propagates=False,
    enable_utc=True,
)


@signals.setup_logging.connect
def _setup_logging(**_kwargs) -> None:
    configure_logging()


@signals.worker_init.connect
def _worker_init(**_kwargs) -> None:
    from meetflow.db import init_db, reset_engine

    init_db()
    reset_engine()  # do not share pooled connections with forked children


@signals.worker_process_init.connect
def _worker_process_init(**_kwargs) -> None:
    from meetflow import inference, redis_client
    from meetflow.db import reset_engine

    reset_engine()
    redis_client.set_redis(None)
    # Load models in each child process (never in the parent before forking), so the first
    # task does not pay the model-loading cost. PRELOAD_MODELS is "asr", "llm" or empty.
    preload = {part.strip() for part in os.environ.get("PRELOAD_MODELS", "").split(",") if part.strip()}
    log = logging.getLogger(__name__)
    try:
        if "asr" in preload:
            log.info("preloaded transcriber %s", inference.get_transcriber().name)
        if "llm" in preload:
            log.info("preloaded extractor %s", inference.get_extractor().name)
    except Exception:
        log.exception("model preload failed; models will load on first use")
