"""Coordination primitives: Redis progress set, Redis lock, and database compare-and-set.

Workers can receive the same message more than once (acks_late + redelivery), and the last two
chunks of a meeting can finish at the same moment. Three mechanisms keep that safe:

* Progress counter: a Redis SET of finished chunk indexes. SADD is idempotent, so a duplicate
  delivery can never count a chunk twice (INCR would).
* Coordinator lock: a Redis lock per meeting serializes the "are all chunks done?" check.
* Compare-and-set: every status change is `UPDATE ... WHERE status IN (expected)`. Only one
  worker can win a transition, even if a lock lease expired. The database stays the source of truth.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from redis.exceptions import LockError
from sqlalchemy import update
from sqlalchemy.orm import Session

from meetflow import redis_client
from meetflow.config import get_settings
from meetflow.errors import LockNotAcquired
from meetflow.models import MeetingJob, utcnow

PROGRESS_TTL_SECONDS = 7 * 24 * 3600


def progress_key(meeting_id: uuid.UUID | str) -> str:
    return f"meetflow:meeting:{meeting_id}:chunks_done"


def lock_name(meeting_id: uuid.UUID | str) -> str:
    return f"meetflow:lock:meeting:{meeting_id}"


def record_chunk_done(meeting_id: uuid.UUID | str, chunk_index: int) -> int:
    """Add the chunk to the meeting's done-set and return how many chunks are done."""
    pipe = redis_client.get_redis().pipeline()
    key = progress_key(meeting_id)
    pipe.sadd(key, int(chunk_index))
    pipe.expire(key, PROGRESS_TTL_SECONDS)
    pipe.scard(key)
    return int(pipe.execute()[-1])


def chunks_done(meeting_id: uuid.UUID | str) -> int:
    return int(redis_client.get_redis().scard(progress_key(meeting_id)))


@contextmanager
def meeting_lock(meeting_id: uuid.UUID | str) -> Iterator[None]:
    settings = get_settings()
    lock = redis_client.get_redis().lock(
        lock_name(meeting_id), timeout=settings.lock_timeout_seconds, blocking_timeout=settings.lock_wait_seconds
    )
    if not lock.acquire():
        raise LockNotAcquired(f"could not acquire the coordinator lock for meeting {meeting_id}")
    try:
        yield
    finally:
        try:
            lock.release()
        except LockError:
            pass  # the lease expired; the compare-and-set below still guarantees correctness


def advance_status(
    session: Session, meeting_id: uuid.UUID, from_statuses: Iterable[str], to_status: str, **values
) -> bool:
    """Atomically move a meeting to `to_status` if it is currently in one of `from_statuses`.

    Returns True for exactly one caller. In Postgres the UPDATE also row-locks the meeting until
    the surrounding transaction commits, which serializes the writes that follow it.
    """
    result = session.execute(
        update(MeetingJob)
        .where(MeetingJob.id == meeting_id, MeetingJob.status.in_(list(from_statuses)))
        .values(status=to_status, updated_at=utcnow(), **values)
        .execution_options(synchronize_session=False)
    )
    return result.rowcount == 1
