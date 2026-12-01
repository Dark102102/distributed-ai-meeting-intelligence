"""Typed JSON contracts: Celery task messages and REST request/response bodies."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ReviewStatusLiteral = Literal["needs_review", "approved", "rejected"]


# ---------------------------------------------------------------------------
# Task messages. These are serialized to JSON and travel through the Redis broker.
# Unknown fields are rejected so producers and consumers cannot silently drift apart.
# ---------------------------------------------------------------------------
class MeetingMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    meeting_id: uuid.UUID


class ChunkMessage(MeetingMessage):
    chunk_id: uuid.UUID
    chunk_index: int = Field(ge=0)


# ---------------------------------------------------------------------------
# REST API
# ---------------------------------------------------------------------------
class MeetingCreated(BaseModel):
    id: uuid.UUID
    status: str
    status_url: str
    results_url: str


class Progress(BaseModel):
    stage: str
    percent: float
    chunks_total: int | None = None
    chunks_done: int = 0


class MeetingOut(BaseModel):
    id: uuid.UUID
    filename: str
    status: str
    meeting_date: date | None
    duration_seconds: float | None
    size_bytes: int
    progress: Progress
    error_message: str | None
    timings: dict[str, Any]
    stats: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_index: int
    start_seconds: float
    end_seconds: float
    status: str
    worker: str | None
    attempt_count: int
    processing_seconds: float | None


class SegmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    start_seconds: float
    end_seconds: float
    text: str
    chunk_index: int | None = None


class ActionItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    description: str
    owner: str | None
    due_date: date | None
    due_date_text: str | None
    source_start_seconds: float | None
    source_end_seconds: float | None
    review_status: str
    flags: list[str]
    origin: str
    edited: bool


class DecisionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    description: str
    source_start_seconds: float | None
    source_end_seconds: float | None


class ResultsOut(BaseModel):
    meeting: MeetingOut
    partial: bool = Field(description="True until extraction has finished")
    transcript: list[SegmentOut]
    actions: list[ActionItemOut]
    decisions: list[DecisionOut]


class TaskUpdate(BaseModel):
    """Edit an existing task (id set) or add a reviewer-written task (id omitted)."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID | None = None
    description: str | None = Field(default=None, min_length=1, max_length=1000)
    owner: str | None = Field(default=None, max_length=255)
    due_date: date | None = None
    due_date_text: str | None = Field(default=None, max_length=255)
    review_status: ReviewStatusLiteral | None = None
    source_start_seconds: float | None = Field(default=None, ge=0)
    source_end_seconds: float | None = Field(default=None, ge=0)


class TasksPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[TaskUpdate] = Field(default_factory=list)
    finalize: bool = Field(default=False, description="Mark the review complete (every task approved or rejected)")
