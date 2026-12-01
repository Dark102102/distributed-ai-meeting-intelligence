# Project Idea: Distributed AI Meeting Intelligence and Workflow Automation

**Project owner:** Chetan Raj Mohnot  
**Course:** CSCI 4253/5253 - Datacenter Scale Computing  
**Status:** Proposed system; this document describes what to build, not features already implemented.

## 1. The problem

Meetings produce decisions, commitments, owners, and deadlines, but somebody still has to listen to recordings, write notes, find action items, assign responsibility, and copy the results into follow-up documents. This is repetitive, time-consuming, and error-prone. A plain meeting summarizer is not enough: it may leave out deadlines, invent an owner, or turn a suggestion into an assigned task.

**Build an asynchronous, cloud-hosted service that turns prerecorded meeting audio into an evidence-backed, human-reviewable workflow.** The service should transcribe speech, extract tasks and decisions, preserve timestamps, flag uncertainty, and export only reviewed/approved action items.

The system must be a *service we build*, not simply a UI calling a pretrained model. Its central engineering challenge is coordinating stateful, distributed AI processing reliably when users upload recordings concurrently.

## 2. Core user experience

1. A user uploads a **5-15 minute prerecorded English meeting** in WAV or MP3 format.
2. The API validates the audio, stores it, creates a job record, and returns a **job ID immediately**.
3. Background workers split the recording into timestamped, slightly overlapping chunks and transcribe them with a pretrained **Whisper model via Hugging Face Transformers**.
4. A coordinator combines chunks in chronological order and handles duplicate speech at overlap boundaries.
5. A compact instruction-tuned **Hugging Face language model** extracts action items, decisions, potential owners, due dates, and source timestamps into structured JSON.
6. The service deduplicates overlapping actions and flags uncertain or missing information for review. It must **never fabricate owners or dates**.
7. A user views the transcript, proposed action list, and evidence in a small dashboard; edits/approves the tasks; and exports approved actions to **CSV or JSON**.

### Example

Meeting speech: "Alex, please finish the database migration by Friday. Sarah will review the API documentation."

Expected proposed records (illustrative):

```json
[
  {
    "description": "Finish the database migration",
    "owner": "Alex",
    "due_date": null,
    "due_date_text": "Friday",
    "source_start_seconds": 82.4,
    "review_status": "needs_review"
  },
  {
    "description": "Review the API documentation",
    "owner": "Sarah",
    "due_date": null,
    "due_date_text": null,
    "source_start_seconds": 91.2,
    "review_status": "needs_review"
  }
]
```

A relative deadline like "Friday" should become an absolute date only if the meeting date is known and the interpretation is unambiguous; otherwise, preserve it for reviewer confirmation. Source timestamps must refer back to the transcript/audio, not invented evidence.

## 3. MVP scope and exclusions

**Required MVP:**

- Upload and basic validation of WAV/MP3 recordings.
- Asynchronous job creation, status polling, and persistent job state.
- Timestamped transcription with Whisper.
- Chunk ordering/stitching with overlap-aware deduplication.
- Structured extraction of actions and decisions using an instruction-tuned model.
- Validation of model output; unknown fields stay unknown.
- Human review and corrections before export.
- CSV/JSON export of approved tasks.
- Repeatable correctness, scalability, and failure tests.

**Not required for the MVP:** live meeting capture; speaker diarization; multilingual transcription; calendar/email/Slack/Asana integration; automatic message sending or task assignment; custom model training; full production authentication or a complex frontend. These are optional later enhancements.

## 4. Proposed technology stack

| Responsibility | Proposed technology | Notes |
| --- | --- | --- |
| REST API | Python, FastAPI, Uvicorn | Upload, job status, results, approvals, export |
| Frontend | Streamlit | Lightweight review interface |
| Job queue | Redis + Celery | Redis as task broker; Celery routes/retries jobs |
| Database | PostgreSQL + SQLAlchemy | Jobs, chunks, transcripts, actions, review state |
| Raw and generated file storage | Google Cloud Storage | Audio, chunk files, transcript artifacts, exports |
| Audio preprocessing | FFmpeg / Python | Validation, conversion, chunking |
| Speech recognition | Hugging Face Transformers + Whisper | Start with a small pretrained checkpoint suitable for CPU |
| Action extraction | Compact instruction-tuned Hugging Face model | Return JSON checked with Pydantic |
| Packaging | Docker + Docker Compose | Local reproducible environment |
| Cloud hosting | Google Compute Engine (GCE) VMs | Dockerized services; optional separate worker VM |
| Tests and load generation | pytest + Locust | Functional, failure, and concurrency experiments |
| Data interchange | JSON | Typed messages include stable job and chunk IDs |

**Compute constraints:** Develop locally first. Plan around CPU inference; use a small Whisper checkpoint and compact LLM after benchmarking. A GPU is optional, not required. Initial proposed deployment: one GCE VM for API/UI/Redis/PostgreSQL and a second CPU VM for workers if credits allow. No API keys or secrets in the repository.

## 5. Logical architecture

```mermaid
flowchart TD
    U[User / Streamlit dashboard] -->|Upload audio, view/edit results| API[FastAPI REST API]
    API -->|Store raw file| GCS[Google Cloud Storage]
    API -->|Create job, status, approvals| DB[(PostgreSQL)]
    API -->|Enqueue job| Q[Redis / Celery queue]
    Q --> PREP[Audio preprocessing worker]
    PREP -->|Audio chunks| GCS
    PREP -->|Queue chunk jobs| Q
    Q --> W1[Whisper worker pool]
    W1 -->|Chunk transcripts and states| DB
    W1 -->|Artifacts| GCS
    W1 --> COORD[Chunk coordinator / stitcher]
    COORD --> EXT[Hugging Face extraction worker]
    EXT --> VAL[Schema validation / deduplication]
    VAL --> DB
    VAL --> GCS
    DB --> API
    API -->|Status, transcript, actions, export| U
```

The diagram shows **logical stages**, not necessarily separate VMs. In the implementation, a coordinator must only start stitching when all required chunk tasks are durably complete. Queue consumers can receive messages more than once, so every stage must be retry-safe.

## 6. Data and state model

Minimum records:

- **MeetingJob:** `id`, `filename`, `created_at`, `meeting_date` (optional), `status`, `audio_uri`, `duration_seconds`, `error_message`, `progress`.
- **AudioChunk:** `id`, `meeting_id`, `index`, `start_seconds`, `end_seconds`, `status`, `transcript_uri`, `attempt_count`.
- **TranscriptSegment:** `meeting_id`, `start_seconds`, `end_seconds`, `text`, optional `chunk_id`.
- **ActionItem:** `id`, `meeting_id`, `description`, `owner` (nullable), `due_date` (nullable), `due_date_text` (nullable), `source_start_seconds`, optional `source_end_seconds`, `review_status`.
- **Decision:** `id`, `meeting_id`, `description`, `source_start_seconds`, optional `source_end_seconds`.

Proposed job lifecycle: `queued -> preprocessing -> transcribing -> extracting -> ready_for_review -> completed` with `failed` as an explicit terminal/error state. A reviewed job can be exported; failed jobs must expose actionable error information.

All changes to the same job or chunk must be tied to stable identifiers and committed atomically where possible. Retrying a chunk must not duplicate action items, increase completion counts twice, or cause inconsistent job states.

## 7. Proposed API contract

| Endpoint | Purpose |
| --- | --- |
| `POST /meetings` | Upload audio; return job ID and initial status |
| `GET /meetings/{id}` | Read job state and progress |
| `GET /meetings/{id}/results` | Get transcript, decisions, and proposed actions |
| `PATCH /meetings/{id}/tasks` | Save reviewed/edited actions and approvals |
| `GET /meetings/{id}/export?format=csv` | Export approved tasks in CSV (or `json`) |

For asynchronous processing, uploading should **not** wait for Whisper or the extraction model. Results should be unavailable or clearly partial until the necessary stages finish.

## 8. Cloud-computing requirements

The implementation should demonstrate **at least six distinct datacenter component categories** from the course rubric:

1. **RPC / API interfaces:** FastAPI endpoints.
2. **Message queues:** Redis broker with Celery workers.
3. **Databases:** PostgreSQL persistence.
4. **Virtual machines / containers:** Dockerized processes on GCE.
5. **Storage services:** Google Cloud Storage for audio and output files.
6. **Message marshalling / encoding:** JSON request, task, and result contracts.

Avoid merely installing these technologies without using them in the real request-processing path. The primary project contribution is reliable distributed orchestration of the AI pipeline.

## 9. Validation, evaluation, and debugging

Use around **15-30 synthetic or consented meeting recordings** with manually checked reference transcripts and action-item annotations. Include variation in number of speakers, noise, and action-item density. Do not upload confidential or nonconsensual recordings.

**Correctness metrics:**

- Transcription: word error rate (WER).
- Task extraction: precision and recall against annotated action items.
- Owner and due-date quality: normalized match rates; count missing/incorrect fields.
- Chunk stitching: overlap duplication and lost/incorrectly ordered text.

**Distributed-system experiments:**

| Experiment | Comparison | Measurements |
| --- | --- | --- |
| Worker scaling | 1 vs. 2 vs. 4 transcription workers | Jobs/hour, queue waiting time, p50/p95 completion latency |
| Chunk sizes | 30 vs. 60 vs. 120 seconds with overlap | WER, boundary problems, computation time |
| Concurrent clients | Increasing Locust load | API response time, throughput, queue backlog, errors |
| Worker failure | Terminate a worker mid-task | Retry/recovery, lost chunks, duplicate results |
| Extraction prompts | Basic vs. chunk-aware prompts | Action precision/recall and owner/deadline accuracy |

Use a **mock inference worker with a fixed processing delay** for repeatable infrastructure load tests, and run a smaller set of real Hugging Face inference tests to validate end-to-end behavior. Otherwise model latency can obscure queue and orchestration performance.

For debugging, log `meeting_id`, `job_id`, and `chunk_id` in every stage; inspect Celery/Redis queue state, SQL records, intermediary transcripts, and model JSON. Add pytest coverage for invalid uploads, out-of-order chunk results, duplicate deliveries, malformed model output, failed jobs, and export correctness.

## 10. Suggested incremental implementation plan for Codex

Treat this file as the **product and architecture brief**. Work incrementally and keep the app runnable after each milestone:

1. **Foundation:** Create a clean Python project, environment/config management, Docker Compose for API + Redis + PostgreSQL, and a basic health endpoint.
2. **Submission and storage:** Implement validated upload, persistent meeting record, object storage abstraction, and status endpoint. Add a local storage adapter for development if necessary.
3. **Asynchronous pipeline:** Implement Celery job dispatch, worker stages, chunk IDs, progress tracking, retries, and deterministic fake inference for testing.
4. **Hugging Face inference:** Add audio preprocessing, Whisper transcription, chunk stitching, and compact LLM JSON extraction with Pydantic validation.
5. **Review and export:** Add Streamlit results page, editable task records, explicit user approval, and CSV/JSON export.
6. **Reliability and deployment:** Make stages idempotent, add detailed logs/tests, deploy Docker services on GCE, and configure GCS.
7. **Experiments:** Implement Locust workloads, mock-worker scalability tests, WER/action extraction evaluation, and export benchmark results.

**Implementation guidance to Codex:** Inspect the repository before changing files. Do not claim features are implemented unless they run and have been verified. Keep models configurable (checkpoint, chunk length, overlap, worker concurrency). Use test fixtures and fake inference in CI. Favor straightforward, debuggable components over unnecessary agent frameworks. Do not replace the proposed Redis/Celery/GCE architecture without an explicit reason and approval. Do not enable external integrations that send notifications or create tasks without an explicit requirement.

## 11. Definition of done

The MVP is complete when a reviewer can:

- Upload a supported 5-15 minute recording and receive a job ID quickly.
- Check progress while processing runs asynchronously.
- See a timestamped transcript and structured candidate tasks/decisions.
- Correct unknown or inaccurate owners/dates, and approve action items.
- Export reviewed action items to CSV/JSON.
- Re-run the pipeline safely without duplicated database results.
- Observe a failed-worker recovery test and inspect end-to-end logs.
- Review benchmark plots/tables showing throughput, latency, chunk-size tradeoffs, and extraction quality.

**Success means both usefulness and engineering evidence:** A working meeting follow-up tool *and* a measurable, fault-tolerant cloud service built around open-source Hugging Face inference.
