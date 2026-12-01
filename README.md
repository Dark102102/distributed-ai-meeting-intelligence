# Meeting-to-Workflow: Distributed AI Meeting Intelligence Service

**Team:** Chetan Raj Mohnot (individual project)
**Course:** CSCI 4253/5253 Datacenter Scale Computing, Fall 2026

An asynchronous cloud service that turns a prerecorded meeting (WAV/MP3, 5–15 minutes) into a
timestamped transcript and a list of proposed action items and decisions. A person reviews,
corrects and approves those items, then exports only the approved ones to CSV or JSON.

The focus is the distributed system around the models: a REST API that never blocks on
inference, a message queue that fans work out to independently scalable workers, and
retry-safe processing that survives duplicate deliveries, out-of-order results and worker crashes.

> **Status (2026-12-01):** the full pipeline and review dashboard run locally in Docker Compose
> and were deployed and smoke-tested on Google Compute Engine with Google Cloud Storage. The
> deployment uses real Hugging Face models (Whisper for speech recognition, Qwen3 for extraction)
> or a deterministic *fake* backend used for tests and load experiments. The GCE VM is normally
> stopped when not in use to avoid unnecessary compute charges.

## Architecture

```mermaid
flowchart LR
    U[User / reviewer] --> UI[Streamlit dashboard]
    UI -->|upload, poll, review, export| API[FastAPI REST API]
    API -->|original audio, exports| S[(Object storage<br/>local volume or GCS)]
    API -->|job rows, review edits| DB[(PostgreSQL)]
    API -->|preprocess message| Q[[Redis broker<br/>Celery queues]]
    Q -->|preprocess| C[Coordinator worker<br/>ffmpeg + chunking]
    C -->|chunk audio| S
    C -->|one message per chunk| Q
    Q -->|transcribe| A[ASR worker pool<br/>scale with --scale]
    A -->|chunk transcripts| S
    A -->|chunk state| DB
    A -->|progress set + lock| R[(Redis key-value)]
    A -->|last chunk done: stitch| Q
    Q -->|coordinate| C
    C -->|merged transcript| DB
    C -->|extract| Q
    Q -->|extract| L[LLM worker<br/>extraction + validation]
    L -->|proposed tasks/decisions| DB
```

**Job lifecycle:** `queued → preprocessing → transcribing → stitching → extracting →
ready_for_review → completed`, or `failed` with an actionable `error_message`.

### Datacenter components used

| Category | Technology | Role in the request path |
|---|---|---|
| RPC / API | FastAPI + Uvicorn | Upload, status, results, review, export endpoints; the Streamlit dashboard is a pure client of this API |
| Message queue | Redis + Celery | One queue per stage (`preprocess`, `transcribe`, `coordinate`, `extract`); at-least-once delivery |
| Database | PostgreSQL + SQLAlchemy | Jobs, chunks, transcript, action items, review state; compare-and-set status transitions |
| Key-value store | Redis | Per-meeting set of finished chunks (idempotent progress counter) |
| Distributed lock | Redis lock | Serializes the "all chunks done?" check so only one worker starts stitching |
| Containers / VMs | Docker, Docker Compose (GCE VM planned) | Every service runs in its own container; workers scale independently |
| Storage service | Local volume / Google Cloud Storage | Original audio, chunk audio, chunk transcripts, model output, exports |
| Message encoding | JSON + Pydantic | Versioned task messages that reject unknown fields; validated model output |

### Reliability design (why duplicates and races are safe)

- **At-least-once delivery.** Celery acknowledges a message only after the task finishes
  (`acks_late`), and requeues it if the worker process dies. Every task is safe to run twice.
- **Compare-and-set state machine.** Each stage advances the job with
  `UPDATE meetings SET status=next WHERE id=? AND status=current`. Only one delivery can win;
  a loser writes nothing.
- **Idempotent progress.** Finished chunks are recorded with Redis `SADD` (not `INCR`), so a
  redelivered chunk can never be counted twice.
- **Lock + CAS for fan-in.** When the last two chunks finish at the same moment, a Redis lock
  serializes the completion check and the database CAS guarantees exactly one stitch, even if
  the lock lease expires.
- **Deterministic artifact keys.** Re-running a stage overwrites the same storage objects
  instead of creating new ones.
- **Validated model output.** Owners and due dates are kept only if they appear in the
  transcript, relative dates ("Friday") are resolved only when unambiguous, invented timestamps
  are snapped to real transcript segments, and everything starts as `needs_review`.

## Run it locally

Prerequisites: Docker with Compose (on macOS: `brew install colima docker docker-compose` then
`colima start --cpu 4 --memory 8`), and Python 3.12 for the tests/scripts.

```bash
cp .env.example .env            # optional; defaults work out of the box
docker compose up -d --build
curl localhost:8000/health
```

- **Review dashboard:** <http://localhost:8501>. Upload a recording, watch the pieces being
  transcribed live, review and correct the proposed tasks, listen to the audio evidence for each
  task, and download the approved tasks. The System page shows health checks and queue depths.
- **Interactive API docs:** <http://localhost:8000/docs>.

The first start downloads the models (about 3.7 GB) into the `hf-cache` volume. The LLM worker
needs about 8 GB of RAM; with Colima, start the VM with `colima start --cpu 4 --memory 12`.

End-to-end check (uploads a generated recording, waits, approves everything, exports CSV):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python scripts/smoke_test.py                 # one meeting
.venv/bin/python scripts/smoke_test.py --count 5       # five concurrent meetings
```

### API

| Method & path | Purpose |
|---|---|
| `POST /meetings` (multipart `file`, optional `meeting_date`) | Validate and store audio, create the job, return `202` with the job ID |
| `GET /meetings/{id}` | Status, progress (chunks done / total), stage timings, error message |
| `GET /meetings/{id}/results` | Transcript, proposed action items and decisions (`partial: true` until ready) |
| `PATCH /meetings/{id}/tasks` | Edit/approve/reject tasks, add reviewer tasks, `finalize` the review |
| `GET /meetings/{id}/export?format=csv\|json` | Download approved tasks (also archived to storage) |
| `GET /meetings` | Recent jobs |
| `GET /meetings/{id}/chunks` | Each audio piece: status, which worker transcribed it, attempts, seconds |
| `GET /meetings/{id}/audio` | The original recording (the dashboard plays the evidence for a task) |
| `GET /system/queues` | Messages waiting in each queue |
| `GET /health` | Database, Redis and storage checks |

```bash
curl -F file=@meeting.mp3 -F meeting_date=2026-11-23 localhost:8000/meetings
curl localhost:8000/meetings/<id>
curl localhost:8000/meetings/<id>/results
curl -X PATCH localhost:8000/meetings/<id>/tasks -H 'content-type: application/json' \
     -d '{"tasks":[{"id":"<task-id>","review_status":"approved"}],"finalize":false}'
curl 'localhost:8000/meetings/<id>/export?format=csv'
```

### Scaling workers

```bash
docker compose up -d --scale asr-worker=4                       # 4 transcription containers
FAKE_TRANSCRIBE_DELAY_SECONDS=1 docker compose up -d --scale asr-worker=3   # simulate model latency
```

## Models and evaluation data

| Stage | Default model | Why |
|---|---|---|
| Speech recognition | `openai/whisper-base.en` | 3.2% WER at 7.6 CPU-seconds per audio minute; `small.en` is only 0.3 points better but 2.3x slower |
| Action/decision extraction | `Qwen/Qwen3-1.7B` (2-minute windows, float32) | Finds 89% of labelled tasks and 80% of decisions; Apache-2.0; runs on CPU (~8 GB RAM) |

Both are configurable (`ASR_MODEL`, `LLM_MODEL`). Weights download on first use into the
`hf-cache` volume; each worker process loads its model once (`PRELOAD_MODELS`) and caps its
CPU threads (`ASR_TORCH_THREADS`, `LLM_TORCH_THREADS`).

Benchmark summary on the synthetic meetings (Whisper-base transcripts, Apple M2 CPU, 4 threads;
full tables in [benchmarks/results/SUMMARY.md](benchmarks/results/SUMMARY.md)):

| Extractor | Precision | Recall | Decisions P/R | Seconds per meeting |
|---|---|---|---|---|
| Rule-based baseline | 0.67 | 0.17 | 0.20 / 0.05 | 0 |
| Qwen2.5-0.5B-Instruct | 0.00 | 0.00 | — | 13 |
| Qwen2.5-1.5B-Instruct (5-min windows) | 0.88 | 0.63 | 0.14 / 0.25 | 52 |
| **Qwen3-1.7B (2-min windows)** | 0.70 | **0.89** | **0.96 / 0.80** | 122 |

Recall is favoured over precision because every item is reviewed by a person: rejecting an
extra suggestion is one click, while a missed task may never be noticed. Model output is never
trusted directly: items whose key words were not said near the cited time are dropped (this
catches a model copying its prompt example), owners and deadlines must appear in the
transcript, restatements (request + acceptance, recaps) are merged, and decisions restated as
tasks are removed. Because the benchmark stores every raw model answer, changes to this
validation code are re-scored without re-running the models
(`python benchmarks/model_benchmark.py rescore`).

> **Performance note:** inside Docker on an Apple-silicon Mac, PyTorch uses generic OpenBLAS
> instead of Apple's Accelerate framework, so LLM extraction runs several times slower than the
> native benchmark above. Cloud x86 VMs use Intel-optimized kernels instead.

**Evaluation meetings are synthetic.** [benchmarks/meetings/](benchmarks/meetings/) holds meeting
scripts with hand-labelled action items, decisions, and "traps" (suggestions and deferred items that
must *not* become tasks). [scripts/make_meeting_audio.py](scripts/make_meeting_audio.py) turns each
script into multi-voice audio with the macOS text-to-speech voices (optionally with added noise),
so the script is also the exact reference transcript. The generated MP3s are committed in
[benchmarks/audio/](benchmarks/audio/), so nothing needs to be regenerated on Linux.

```bash
python benchmarks/model_benchmark.py asr --models openai/whisper-tiny.en openai/whisper-base.en openai/whisper-small.en
python benchmarks/model_benchmark.py extract --models rules Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct \
    --transcripts openai/whisper-base.en
```

Results (CSV + per-meeting JSON) are written to [benchmarks/results/](benchmarks/results/).

## Tests

```bash
.venv/bin/python -m pytest
```

The suite runs without Docker (SQLite, fakeredis, local storage, Celery in eager mode; ffmpeg is
needed for the pipeline tests). It covers upload validation, chunk planning, overlap stitching,
out-of-order and duplicate chunk deliveries, the compare-and-set and lock primitives, malformed
model output, undecodable audio, owner/date grounding, the review workflow and export.

## Debugging

Every log line carries `meeting_id` (and `chunk_id` for chunk work), so one job can be followed
across containers:

```bash
docker compose logs -f worker asr-worker llm-worker | grep <meeting_id>
docker compose exec redis redis-cli LLEN transcribe            # queue backlog
docker compose exec postgres psql -U meetflow -c \
  "select chunk_index, status, attempt_count, worker, processing_seconds from audio_chunks where meeting_id='<id>'"
```

Intermediate artifacts are kept in storage under `meetings/<id>/`: `chunks/*.wav`,
`transcripts/chunk_*.json`, `transcript.json`, `extraction/raw_output.txt`,
`extraction/proposed.json`, `exports/`.

## Configuration

All settings are environment variables (see [.env.example](.env.example) and
[meetflow/config.py](meetflow/config.py)): storage backend and bucket, inference backend, fake
model delays, upload/duration limits, chunk length and overlap, retries, lock timeout and broker
visibility timeout.

## Deploying to Google Cloud

The verified deployment runs the same Compose stack on a Google Compute Engine VM with
`STORAGE_BACKEND=gcs`. The VM's service account is granted object access to the project bucket;
no service-account key file is required.

1. Create or select a GCP project, enable Compute Engine and Cloud Storage, and create a bucket.
2. Create a Linux Compute Engine VM with enough memory for the LLM worker (the tested deployment
   used an `e2-standard-4` VM), install Docker and Compose, and copy this repository to the VM.
3. Configure the VM's `.env` from `.env.example`, setting the GCS backend and bucket name:

   ```dotenv
   STORAGE_BACKEND=gcs
   GCS_BUCKET=your-project-meetflow-storage
   ```

4. Start the service:

   ```bash
   docker compose up -d --build
   curl localhost:8000/health
   ```

5. For local access to the remote dashboard, create an SSH tunnel:

   ```bash
   gcloud compute ssh meetflow-vm --zone=YOUR_ZONE -- \
     -N -L 8000:localhost:8000 -L 8501:localhost:8501
   ```

   Then open <http://localhost:8501>. Stop the VM when finished:

   ```bash
   gcloud compute instances stop meetflow-vm --zone=YOUR_ZONE
   ```

## Repository layout

```
meetflow/
  api/main.py          REST API
  worker/celery_app.py Celery config, queues, routing
  worker/tasks.py      pipeline stages (preprocess, transcribe_chunk, stitch, extract)
  coordination.py      Redis progress set, Redis lock, DB compare-and-set
  audio.py             validation, ffmpeg normalization, chunk planning
  stitch.py            overlap-aware transcript merging
  extraction.py        model-output parsing, validation, grounding, dedup
  inference/           Hugging Face backends (hf.py), fake backend + rule extractor
ui/app.py, helpers.py  Streamlit review dashboard (API client only)
benchmarks/            meeting scripts, generated audio, model benchmark + results
  storage.py           local / GCS object storage
  models.py, schemas.py, db.py, config.py
scripts/smoke_test.py  end-to-end and concurrency check
tests/                 pytest suite
proposal/              project idea and proposal
```
