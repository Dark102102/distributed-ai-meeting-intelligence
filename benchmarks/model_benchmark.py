"""Model selection benchmark: speech-recognition and extraction quality vs. CPU time.

Runs the same chunk -> transcribe -> stitch -> extract -> validate code the workers use, but in
one process, so model quality and speed can be compared without the queue in the way.

    python benchmarks/model_benchmark.py asr --models openai/whisper-tiny.en openai/whisper-base.en
    python benchmarks/model_benchmark.py extract --models rules Qwen/Qwen2.5-0.5B-Instruct \
        --transcripts openai/whisper-base.en
    python benchmarks/model_benchmark.py extract --models rules --transcripts reference

Results go to benchmarks/results/ (CSV summaries + per-meeting JSON).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.metrics import evaluate_extraction, word_errors  # noqa: E402
from meetflow import audio, extraction  # noqa: E402
from meetflow.inference.base import Segment  # noqa: E402
from meetflow.stitch import ChunkTranscript, stitch_chunks  # noqa: E402

AUDIO_DIR = ROOT / "benchmarks" / "audio"
REF_DIR = ROOT / "benchmarks" / "references"
RESULTS = ROOT / "benchmarks" / "results"


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", name).strip("_")


def reference_for(audio_id: str) -> dict:
    return json.loads((REF_DIR / f"{re.sub(r'_snr\d+$', '', audio_id)}.json").read_text())


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}")


def run_asr(models: list[str], chunk_seconds: float, overlap: float, threads: int) -> None:
    from meetflow.inference.hf import WhisperTranscriber

    try:
        from transformers import WhisperTokenizer

        normalize = WhisperTokenizer.from_pretrained("openai/whisper-base.en").normalize
    except Exception:  # fall back to simple lowercase/punctuation normalization
        from meetflow.textutil import normalize_text as normalize

    rows = []
    for model in models:
        started = time.perf_counter()
        transcriber = WhisperTranscriber(model, threads=threads)
        load_seconds = time.perf_counter() - started
        for mp3 in sorted(AUDIO_DIR.glob("*.mp3")):
            ref = reference_for(mp3.stem)
            with tempfile.TemporaryDirectory() as tmp:
                wav = audio.normalize_to_wav(mp3, Path(tmp) / "meeting.wav")
                duration = audio.wav_duration(wav)
                chunks, asr_seconds = [], 0.0
                for plan in audio.plan_chunks(duration, chunk_seconds, overlap):
                    piece = audio.slice_wav(wav, Path(tmp) / f"c{plan.index}.wav", plan.start, plan.end)
                    t0 = time.perf_counter()
                    segs = transcriber.transcribe(str(piece), plan.start, plan.end - plan.start)
                    asr_seconds += time.perf_counter() - t0
                    chunks.append(ChunkTranscript(plan.index, plan.start, plan.end, plan.owned_start,
                                                  plan.owned_end, segs))
            merged = stitch_chunks(chunks)
            hypothesis = " ".join(s.text for s in merged)
            errors, ref_words = word_errors(ref["reference_text"], hypothesis, normalize)
            out = RESULTS / "transcripts" / slug(model) / f"{mp3.stem}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"model": model, "audio": mp3.name,
                                       "segments": [s.to_dict() for s in merged]}, indent=2) + "\n")
            row = {
                "model": model, "meeting": mp3.stem, "audio_seconds": round(duration, 1),
                "chunks": len(chunks), "asr_seconds": round(asr_seconds, 1),
                "real_time_factor": round(asr_seconds / duration, 3), "wer": round(errors / ref_words, 4),
                "word_errors": errors, "reference_words": ref_words, "model_load_seconds": round(load_seconds, 1),
            }
            rows.append(row)
            print(row)
    write_csv(RESULTS / f"asr_{slug('_'.join(m.split('/')[-1] for m in models))}.csv", rows)


def load_segments(source: str, audio_id: str) -> list[Segment]:
    if source == "reference":
        return [Segment(line["start"], line["end"], line["text"]) for line in reference_for(audio_id)["lines"]]
    data = json.loads((RESULTS / "transcripts" / slug(source) / f"{audio_id}.json").read_text())
    return [Segment.from_dict(s) for s in data["segments"]]


def run_extract(models: list[str], source: str, window: float, threads: int, dtype: str) -> None:
    rows = []
    audio_ids = [p.stem for p in sorted(AUDIO_DIR.glob("*.mp3"))]
    for model in models:
        if model == "rules":
            from meetflow.inference.fake import FakeExtractor

            extractor, load_seconds = FakeExtractor(), 0.0
        else:
            from meetflow.inference.hf import LLMExtractor

            started = time.perf_counter()
            extractor = LLMExtractor(model, threads=threads, dtype=dtype)
            load_seconds = time.perf_counter() - started
        for audio_id in audio_ids:
            ref = reference_for(audio_id)
            meeting_date = date.fromisoformat(ref["meeting_date"]) if ref["meeting_date"] else None
            segments = load_segments(source, audio_id)
            windows = extraction.split_windows(segments, window)
            t0 = time.perf_counter()
            raw_outputs = [extractor.extract(w, meeting_date) for w in windows]
            timing = {"windows": len(windows), "extract_seconds": round(time.perf_counter() - t0, 1),
                      "model_load_seconds": round(load_seconds, 1)}
            row = score_run(model, source, window, audio_id, raw_outputs, timing)
            rows.append(row)
            print(row)
    name = (f"extract_{slug('_'.join(m.split('/')[-1] for m in models))}__{slug(source.split('/')[-1])}"
            f"__w{int(window)}.csv")
    write_csv(RESULTS / name, rows)


def score_run(model: str, source: str, window: float, audio_id: str, raw_outputs: list[str], timing: dict) -> dict:
    """Validate raw model outputs with the current pipeline code, score them, save the details."""
    ref = reference_for(audio_id)
    meeting_date = date.fromisoformat(ref["meeting_date"]) if ref["meeting_date"] else None
    segments = load_segments(source, audio_id)
    parts, malformed = [], 0
    for raw in raw_outputs:
        try:
            parts.append(extraction.parse_model_output(raw))
        except Exception:
            malformed += 1
    parsed = extraction.merge_parsed(parts)
    report: dict = {}
    actions, decisions = extraction.postprocess(parsed, segments, meeting_date, report=report)
    metrics = evaluate_extraction([a.to_dict() for a in actions], [d.description for d in decisions],
                                  ref["expected"])
    out = RESULTS / "extractions" / slug(model) / slug(source) / f"w{int(window)}" / f"{audio_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": model, "transcript_source": source, "window_seconds": window,
                               "timing": timing, "raw_outputs": raw_outputs,
                               "actions": [a.to_dict() for a in actions],
                               "decisions": [d.to_dict() for d in decisions], "metrics": metrics},
                              indent=2, default=str) + "\n")
    return {"model": model, "transcripts": source, "meeting": audio_id, **timing, "malformed_windows": malformed,
            "dropped_items": parsed.dropped, "ungrounded_items": report.get("ungrounded_items", 0),
            **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in metrics.items()}}


def run_rescore() -> None:
    """Re-validate and re-score saved raw model outputs after a change to the validation code."""
    for run_dir in sorted((RESULTS / "extractions").glob("*/*/w*")):
        files = sorted(run_dir.glob("*.json"))
        first = json.loads(files[0].read_text())
        model, source, window = first["model"], first["transcript_source"], int(run_dir.name[1:])
        csv_path = RESULTS / f"extract_{slug(model.split('/')[-1])}__{slug(source.split('/')[-1])}__w{window}.csv"
        old = {r["meeting"]: r for r in csv.DictReader(csv_path.open())} if csv_path.exists() else {}
        rows = []
        for path in files:
            data = json.loads(path.read_text())
            prior = old.get(path.stem, {})
            timing = data.get("timing") or {k: prior.get(k) for k in ("windows", "extract_seconds", "model_load_seconds")}
            rows.append(score_run(model, source, window, path.stem, data["raw_outputs"], timing))
        write_csv(csv_path, rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    asr = sub.add_parser("asr")
    asr.add_argument("--models", nargs="+", required=True)
    asr.add_argument("--chunk-seconds", type=float, default=60)
    asr.add_argument("--overlap", type=float, default=2)
    asr.add_argument("--threads", type=int, default=4)
    ext = sub.add_parser("extract")
    ext.add_argument("--models", nargs="+", required=True, help="'rules' or Hugging Face model ids")
    ext.add_argument("--transcripts", default="reference", help="'reference' or an ASR model id already run")
    ext.add_argument("--window", type=float, default=300)
    ext.add_argument("--threads", type=int, default=4)
    ext.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    sub.add_parser("rescore", help="re-validate saved raw outputs with the current code")
    args = parser.parse_args()
    if args.command == "asr":
        run_asr(args.models, args.chunk_seconds, args.overlap, args.threads)
    elif args.command == "extract":
        run_extract(args.models, args.transcripts, args.window, args.threads, args.dtype)
    else:
        run_rescore()
    return 0


if __name__ == "__main__":
    sys.exit(main())
