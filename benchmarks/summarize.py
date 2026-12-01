"""Aggregate benchmark CSVs into Markdown tables (micro-averaged over meetings).

    python benchmarks/summarize.py            # prints tables, writes benchmarks/results/SUMMARY.md
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def _num(value: str) -> float | None:
    return None if value in ("", "None") else float(value)


def asr_table() -> str:
    """Each (model, meeting) counted once (latest file wins), over meetings every model has run."""
    latest: dict[tuple[str, str], dict] = {}
    for path in sorted(RESULTS.glob("asr_*.csv"), key=lambda p: p.stat().st_mtime):
        for row in csv.DictReader(path.open()):
            latest[(row["model"], row["meeting"])] = row
    models = sorted({m for m, _ in latest})
    common = set.intersection(*({mt for m2, mt in latest if m2 == m} for m in models))
    lines = [f"Meetings: {', '.join(sorted(common))}", "",
             "| ASR model | WER | CPU seconds per audio minute |", "|---|---|---|"]
    for model in models:
        rows = [latest[(model, meeting)] for meeting in common]
        errors = sum(int(r["word_errors"]) for r in rows)
        words = sum(int(r["reference_words"]) for r in rows)
        seconds = sum(float(r["asr_seconds"]) for r in rows)
        audio = sum(float(r["audio_seconds"]) for r in rows)
        lines.append(f"| {model} | {errors / words:.1%} | {60 * seconds / audio:.1f} |")
    return "\n".join(lines)


def extraction_table() -> str:
    lines = ["| Run | Model | Window | Precision | Recall | Owner acc. | Due acc. | Decision P/R "
             "| Suggestions as tasks | Ungrounded dropped | Extract s/meeting |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for path in sorted(RESULTS.glob("extract_*.csv")):
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in csv.DictReader(path.open()):
            groups[row["model"]].append(row)
        run = path.stem.replace("extract_", "")
        window = run.rsplit("__w", 1)[-1] if "__w" in run else "300"
        for model, rows in groups.items():
            pred = sum(int(r["actions_predicted"]) for r in rows)
            exp = sum(int(r["actions_expected"]) for r in rows)
            tp = sum(int(r["actions_matched"]) for r in rows)
            own = sum((_num(r["owner_accuracy"]) or 0) * int(r["actions_matched"]) for r in rows)
            due = sum((_num(r["due_text_accuracy"]) or 0) * int(r["actions_matched"]) for r in rows)
            dec_p = sum(float(r["decision_precision"]) for r in rows) / len(rows)
            dec_r = sum(float(r["decision_recall"]) for r in rows) / len(rows)
            sug = sum(int(r["suggestions_wrongly_extracted"]) for r in rows)
            ung = sum(int(r.get("ungrounded_items") or 0) for r in rows)
            secs = sum(float(r["extract_seconds"]) for r in rows) / len(rows)
            lines.append(
                f"| {'v1 prompt' if 'v1prompt' in run else run.split('__')[1]} | {model} | {window} "
                f"| {tp / pred if pred else 0:.2f} | {tp / exp:.2f} | {own / tp if tp else 0:.2f} "
                f"| {due / tp if tp else 0:.2f} | {dec_p:.2f}/{dec_r:.2f} | {sug} | {ung} | {secs:.0f} |")
    return "\n".join(lines)


def main() -> None:
    text = (f"# Benchmark summary\n\n## Speech recognition\n\n{asr_table()}\n\n"
            f"## Action and decision extraction\n\n{extraction_table()}\n")
    (RESULTS / "SUMMARY.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
