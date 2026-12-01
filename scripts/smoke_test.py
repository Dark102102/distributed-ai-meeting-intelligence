"""End-to-end check against a running deployment.

Uploads one or more recordings, polls until each is ready, approves every proposed task,
finalizes the review and downloads the CSV export.

    python scripts/smoke_test.py                       # generated 2-minute silent WAV, localhost
    python scripts/smoke_test.py --count 5             # 5 concurrent uploads
    python scripts/smoke_test.py meeting.mp3 --api http://VM_IP:8000
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx


def make_silent_wav(path: Path, seconds: float) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(b"\x00\x00" * int(seconds * 16_000))
    return path


def run_one(api: str, audio: Path, timeout: float, meeting_date: str | None) -> dict:
    with httpx.Client(base_url=api, timeout=60) as client:
        started = time.perf_counter()
        with audio.open("rb") as handle:
            data = {"meeting_date": meeting_date} if meeting_date else {}
            response = client.post("/meetings", files={"file": (audio.name, handle, "audio/wav")}, data=data)
        response.raise_for_status()
        accepted = time.perf_counter() - started
        meeting_id = response.json()["id"]
        print(f"[{meeting_id[:8]}] accepted in {accepted * 1000:.0f} ms")

        last = None
        while True:
            meeting = client.get(f"/meetings/{meeting_id}").json()
            label = f"{meeting['status']} {meeting['progress']['percent']:.0f}%"
            if label != last:
                print(f"[{meeting_id[:8]}] {label}")
                last = label
            if meeting["status"] in ("ready_for_review", "failed"):
                break
            if time.perf_counter() - started > timeout:
                raise TimeoutError(f"meeting {meeting_id} not ready after {timeout}s")
            time.sleep(0.5)
        total = time.perf_counter() - started
        if meeting["status"] == "failed":
            return {"id": meeting_id, "ok": False, "error": meeting["error_message"], "seconds": total}

        results = client.get(f"/meetings/{meeting_id}/results").json()
        approvals = [{"id": a["id"], "review_status": "approved"} for a in results["actions"]]
        client.patch(f"/meetings/{meeting_id}/tasks", json={"tasks": approvals, "finalize": True}).raise_for_status()
        csv_text = client.get(f"/meetings/{meeting_id}/export", params={"format": "csv"}).text
        return {
            "id": meeting_id,
            "ok": True,
            "seconds": total,
            "segments": len(results["transcript"]),
            "actions": len(results["actions"]),
            "decisions": len(results["decisions"]),
            "exported_rows": max(0, len(csv_text.strip().splitlines()) - 1),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", nargs="?", type=Path, help="WAV/MP3 file (default: generated silent WAV)")
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--seconds", type=float, default=130, help="length of the generated WAV")
    parser.add_argument("--count", type=int, default=1, help="number of concurrent uploads")
    parser.add_argument("--meeting-date", default=None, help="ISO date sent with each upload")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    health = httpx.get(f"{args.api}/health", timeout=10)
    print(f"health: {health.status_code} {health.json()}")
    if health.status_code != 200:
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        audio = args.audio or make_silent_wav(Path(tmp) / "smoke.wav", args.seconds)
        with ThreadPoolExecutor(max_workers=args.count) as pool:
            results = list(pool.map(lambda _: run_one(args.api, audio, args.timeout, args.meeting_date),
                                    range(args.count)))

    print()
    for result in results:
        print(result)
    ok = all(r["ok"] for r in results)
    print(f"\n{sum(r['ok'] for r in results)}/{len(results)} succeeded; "
          f"max end-to-end {max(r['seconds'] for r in results):.1f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
