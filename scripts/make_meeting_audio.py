"""Turn a meeting script (benchmarks/meetings/*.json) into multi-voice audio plus a reference.

Uses the macOS `say` text-to-speech voices and ffmpeg. Because we write the script, we know
exactly what was said, when, and which action items it contains, so no manual annotation is
needed. (Synthetic speech is cleaner than a real meeting, so word error rates will look
optimistic; the --noise-snr option adds background noise to make it harder.)

    python scripts/make_meeting_audio.py benchmarks/meetings/*.json
    python scripts/make_meeting_audio.py benchmarks/meetings/m01_sprint_planning.json --noise-snr 15

Writes benchmarks/audio/<id>[_snrNN].mp3 and benchmarks/references/<id>.json.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
import wave
from array import array
from pathlib import Path

RATE = 16_000
ROOT = Path(__file__).resolve().parents[1]


def synthesize(text: str, voice: str, out: Path) -> None:
    subprocess.run(
        ["say", "-v", voice, "--file-format=WAVE", "--data-format=LEI16@16000", "-o", str(out), text],
        check=True,
    )


def read_samples(path: Path) -> array:
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != RATE or handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise RuntimeError(f"unexpected audio format from say: {path}")
        samples = array("h")
        samples.frombytes(handle.readframes(handle.getnframes()))
        return samples


def add_noise(samples: array, snr_db: float, seed: int = 7) -> array:
    rng = random.Random(seed)
    speech_power = sum(s * s for s in samples) / max(1, len(samples))
    noise_std = (speech_power / (10 ** (snr_db / 10))) ** 0.5
    noisy = array("h")
    for s in samples:
        noisy.append(max(-32768, min(32767, int(s + rng.gauss(0.0, noise_std)))))
    return noisy


def build(script_path: Path, noise_snr: float | None, pause: float) -> None:
    script = json.loads(script_path.read_text())
    audio_dir, ref_dir = ROOT / "benchmarks" / "audio", ROOT / "benchmarks" / "references"
    audio_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    samples = array("h", [0] * int(0.5 * RATE))
    reference_lines = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (speaker, text) in enumerate(script["lines"]):
            clip = Path(tmp) / f"line_{i:03d}.wav"
            synthesize(text, script["voices"][speaker], clip)
            start = len(samples) / RATE
            samples.extend(read_samples(clip))
            reference_lines.append({"speaker": speaker, "start": round(start, 2),
                                    "end": round(len(samples) / RATE, 2), "text": text})
            samples.extend([0] * int(pause * RATE))
        if noise_snr is not None:
            samples = add_noise(samples, noise_snr)

        wav_path = Path(tmp) / "meeting.wav"
        with wave.open(str(wav_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(RATE)
            handle.writeframes(samples.tobytes())
        suffix = f"_snr{int(noise_snr)}" if noise_snr is not None else ""
        mp3_path = audio_dir / f"{script['id']}{suffix}.mp3"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(wav_path),
                        "-ac", "1", "-b:a", "64k", str(mp3_path)], check=True)

    duration = len(samples) / RATE
    reference = {
        "id": script["id"],
        "title": script["title"],
        "meeting_date": script["meeting_date"],
        "duration_seconds": round(duration, 2),
        "lines": reference_lines,
        "reference_text": " ".join(line["text"] for line in reference_lines),
        "expected": script["expected"],
    }
    (ref_dir / f"{script['id']}.json").write_text(json.dumps(reference, indent=2) + "\n")
    words = len(reference["reference_text"].split())
    print(f"{mp3_path.relative_to(ROOT)}: {duration:.0f}s, {len(reference_lines)} lines, {words} words")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scripts", nargs="+", type=Path)
    parser.add_argument("--noise-snr", type=float, default=None, help="add white noise at this SNR (dB)")
    parser.add_argument("--pause", type=float, default=0.6, help="silence between lines (seconds)")
    args = parser.parse_args()
    if shutil.which("say") is None or shutil.which("ffmpeg") is None:
        print("needs macOS `say` and ffmpeg", file=sys.stderr)
        return 1
    for path in args.scripts:
        build(path, args.noise_snr, args.pause)
    return 0


if __name__ == "__main__":
    sys.exit(main())
