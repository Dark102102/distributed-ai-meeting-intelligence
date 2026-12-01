"""Audio validation, normalization (ffmpeg) and overlap-aware chunk planning."""

from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

from meetflow.errors import AudioProcessingError, AudioValidationError

ALLOWED_EXTENSIONS: dict[str, str] = {".wav": "audio/wav", ".mp3": "audio/mpeg"}
TARGET_SAMPLE_RATE = 16_000  # what Whisper expects


def header_duration(path: str | Path) -> float:
    """Read the duration from the file header without decoding the audio.

    The API uses this for fast validation; full decoding happens later in a worker.
    """
    from mutagen.mp3 import MP3
    from mutagen.wave import WAVE

    path = Path(path)
    loader = {".wav": WAVE, ".mp3": MP3}.get(path.suffix.lower())
    if loader is None:
        raise AudioValidationError(f"unsupported file type {path.suffix!r}")
    try:
        length = float(loader(path).info.length or 0.0)
    except Exception as exc:  # mutagen raises many different parser errors
        raise AudioValidationError(
            f"could not read the audio header ({type(exc).__name__}); is this a valid {path.suffix} file?"
        ) from None
    if length <= 0:
        raise AudioValidationError("the recording has zero length")
    return length


def require_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise AudioProcessingError("ffmpeg is not installed on this worker")
    return exe


def normalize_to_wav(src: str | Path, dst: str | Path, sample_rate: int = TARGET_SAMPLE_RATE) -> Path:
    """Decode any supported input to 16 kHz mono 16-bit PCM WAV."""
    cmd = [
        require_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        raise AudioProcessingError("ffmpeg timed out while decoding the audio") from None
    if proc.returncode != 0:
        detail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit code {proc.returncode}"
        raise AudioProcessingError(f"ffmpeg could not decode the audio: {detail}")
    return Path(dst)


def wav_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def slice_wav(src: str | Path, dst: str | Path, start: float, end: float) -> Path:
    """Copy [start, end) seconds of a PCM WAV file. Sample-exact, no re-encoding."""
    with wave.open(str(src), "rb") as reader:
        rate = reader.getframerate()
        total = reader.getnframes()
        first = max(0, int(round(start * rate)))
        last = min(total, int(round(end * rate)))
        if last <= first:
            raise AudioProcessingError(f"empty audio slice {start:.2f}-{end:.2f}s")
        reader.setpos(first)
        frames = reader.readframes(last - first)
        channels, width = reader.getnchannels(), reader.getsampwidth()
    with wave.open(str(dst), "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(width)
        writer.setframerate(rate)
        writer.writeframes(frames)
    return Path(dst)


@dataclass(frozen=True)
class ChunkPlan:
    index: int
    start: float
    end: float
    owned_start: float
    owned_end: float


def plan_chunks(
    duration: float, chunk_seconds: float, overlap_seconds: float, min_last_seconds: float = 5.0
) -> list[ChunkPlan]:
    """Split [0, duration] into overlapping chunks.

    Consecutive chunks overlap by `overlap_seconds` so words at a boundary are heard whole by at
    least one chunk. Each chunk "owns" the region up to the middle of its overlaps; the stitcher
    keeps a segment only from the chunk that owns the segment's midpoint, so every moment of
    audio is kept exactly once. A very short final chunk is merged into the previous one.
    """
    if duration <= 0:
        raise ValueError("duration must be positive")
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive")
    if not 0 <= overlap_seconds < chunk_seconds:
        raise ValueError("overlap_seconds must be >= 0 and smaller than chunk_seconds")

    step = chunk_seconds - overlap_seconds
    starts = [0.0]
    while starts[-1] + chunk_seconds < duration:
        starts.append(len(starts) * step)
    ends = [min(start + chunk_seconds, duration) for start in starts]
    if len(starts) > 1 and duration - starts[-1] < min_last_seconds:
        starts.pop()
        ends.pop()
        ends[-1] = duration

    plans: list[ChunkPlan] = []
    last = len(starts) - 1
    for i, (start, end) in enumerate(zip(starts, ends)):
        owned_start = 0.0 if i == 0 else (start + ends[i - 1]) / 2
        owned_end = duration if i == last else (starts[i + 1] + end) / 2
        plans.append(ChunkPlan(i, round(start, 3), round(end, 3), round(owned_start, 3), round(owned_end, 3)))
    return plans
