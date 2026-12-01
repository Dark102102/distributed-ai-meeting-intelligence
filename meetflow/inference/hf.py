"""Hugging Face backends: Whisper for speech recognition, a small instruction-tuned LLM for extraction.

Both run on CPU. Each worker process loads its model once and reuses it for every task.
`torch_threads` caps the CPU threads per process so several worker processes on one VM do not
fight over the same cores.
"""

from __future__ import annotations

import logging
import time
import wave
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np

from meetflow.errors import AudioProcessingError
from meetflow.inference.base import Segment

log = logging.getLogger(__name__)


def _set_threads(threads: int) -> None:
    import torch

    if threads > 0:
        torch.set_num_threads(threads)


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit mono PCM WAV (what preprocessing produces) as float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise AudioProcessingError("expected 16-bit mono WAV chunks")
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0, rate


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0


def segments_from_whisper(
    output: dict, samples: np.ndarray, rate: int, offset: float, duration: float, silence_rms: float
) -> list[Segment]:
    """Convert pipeline output to absolute-time segments.

    Whisper sometimes "hears" words in silence ("Thank you."). Segments whose audio is
    effectively silent are dropped.
    """
    segments = []
    for piece in output.get("chunks") or []:
        text = (piece.get("text") or "").strip()
        start, end = piece.get("timestamp") or (None, None)
        if not text or start is None:
            continue
        start = max(0.0, min(float(start), duration))
        end = duration if end is None else max(start, min(float(end), duration))
        window = samples[int(start * rate):max(int(end * rate), int(start * rate) + 1)]
        if window.size and rms(window) < silence_rms:
            continue
        segments.append(Segment(round(offset + start, 3), round(offset + end, 3), text))
    if not segments and output.get("text", "").strip() and rms(samples) >= silence_rms:
        segments.append(Segment(round(offset, 3), round(offset + duration, 3), output["text"].strip()))
    return segments


class WhisperTranscriber:
    def __init__(self, model_name: str, threads: int = 0, silence_rms: float = 0.002):
        from transformers import pipeline

        _set_threads(threads)
        started = time.perf_counter()
        self.name = model_name
        self.silence_rms = silence_rms
        self._english_only = model_name.endswith(".en")
        self._pipe = pipeline("automatic-speech-recognition", model=model_name, device="cpu")
        log.info("loaded %s in %.1fs", model_name, time.perf_counter() - started)

    def transcribe(self, audio_path: str, offset_seconds: float, duration_seconds: float) -> list[Segment]:
        samples, rate = load_wav(audio_path)
        if rms(samples) < self.silence_rms:
            return []
        kwargs = {} if self._english_only else {"generate_kwargs": {"language": "english", "task": "transcribe"}}
        output = self._pipe({"raw": samples, "sampling_rate": rate}, return_timestamps=True, **kwargs)
        return segments_from_whisper(output, samples, rate, offset_seconds, len(samples) / rate, self.silence_rms)


SYSTEM_PROMPT = """You extract follow-up work from a meeting transcript.
Each transcript line starts with its time in seconds, like [82.4]. Speaker names are not given;
work out who is responsible from the words (for example "Tom, please ..." or "Thanks Rosa").

Return ONLY a JSON object:
{"actions": [{"description": "...", "owner": "..." or null, "due_date_text": "..." or null, "source_start_seconds": 0.0}],
 "decisions": [{"description": "...", "source_start_seconds": 0.0}]}

Rules:
- An action is a task that someone was asked to do or agreed to do. Include every one.
- If one sentence gives a task to two people, or gives one person two tasks, write separate actions.
- Do NOT include suggestions ("maybe we could"), questions, ideas, or items the group postponed or left open.
- description: a short phrase starting with a verb. Do not put the person's name in it.
- owner: the first name of the responsible person exactly as written in the transcript, or null if unclear. Never guess.
- due_date_text: the deadline words exactly as spoken, or null if no deadline was said.
- source_start_seconds: the time of the line where the task was first assigned (not a later recap).
- A decision is something the group decided or agreed on ("we decided", "we agreed", "let's go with").
- Each action and decision appears once. A recap at the end repeats earlier items; do not list them again."""

# A worked example from an unrelated domain (a bakery), so that if a model copies it,
# the copied items are obviously not in the meeting and the grounding check removes them.
EXAMPLE_TRANSCRIPT = """[0.0] Morning all. Two things today, the holiday menu and the delivery van.
[6.5] Tom, please order the extra flour by Wednesday.
[11.0] Sure, I'll order it by Wednesday.
[14.2] Maybe we could add a gluten free cake. Something to think about.
[19.8] We decided to keep the same holiday menu as last year.
[25.1] I'll call the mechanic about the van tomorrow.
[29.0] Thanks Rosa. Tom and Rosa, please each send me your vacation dates.
[34.6] To recap, Tom orders the flour and Rosa calls the mechanic."""

EXAMPLE_OUTPUT = """{"actions": [
  {"description": "Order the extra flour", "owner": "Tom", "due_date_text": "Wednesday", "source_start_seconds": 6.5},
  {"description": "Call the mechanic about the van", "owner": "Rosa", "due_date_text": "tomorrow", "source_start_seconds": 25.1},
  {"description": "Send vacation dates", "owner": "Tom", "due_date_text": null, "source_start_seconds": 29.0},
  {"description": "Send vacation dates", "owner": "Rosa", "due_date_text": null, "source_start_seconds": 29.0}],
 "decisions": [
  {"description": "Keep the same holiday menu as last year", "source_start_seconds": 19.8}]}"""


def format_transcript(segments: Sequence[Segment]) -> str:
    return "\n".join(f"[{s.start:.1f}] {s.text}" for s in segments)


class LLMExtractor:
    def __init__(self, model_name: str, threads: int = 0, max_new_tokens: int = 1024, dtype: str = "float32"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _set_threads(threads)
        started = time.perf_counter()
        self.name = model_name
        self.max_new_tokens = max_new_tokens
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype))
        self._model.eval()
        log.info("loaded %s (%s) in %.1fs", model_name, dtype, time.perf_counter() - started)

    def build_messages(self, segments: Sequence[Segment], meeting_date: date | None) -> list[dict[str, str]]:
        header = f"Meeting date: {meeting_date.isoformat()}\n" if meeting_date else ""
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Transcript:\n{EXAMPLE_TRANSCRIPT}"},
            {"role": "assistant", "content": EXAMPLE_OUTPUT},
            {"role": "user", "content": f"{header}Transcript:\n{format_transcript(segments)}"},
        ]

    def extract(self, segments: Sequence[Segment], meeting_date: date | None) -> str:
        if not segments:
            return '{"actions": [], "decisions": []}'
        inputs = self._tokenizer.apply_chat_template(
            self.build_messages(segments, meeting_date),
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,  # Qwen3 "thinking" mode off; ignored by other chat templates
        )
        with self._torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        prompt_tokens = inputs["input_ids"].shape[1]
        return self._tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True)
