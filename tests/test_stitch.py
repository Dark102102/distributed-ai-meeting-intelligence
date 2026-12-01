import pytest

from meetflow.audio import plan_chunks
from meetflow.errors import StitchError
from meetflow.inference.base import Segment
from meetflow.inference.fake import FakeTranscriber
from meetflow.stitch import ChunkTranscript, stitch_chunks


def _fake_chunks(duration, chunk_seconds, overlap):
    transcriber = FakeTranscriber()
    return [
        ChunkTranscript(c.index, c.start, c.end, c.owned_start, c.owned_end,
                        transcriber.transcribe("unused.wav", c.start, c.end - c.start))
        for c in plan_chunks(duration, chunk_seconds, overlap)
    ]


@pytest.mark.parametrize("duration", [130, 300])
@pytest.mark.parametrize("chunk_seconds,overlap", [(30, 2), (60, 2), (60, 7), (62, 7), (120, 5)])
def test_stitched_transcript_equals_unchunked_transcript(duration, chunk_seconds, overlap):
    reference = FakeTranscriber().transcribe("unused.wav", 0, duration)
    merged = stitch_chunks(_fake_chunks(duration, chunk_seconds, overlap))
    assert [(s.start, s.text) for s in merged] == [(s.start, s.text) for s in reference]


def test_chunks_arriving_out_of_order_are_merged_chronologically():
    chunks = _fake_chunks(130, 60, 2)
    merged = stitch_chunks(list(reversed(chunks)))
    assert merged == stitch_chunks(chunks)
    assert [s.start for s in merged] == sorted(s.start for s in merged)


def test_missing_chunk_is_an_error():
    chunks = _fake_chunks(130, 60, 2)
    with pytest.raises(StitchError):
        stitch_chunks([chunks[0], chunks[2]])


def test_words_repeated_across_a_boundary_are_trimmed():
    left = ChunkTranscript(0, 0, 60, 0, 59, [Segment(50, 59.5, "please finish the database migration by Friday")])
    right = ChunkTranscript(1, 58, 120, 59, 120, [Segment(59.6, 66, "migration by Friday Sarah will review the docs")])
    assert [s.text for s in stitch_chunks([left, right])] == [
        "please finish the database migration by Friday",
        "Sarah will review the docs",
    ]
