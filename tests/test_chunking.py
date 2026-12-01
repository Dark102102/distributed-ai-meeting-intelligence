import pytest

from meetflow.audio import plan_chunks


def test_short_recording_is_one_chunk():
    plan = plan_chunks(30, 60, 2)
    assert len(plan) == 1
    assert (plan[0].start, plan[0].end, plan[0].owned_start, plan[0].owned_end) == (0, 30, 0, 30)


def test_chunks_overlap_and_owned_regions_tile_the_recording():
    plan = plan_chunks(130, 60, 2)
    assert [(c.start, c.end) for c in plan] == [(0, 60), (58, 118), (116, 130)]
    assert plan[0].owned_start == 0 and plan[-1].owned_end == 130
    for left, right in zip(plan, plan[1:]):
        assert right.start < left.end  # consecutive chunks overlap
        assert left.owned_end == right.owned_start  # ownership has no gaps or double coverage
    assert [c.owned_start for c in plan] == [0, 59, 117]


def test_tiny_final_chunk_is_merged_into_previous():
    plan = plan_chunks(119, 60, 2, min_last_seconds=5)
    assert [(c.start, c.end) for c in plan] == [(0, 60), (58, 119)]


def test_fifteen_minute_meeting():
    plan = plan_chunks(900, 60, 2)
    assert len(plan) == 16
    assert plan[-1].end == 900


@pytest.mark.parametrize("args", [(0, 60, 2), (100, 0, 0), (100, 60, 60), (100, 60, -1)])
def test_invalid_arguments_are_rejected(args):
    with pytest.raises(ValueError):
        plan_chunks(*args)
