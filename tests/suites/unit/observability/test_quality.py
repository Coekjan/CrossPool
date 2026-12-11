"""Cumulative checkpoint conservation and unknown final evidence."""

from typing import cast

import pytest
from pydantic import ValidationError
from tests.support.observability import RUN_ID, transport_results

from xpool.observability import ObservationError, QualityCheckpoint, reconstruct
from xpool.observability.models import Counters


def checkpoint_data() -> dict[str, object]:
    return {
        "contract_version": 8,
        "run_id": RUN_ID,
        "producer_id": 3,
        "revision": 1,
        "host_time_ns": 400,
        "collection_state": "closed",
        "export_state": "closed",
        "stop_reason": None,
        "last_attempted_sequence": 5,
        "pending": 0,
        "tail": "complete",
        "counter_exhausted": False,
        "exact_totals": True,
        "counters": dict.fromkeys(Counters.model_fields, 0)
        | {"attempted": 5, "committed": 3, "dropped_full": 1, "abandoned": 1, "copied": 3, "exported": 3},
    }


def checkpoint(revision: int, attempted: int, exported: int) -> QualityCheckpoint:
    data = checkpoint_data()
    data["revision"] = revision
    data["host_time_ns"] = revision * 100
    data["last_attempted_sequence"] = attempted
    counters = cast(dict[str, int], data["counters"])
    counters.update(
        attempted=attempted, committed=attempted, copied=exported, exported=exported, dropped_full=0, abandoned=0
    )
    return QualityCheckpoint.model_validate(data)


def test_cumulative_checkpoints_are_not_summed() -> None:
    first, latest = checkpoint(1, 3, 2), checkpoint(2, 5, 3)
    result = reconstruct((), checkpoints=(latest, first))
    assert result.quality.checkpoints[(RUN_ID, 3)] == latest


def test_unknown_tail_never_upgrades_prior_counters_to_final_totals() -> None:
    point = checkpoint(1, 5, 3).model_copy(update={"tail": "unknown", "pending": None})
    result = reconstruct((), checkpoints=(point,))
    assert result.quality.final_counters[(point.run_id, point.producer_id)] is None
    assert "tail_unknown" in result.quality.codes


def test_counter_saturation_retains_lower_bound_without_wrapping() -> None:
    data = checkpoint_data()
    counters = cast(dict[str, int], data["counters"])
    counters["attempted"] = 2**64 - 1
    data.update(counter_exhausted=True, exact_totals=False)
    point = QualityCheckpoint.model_validate(data)
    result = reconstruct((), checkpoints=(point,))
    assert point.counters.attempted == 2**64 - 1
    assert result.quality.final_counters[(point.run_id, point.producer_id)] is None
    assert "counter_exhausted" in result.quality.codes
    assert "totals_inexact" in result.quality.codes


def test_invalid_conservation_and_regression_are_rejected() -> None:
    data = checkpoint_data()
    counters = cast(dict[str, int], data["counters"])
    counters["exported"] = 10
    with pytest.raises(ValidationError):
        QualityCheckpoint.model_validate(data)
    with pytest.raises(ObservationError) as caught:
        reconstruct((), checkpoints=(checkpoint(1, 5, 3), checkpoint(2, 3, 2)))
    assert caught.value.code == "identity_conflict"


@pytest.mark.parametrize(
    "changes,final",
    [
        ({}, True),
        ({"collection_state": "stopped", "export_state": "failed"}, True),
        ({"collection_state": "active"}, False),
        ({"export_state": "active"}, False),
        ({"tail": "unknown"}, False),
        ({"tail": "pending"}, False),
        ({"exact_totals": False}, False),
    ],
)
def test_final_counters_require_exact_closed_evidence(changes: dict[str, object], final: bool) -> None:
    data = checkpoint_data()
    data.update(collection_state="closed", export_state="closed", tail="complete", exact_totals=True)
    data.update(changes)
    point = QualityCheckpoint.model_validate(data)
    result = reconstruct((), checkpoints=(point,))
    counters = result.quality.final_counters[(point.run_id, point.producer_id)]
    assert (counters is not None) == final
    if final:
        assert counters == point.counters.model_dump()


def test_single_pass_inputs_preserve_the_complete_reconstruction() -> None:
    events = transport_results()
    points = (checkpoint(1, 50, 50),)
    metadata = (events[0].metadata,)
    expected = reconstruct(events, metadata=metadata, checkpoints=points)
    actual = reconstruct(iter(events), metadata=iter(metadata), checkpoints=iter(points))
    assert actual == expected
