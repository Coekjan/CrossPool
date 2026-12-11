from dataclasses import replace

import pytest
from tests.support.observability import event, transport_results

from xpool.observability import reconstruct
from xpool.observability.wire import CalibrationEventKind, EventRole


def test_identical_local_ids_in_different_runs_are_distinct() -> None:
    first = transport_results()[0]
    run_id = "99999999-9999-4999-8999-999999999999"
    second = replace(
        first,
        metadata=first.metadata.model_copy(update={"run_id": run_id}),
        source=replace(first.source, identity=replace(first.source.identity, run_id=run_id)),
    )
    assert len(reconstruct((first, second)).of_kind("operation")) == 2


@pytest.mark.parametrize("failed", [False, True])
def test_calibration_retains_only_observed_timestamps(failed: bool) -> None:
    sample_event = event(
        CalibrationEventKind.CALIBRATION_SAMPLE_FAILED if failed else CalibrationEventKind.CALIBRATION_SAMPLE_SUCCEEDED,
        producer=1,
        role=EventRole.COLLECTOR,
        data0=90,
        data1=0 if failed else 10,
        data2=3 if failed else 100,
        data3=2,
        data4=1,
    )
    (sample,) = reconstruct((sample_event,)).calibration_samples
    assert (sample.attempt_sequence, sample.host_before_ns, sample.device_clock_domain_id) == (1, 90, 2)
    assert (sample.device_time_ns, sample.host_after_ns, sample.failure_code) == (
        (None, None, "timed_out") if failed else (10, 100, None)
    )
