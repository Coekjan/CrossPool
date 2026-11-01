from dataclasses import replace
from fractions import Fraction

import pytest
from pydantic import ValidationError
from tests.support.observability import RUN_ID, calibration_events, event, metadata, presence, transport_results

from xpool.observability import ObservationError, reconstruct
from xpool.observability.calibration import (
    CalibrationError,
    CalibrationStatus,
    LoadPhase,
    LoadPhaseRange,
    MappingStatus,
    Sampler,
    calibrate,
    estimate_drift,
    estimate_duration,
)
from xpool.observability.calibration_index import SamplerDeclaration, SamplerDiagnostics, build_calibration, map_event
from xpool.observability.errors import ErrorCode
from xpool.observability.wire import EventRole, GraphEventKind, GraphMode, GraphPhase, PresenceBit


def declaration(last: int = 10) -> SamplerDeclaration:
    return SamplerDeclaration(
        sampler=Sampler(run_id=RUN_ID, host_producer=1, device_clock_domain_id=2, raw_epoch=1),
        declared_attempt_range=(1, last),
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"declared_attempt_range": (10, 1)},
        {"observation_interval": (100, 1)},
        {"load_phases": (LoadPhaseRange(first=5, last=1, phase=LoadPhase.IDLE),)},
        {
            "load_phases": (
                LoadPhaseRange(first=1, last=5, phase=LoadPhase.IDLE),
                LoadPhaseRange(first=5, last=10, phase=LoadPhase.SERVING),
            )
        },
        {"load_phases": (LoadPhaseRange(first=1, last=11, phase=LoadPhase.IDLE),)},
        {"diagnostics": SamplerDiagnostics(attempted=1, failed=2)},
    ],
    ids=("attempt-range", "observation-range", "phase-range", "phase-overlap", "phase-outside", "counts"),
)
@pytest.mark.parametrize("retained_samples", [False, True])
def test_invalid_declaration_semantics_preserve_sampler_and_available_sources(
    updates: dict[str, object], retained_samples: bool
) -> None:
    value = SamplerDeclaration.model_validate({**declaration().model_dump(), **updates})
    events = calibration_events() if retained_samples else ()
    view = reconstruct(events)
    with pytest.raises(CalibrationError) as caught:
        build_calibration(view, (value,))
    assert caught.value.code == ErrorCode.INVALID_SAMPLE
    assert caught.value.sampler == value.sampler
    assert caught.value.producer == value.sampler.host_producer
    assert set(caught.value.sources) == {event.source for event in events}


@pytest.mark.parametrize("value", [-1, 2**64, True])
def test_declaration_fields_still_reject_invalid_integer_inputs_at_construction(value: int) -> None:
    with pytest.raises(ValidationError) as caught:
        SamplerDiagnostics(attempted=value)
    assert caught.value.errors()[0]["loc"] == ("attempted",)
    with pytest.raises(ValidationError) as caught:
        SamplerDeclaration(sampler=declaration().sampler, observation_interval=(0, value))
    assert caught.value.errors()[0]["loc"] == ("observation_interval", 1)


def test_phase_partition_and_equal_counts_are_valid_at_the_build_boundary() -> None:
    value = SamplerDeclaration(
        sampler=declaration().sampler,
        declared_attempt_range=(1, 10),
        load_phases=(
            LoadPhaseRange(first=6, last=10, phase=LoadPhase.SERVING),
            LoadPhaseRange(first=1, last=5, phase=LoadPhase.IDLE),
        ),
        diagnostics=SamplerDiagnostics(attempted=10, failed=10),
    )
    view = reconstruct(calibration_events())
    assert build_calibration(view, (value,)).models[0].status == CalibrationStatus.VALID


def test_direct_calibration_still_rejects_reversed_attempt_declarations() -> None:
    view = reconstruct(calibration_events())
    block = build_calibration(view, (declaration(),)).models[0].block
    with pytest.raises(CalibrationError) as caught:
        calibrate(block.model_copy(update={"declared_attempt_range": (10, 1)}))
    assert caught.value.code == ErrorCode.INVALID_SAMPLE
    assert caught.value.sampler == block.sampler


def test_common_host_identity_and_process_device_domains_remain_independent() -> None:
    host = event(
        GraphEventKind.GRAPH_CAPTURE_BEGIN,
        producer=1,
        role=EventRole.INSTANCE,
        presence=presence(PresenceBit.GRAPH_TEMPLATE),
        graph_owner=1,
        graph_template=1,
        data0=GraphMode.REPLAY,
        data1=GraphPhase.DECODE,
    )
    view = reconstruct((host, *transport_results()))
    index = build_calibration(view, ())
    assert map_event(index, host).estimate_ns == host.record.raw_time_ns
    for domain in (2, 3, 4):
        assert index.map_raw(host.source.identity.run_id, domain, 55).status == MappingStatus.UNCALIBRATED


def test_known_mapping_and_source_check() -> None:
    view = reconstruct(calibration_events())
    index = build_calibration(view, (declaration(),))
    assert index.map_raw(declaration().sampler.run_id, 2, 55).estimate_ns == 155
    event = next(iter(view.events.values()))
    result = map_event(index, event)
    assert result.sources == (event.source,)
    with pytest.raises(ObservationError):
        map_event(index, replace(event, source=replace(event.source, clock_domain_id=2)))
    with pytest.raises(CalibrationError):
        build_calibration(view, ())
    with pytest.raises(CalibrationError):
        build_calibration(view, (declaration(), declaration(9)))


def test_fixed_drift_and_between_block_gap() -> None:
    first = calibration_events(step=100)
    second = calibration_events(first=11, step=100, rate=Fraction(101, 100))
    view = reconstruct((*first, *second))
    index = build_calibration(view, (declaration(20),))
    a, b = index.models
    assert [a.a, b.a] == [Fraction(1), Fraction(101, 100)]
    drift = estimate_drift(a, b)
    assert drift.estimate_ppm == Fraction(10000) and drift.resolved
    assert index.map_raw(declaration().sampler.run_id, 2, 1050).status == MappingStatus.OUTSIDE_SUPPORT


def test_interblock_jump_requires_new_epoch_and_all_later_blocks_stay_unavailable() -> None:
    first = calibration_events()
    later = tuple(
        replace(
            sample,
            record=sample.record.model_copy(update={"data4": sample.record.data4 + block * 10}),
        )
        for block in (1, 2)
        for sample in calibration_events(offset=100 + block * 1000, event_sequence_base=block * 10)
    )
    index = build_calibration(reconstruct((*first, *later)), (declaration(30),))
    assert [model.status for model in index.models] == [
        CalibrationStatus.VALID,
        CalibrationStatus.CLOCK_JUMP,
        CalibrationStatus.CLOCK_JUMP,
    ]


def test_missing_declared_blocks_unknown_range_and_zero_retained_samples() -> None:
    view = reconstruct(calibration_events())
    index = build_calibration(view, (declaration(20),))
    assert index.models[1].status == CalibrationStatus.SAMPLING_GAP
    empty = replace(view, calibration_samples=())
    assert build_calibration(empty, (declaration(),)).models[0].status == CalibrationStatus.SAMPLING_GAP
    unknown = declaration().model_copy(update={"declared_attempt_range": None})
    assert build_calibration(view, (unknown,)).models[0].status == CalibrationStatus.ATTEMPT_RANGE_UNKNOWN


def test_unresolved_rate_difference_keeps_interval_containing_zero() -> None:
    index = build_calibration(reconstruct(calibration_events(width=10)), (declaration(),))
    model = index.models[0]
    drift = estimate_drift(model, model)
    assert drift.lower_ppm == -Fraction(2, 9) * 10**6
    assert drift.upper_ppm == Fraction(2, 9) * 10**6
    assert drift.resolved is False


def test_two_gpu_uncertainty_does_not_change_observed_causality() -> None:
    original = transport_results()
    edges = reconstruct(original).edges
    view = reconstruct(
        (
            *original,
            *calibration_events(width=10, event_sequence_base=1000),
            *calibration_events(width=10, host_producer=4, device_clock_domain_id=4, event_sequence_base=1000),
        )
    )
    second = SamplerDeclaration(
        sampler=Sampler(run_id=RUN_ID, host_producer=4, device_clock_domain_id=4, raw_epoch=1),
        declared_attempt_range=(1, 10),
    )
    index = build_calibration(view, (declaration(), second))
    duration = estimate_duration(index.map_raw(RUN_ID, 2, 55), index.map_raw(RUN_ID, 4, 60))
    assert (duration.estimate_ns, duration.lower_ns, duration.upper_ns, duration.ordering) == (
        5,
        -5,
        15,
        "indeterminate",
    )
    assert view.edges == edges and edges
    assert index.map_raw(RUN_ID, 3, 55).status == MappingStatus.UNCALIBRATED


def test_new_registered_epoch_reuses_attempt_numbers_without_cross_epoch_fit() -> None:
    first = calibration_events()
    document = metadata(1)
    domain = next(domain for domain in document.clock_domains if domain.id == 2)
    epoch = domain.model_copy(update={"id": 6, "raw_epoch": 2})
    document = document.model_copy(update={"revision": 2, "clock_domains": [*document.clock_domains, epoch]})
    second = calibration_events(offset=1000, device_clock_domain_id=6, event_sequence_base=100, document=document)
    second_declaration = SamplerDeclaration(
        sampler=Sampler(run_id=declaration().sampler.run_id, host_producer=1, device_clock_domain_id=6, raw_epoch=2),
        declared_attempt_range=(1, 10),
    )
    view = reconstruct((*first, *second))
    index = build_calibration(view, (declaration(), second_declaration))
    assert [model.b for model in index.models] == [Fraction(100), Fraction(1000)]
    assert [model.block.sampler.raw_epoch for model in index.models] == [1, 2]
    assert index.map_raw(declaration().sampler.run_id, 6, 55).estimate_ns == 1055


def test_cross_run_and_cross_host_duration_or_drift_refuse_subtraction() -> None:
    view = reconstruct(calibration_events())
    index = build_calibration(view, (declaration(),))
    mapped = index.map_raw(declaration().sampler.run_id, 2, 55)
    for other in (
        mapped.model_copy(update={"run_id": "other-run"}),
        mapped.model_copy(update={"host_creation_id": "other-host"}),
    ):
        with pytest.raises(ObservationError):
            estimate_duration(mapped, other)
    model = index.models[0]
    other_model = model.model_copy(update={"block": model.block.model_copy(update={"host_creation_id": "other-host"})})
    with pytest.raises(ObservationError):
        estimate_drift(model, other_model)
