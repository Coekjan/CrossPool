"""Fixed numerical vectors are independent of the implementation under test."""

from dataclasses import replace
from fractions import Fraction
from math import ceil, floor

import pytest
from pydantic import ValidationError
from tests.support.observability import RUN_ID, calibration_events

from xpool.observability.calibration import (
    CalibrationError,
    CalibrationModel,
    CalibrationStatus,
    ClockAssumption,
    DriftEstimate,
    DurationEstimate,
    DurationUnavailableReason,
    MappedTime,
    MappingStatus,
    MappingUnavailableReason,
    ModelId,
    SampleBlock,
    Sampler,
    calibrate,
    estimate_drift,
    estimate_duration,
    map_time,
)
from xpool.observability.errors import ErrorCode
from xpool.observability.models import PairedClockSample
from xpool.observability.wire import SampleFailureCode


def block_for(*, step: int = 10, rate: Fraction = Fraction(1), offset: int = 100, width: int = 0) -> SampleBlock:
    samples = tuple(
        PairedClockSample(
            event.source,
            event.record.data4,
            2,
            1,
            event.record.data0,
            event.record.data1,
            event.record.data2,
            "succeeded",
            None,
        )
        for event in calibration_events(step=step, rate=rate, offset=offset, width=width)
    )
    return SampleBlock(
        sampler=Sampler(run_id=RUN_ID, host_producer=1, device_clock_domain_id=2, raw_epoch=1),
        host_creation_id="test-host",
        block_index=0,
        declared_attempt_range=(1, 10),
        samples=samples,
    )


@pytest.mark.parametrize(
    ("rate", "offset", "width", "expected"),
    [(1, 100, 0, (155, 155, 155)), (2, 50, 0, (160, 160, 160)), (1, 100, 10, (160, 155, 165))],
)
def test_fixed_block_and_mapping_vectors(rate: int, offset: int, width: int, expected: tuple[int, int, int]) -> None:
    model = calibrate(block_for(rate=Fraction(rate), offset=offset, width=width))
    assert (model.status, model.a, model.b, model.valid_G) == (
        CalibrationStatus.VALID,
        rate,
        offset + Fraction(width, 2),
        (10, 100),
    )
    mapped = map_time(model, 55)
    assert (mapped.estimate_ns, mapped.lower_ns, mapped.upper_ns) == expected


@pytest.mark.parametrize(
    ("index", "changes", "status"),
    [
        (3, {"host_before_ns": 141, "host_after_ns": 141}, CalibrationStatus.VALIDATION_FAILED),
        (4, {"host_before_ns": 250, "host_after_ns": 250}, CalibrationStatus.MODEL_CONFLICT),
        (6, {"device_time_ns": 1}, CalibrationStatus.CLOCK_JUMP),
        (
            5,
            {
                "device_time_ns": None,
                "host_after_ns": None,
                "outcome": "failed",
                "failure_code": SampleFailureCode.TIMED_OUT,
            },
            CalibrationStatus.SAMPLE_FAILED,
        ),
    ],
)
def test_single_attempt_can_invalidate_fit(index: int, changes: dict[str, object], status: CalibrationStatus) -> None:
    block = block_for()
    samples = list(block.samples)
    samples[index] = replace(samples[index], **changes)
    model = calibrate(block.model_copy(update={"samples": tuple(samples)}))
    assert model.status == status
    assert model.a is model.b is model.valid_G is None
    mapped = map_time(model, 55)
    assert mapped.estimate_exact is mapped.lower_exact is mapped.upper_exact is None


def test_block_coverage_span_and_slope() -> None:
    block = block_for()
    assert calibrate(block.model_copy(update={"samples": block.samples[:-1]})).status == CalibrationStatus.SAMPLING_GAP
    partial = block.model_copy(update={"samples": block.samples[:6], "declared_attempt_range": (1, 6)})
    assert calibrate(partial).status == CalibrationStatus.INCOMPLETE_BLOCK
    repeated = tuple(replace(sample, device_time_ns=10) for sample in block.samples)
    assert calibrate(block.model_copy(update={"samples": repeated})).status == CalibrationStatus.INSUFFICIENT_SPAN
    for rate in (0, -1):
        assert calibrate(block_for(rate=Fraction(rate), offset=1000)).status == CalibrationStatus.MODEL_CONFLICT


def test_duplicate_and_invalid_samples() -> None:
    block = block_for()
    first = block.samples[0]
    duplicate = block.model_copy(update={"samples": (*block.samples, first)})
    assert calibrate(duplicate).duplicate_sample_count == 1
    for samples, code in (
        ((*block.samples, replace(first, host_after_ns=111)), ErrorCode.SAMPLE_CONFLICT),
        ((replace(first, host_after_ns=109), *block.samples[1:]), ErrorCode.INVALID_SAMPLE),
    ):
        with pytest.raises(CalibrationError) as caught:
            calibrate(block.model_copy(update={"samples": samples}))
        assert caught.value.code == code
        assert caught.value.attempt_sequence == 1
        assert first.source in caught.value.sources


@pytest.mark.parametrize(
    ("width", "start", "end", "expected"),
    [
        (20, 50, 55, (5, -15, 25, "indeterminate")),
        (0, 60, 50, (-10, -10, -10, "before")),
    ],
)
def test_fixed_duration_vectors(width: int, start: int, end: int, expected: tuple[int, int, int, str]) -> None:
    model = calibrate(block_for(width=width))
    result = estimate_duration(map_time(model, start), map_time(model, end))
    assert (result.estimate_ns, result.lower_ns, result.upper_ns, result.ordering) == expected


def test_validation_never_changes_fit_or_repairs_failed_block() -> None:
    block = block_for(width=10)
    original = calibrate(block)
    widened = tuple(
        replace(s, host_before_ns=0, host_after_ns=10000) if s.attempt_sequence in (4, 9) else s for s in block.samples
    )
    result = calibrate(block.model_copy(update={"samples": widened}))
    assert (result.vertices, result.a, result.b) == (original.vertices, original.a, original.b)
    changed = tuple(
        replace(s, host_before_ns=9999, host_after_ns=10000) if s.attempt_sequence == 4 else s for s in block.samples
    )
    failed = calibrate(block.model_copy(update={"samples": changed}))
    assert failed.status == CalibrationStatus.VALIDATION_FAILED
    assert failed.validation_pass == (False, True)


def test_unknown_range_does_not_infer_completeness_from_samples() -> None:
    block = block_for()
    assert calibrate(block.model_copy(update={"declared_attempt_range": None})).status == (
        CalibrationStatus.ATTEMPT_RANGE_UNKNOWN
    )


@pytest.mark.parametrize("block_index", [0, 1, 7])
def test_fixed_fitting_and_validation_positions_across_blocks(block_index: int) -> None:
    block = block_for()
    offset = block_index * 10
    samples = tuple(replace(sample, attempt_sequence=sample.attempt_sequence + offset) for sample in block.samples)
    result = calibrate(
        block.model_copy(
            update={
                "block_index": block_index,
                "declared_attempt_range": (offset + 1, offset + 10),
                "samples": samples,
            }
        )
    )

    assert result.status == CalibrationStatus.VALID
    assert result.model_id.block_index == block_index
    assert result.fit_sequences == tuple(offset + position for position in (1, 2, 3, 5, 6, 7, 8, 10))
    assert result.validation_sequences == (offset + 4, offset + 9)
    assert result.validation_pass == (True, True)
    assert result.a == Fraction(1)


def test_unordered_samples_and_multiple_failure_reasons() -> None:
    block = block_for()
    assert calibrate(block.model_copy(update={"samples": tuple(reversed(block.samples))})).a == Fraction(1)
    samples = tuple(
        replace(s, device_time_ns=None, host_after_ns=None, outcome="failed", failure_code=SampleFailureCode.TIMED_OUT)
        if s.attempt_sequence == 2
        else s
        for s in block.samples[1:]
    )
    result = calibrate(block.model_copy(update={"samples": samples, "clock_jump": True}))
    assert result.reasons[:3] == (
        CalibrationStatus.SAMPLING_GAP,
        CalibrationStatus.SAMPLE_FAILED,
        CalibrationStatus.CLOCK_JUMP,
    )


def test_validation_outside_support_is_not_repaired_by_expanding_support() -> None:
    block = block_for()
    samples = tuple(
        replace(s, device_time_ns=101, host_before_ns=201, host_after_ns=201) if s.attempt_sequence == 9 else s
        for s in block.samples
    )
    # Position 10 follows it in raw time, so isolate support behavior from a jump.
    samples = tuple(
        replace(s, device_time_ns=102, host_before_ns=202, host_after_ns=202) if s.attempt_sequence == 10 else s
        for s in samples
    )
    # Put the first held-out value below fitting support while preserving raw order
    # checks as an independent diagnostic; support failure must still be recorded.
    samples = tuple(
        replace(s, device_time_ns=0, host_before_ns=100, host_after_ns=100) if s.attempt_sequence == 4 else s
        for s in samples
    )
    result = calibrate(block.model_copy(update={"samples": samples}))
    assert CalibrationStatus.VALIDATION_OUTSIDE_SUPPORT in result.reasons
    assert result.valid_G is None


def test_outward_rounding_happens_after_exact_subtraction() -> None:
    model = calibrate(block_for(step=2, rate=Fraction(1, 2)))
    start, end = map_time(model, 3), map_time(model, 5)
    assert (start.estimate_ns, end.estimate_ns) == (102, 102)
    duration = estimate_duration(start, end)
    assert (duration.estimate_ns, duration.lower_ns, duration.upper_ns) == (1, 1, 1)


@pytest.mark.parametrize("value", [-1, 2**64, True])
def test_raw_sample_integer_bounds_fail_with_source_context(value: int) -> None:
    block = block_for()
    sample = replace(block.samples[0], host_before_ns=value)
    with pytest.raises(CalibrationError) as caught:
        calibrate(block.model_copy(update={"samples": (sample, *block.samples[1:])}))
    assert caught.value.code == ErrorCode.INVALID_SAMPLE
    assert caught.value.sampler == block.sampler
    assert caught.value.sources == (sample.source,)


def test_integer_subclasses_and_uint64_endpoints_preserve_exact_calibration() -> None:
    class Integer(int):
        pass

    block = block_for()
    offset = 2**64 - 1 - max(sample.host_before_ns for sample in block.samples)
    samples = tuple(
        replace(
            sample,
            host_before_ns=Integer(sample.host_before_ns + offset),
            host_after_ns=Integer(sample.host_before_ns + offset),
        )
        for sample in block.samples
    )
    model = calibrate(block.model_copy(update={"samples": samples}))
    assert model.status == CalibrationStatus.VALID
    assert map_time(model, 100).estimate_ns == 2**64 - 1
    assert model.b == 100 + offset


@pytest.mark.parametrize("value", [-1, 2**64, True])
def test_block_model_and_mapping_reject_invalid_fixed_width_fields(value: int) -> None:
    block = block_for()
    with pytest.raises(ValidationError):
        SampleBlock.model_validate({**block.model_dump(), "block_index": value})
    with pytest.raises(ValidationError):
        ModelId(sampler=block.sampler.identity, block_index=value)
    mapped = map_time(calibrate(block), 55)
    model = calibrate(block)
    for field in ("G0", "h", "duplicate_sample_count"):
        with pytest.raises(ValidationError):
            CalibrationModel.model_validate({**model.model_dump(), field: value})
    for field in ("clock_domain_id", "raw_epoch", "raw_time_ns"):
        with pytest.raises(ValidationError):
            MappedTime.model_validate({**mapped.model_dump(), field: value})


def test_model_versions_and_closed_mapping_values_validate_json() -> None:
    model = calibrate(block_for())
    with pytest.raises(ValidationError):
        CalibrationModel.model_validate({**model.model_dump(), "algorithm_version": 99})
    mapped = map_time(model, 55)
    assert mapped.assumption == ClockAssumption.SEGMENT_AFFINE_BRACKETING
    assert MappedTime.model_validate(mapped.model_dump()) == mapped
    for field, value in (("assumption", "unknown"), ("reasons", ("unknown",))):
        with pytest.raises(ValidationError):
            MappedTime.model_validate({**mapped.model_dump(), field: value})
    outside = map_time(model, 0)
    assert outside.reasons == (MappingUnavailableReason.OUTSIDE_SUPPORT,)
    assert outside.model_dump(mode="json")["reasons"] == ["outside_support"]
    assert MappedTime.model_validate_json(outside.model_dump_json()) == outside
    duration = estimate_duration(mapped, outside)
    assert duration.reasons == (DurationUnavailableReason.UNAVAILABLE_ENDPOINT,)
    assert duration.model_dump(mode="json")["reasons"] == ["unavailable_endpoint"]
    assert DurationEstimate.model_validate(duration.model_dump()) == duration
    with pytest.raises(ValidationError):
        DurationEstimate.model_validate({**duration.model_dump(), "reasons": ("unknown",)})


def test_exact_mapping_serialization_retains_arbitrary_rational_precision() -> None:
    exact = Fraction(2**160 + 1, 3)
    mapped = MappedTime(
        run_id="test-run",
        host_creation_id="test-host",
        clock_domain_id=1,
        raw_time_ns=0,
        status=MappingStatus.MAPPED,
        estimate_exact=exact,
        lower_exact=exact,
        upper_exact=exact,
        estimate_ns=round(exact),
        lower_ns=floor(exact),
        upper_ns=ceil(exact),
    )
    assert mapped.model_dump(mode="json")["estimate_exact"] == {
        "numerator": str(exact.numerator),
        "denominator": "3",
    }


@pytest.mark.parametrize("width", [0, 10])
def test_calibration_results_round_trip_json(width: int) -> None:
    model = calibrate(block_for(width=width))
    assert CalibrationModel.model_validate_json(model.model_dump_json()) == model
    mapped = map_time(model, 55)
    assert MappedTime.model_validate_json(mapped.model_dump_json()) == mapped
    duration = estimate_duration(mapped, mapped)
    assert DurationEstimate.model_validate_json(duration.model_dump_json()) == duration
    drift = estimate_drift(model, model)
    assert DriftEstimate.model_validate_json(drift.model_dump_json()) == drift
