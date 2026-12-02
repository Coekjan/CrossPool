import json
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import Trace, TrackEvent
from tests.support.observability import RUN_ID, calibration_events, presence, transport_results
from tests.support.observability import event as make_event
from tests.support.trace import anomaly, checkpoint, publish_inputs, transport_pair

from xpool.observability import (
    Sampler,
    SamplerDeclaration,
    build_calibration,
    reconstruct,
)
from xpool.observability.trace import TraceError, TraceErrorCode, export_traces, load_inputs, verify_processor, versions
from xpool.observability.trace.export import Timeline, TimelineKind, family
from xpool.observability.trace.inputs import confined, prepare_output
from xpool.observability.trace.models import TraceBundle
from xpool.observability.trace.query import read_bundle
from xpool.observability.trace.tools import setup_processor
from xpool.observability.wire import (
    CalibrationEventKind,
    EventKind,
    EventRole,
    FabricEventKind,
    GraphEventKind,
    PresenceBit,
    ResultCode,
    RoutingEventKind,
    TransportEventKind,
)


def test_qualified_perfetto_version_matches_dependency_pin() -> None:
    project = Path(__file__).resolve().parents[4] / "pyproject.toml"
    with project.open("rb") as stream:
        dependencies = tomllib.load(stream)["project"]["dependencies"]
    assert f"perfetto=={versions.perfetto_version}" in dependencies


@pytest.mark.parametrize("retained", ["opening", "terminal", "both"])
def test_anomaly_export_preserves_raw_boundaries_and_quality(tmp_path: Path, retained: str) -> None:
    start = anomaly()
    end = replace(
        start,
        source=replace(start.source, identity=replace(start.source.identity, event_sequence=2)),
        record=start.record.model_copy(
            update={
                "event_sequence": 2,
                "data0": TransportEventKind.RESULT_PUBLISHED,
                "raw_time_ns": 200,
                "presence": start.record.presence | (1 << PresenceBit.RESULT_CODE),
                "result_code": ResultCode.SHUTDOWN,
            }
        ),
    )
    events = {"opening": (start,), "terminal": (end,), "both": (start, end)}[retained]
    view = reconstruct(events)
    output = tmp_path / "bundle"
    bundle = export_traces(view, build_calibration(view, ()), output)
    quality = json.loads((output / "quality.json").read_text())
    assert quality["anomalous_operation_count_lower_bound"] == 1
    assert quality["anomalous_operation_count_exact"] is False
    for member in bundle.traces:
        trace = Trace.FromString((output / member.path).read_bytes())
        payloads = [
            (packet.track_event.name, json.loads(annotation.string_value))
            for packet in trace.packet
            for annotation in packet.track_event.debug_annotations
            if annotation.name == "payload"
        ]
        anomalies = [payload["record"] for name, payload in payloads if name == "TRANSPORT_ANOMALY"]
        assert anomalies == [event.record.model_dump(mode="json") for event in events]
        summary = next(payload for name, payload in payloads if name == "xpool.quality_summary")
        assert summary["anomalous_operation_count_lower_bound"] == 1
        assert summary["anomalous_operation_count_exact"] is False
        intervals = [packet.track_event for packet in trace.packet if packet.track_event.name == "xpool.interval"]
        if retained != "both":
            assert all(event.type == TrackEvent.TYPE_INSTANT for event in intervals)


@pytest.mark.parametrize(
    "vector_id",
    ["anomaly_output_requirement", "anomaly_dp_row_layout", "anomaly_combined", "anomaly_shutdown_zero_time"],
)
def test_anomaly_wire_facts_survive_trace_export(tmp_path: Path, vector_id: str) -> None:
    event = anomaly(vector_id)
    view = reconstruct((event,))
    output = tmp_path / "bundle"
    bundle = export_traces(view, build_calibration(view, ()), output)
    for member in bundle.traces:
        trace = Trace.FromString((output / member.path).read_bytes())
        (packet,) = (packet for packet in trace.packet if packet.track_event.name == "TRANSPORT_ANOMALY")
        payload = json.loads(
            next(item.string_value for item in packet.track_event.debug_annotations if item.name == "payload")
        )
        assert payload["record"] == event.record.model_dump(mode="json")
        assert packet.timestamp + member.origin_ns == event.record.raw_time_ns


@pytest.mark.parametrize("with_events", [False, True])
def test_metadata_only_run_keeps_its_evidence_in_mixed_inventory(tmp_path: Path, with_events: bool) -> None:
    events = transport_pair() if with_events else ()
    document = transport_pair()[0].metadata.model_copy(update={"run_id": "22222222-2222-4222-8222-222222222222"})
    quality_checkpoint = checkpoint(document.run_id)
    view = reconstruct(events, metadata=(document,), checkpoints=(quality_checkpoint,))
    output = tmp_path / "bundle"
    bundle = export_traces(view, build_calibration(view, ()), output)
    (member,) = (member for member in bundle.traces if member.run_id == document.run_id)
    assert member.kind == "raw" and member.reference == "metadata"
    trace = Trace.FromString((output / member.path).read_bytes())
    payloads = [
        json.loads(annotation.string_value)
        for packet in trace.packet
        for annotation in packet.track_event.debug_annotations
        if annotation.name == "payload"
    ]
    assert document.model_dump(mode="json") in payloads
    assert quality_checkpoint.model_dump(mode="json") in payloads
    assert any(payload.get("contract_version") == 8 and "samplers" in payload for payload in payloads)


@pytest.mark.parametrize("field", ["perfetto_version", "processor_version"])
def test_bundle_rejects_unqualified_tool_version(tmp_path: Path, field: str) -> None:
    bundle = TraceBundle(traces=()).model_copy(update={field: "unqualified"})
    (tmp_path / "bundle.json").write_text(bundle.model_dump_json())
    with pytest.raises(TraceError) as error:
        read_bundle(tmp_path)
    assert error.value.code == TraceErrorCode.TOOL_VERSION


@pytest.mark.parametrize("name", ["../outside", "/etc/passwd", "nested/../../outside"])
def test_inventory_confinement(tmp_path: Path, name: str) -> None:
    with pytest.raises(TraceError) as error:
        confined(tmp_path, name)
    assert error.value.code == TraceErrorCode.INPUT


def test_inventory_rejects_symlink_escape(tmp_path: Path) -> None:
    (tmp_path / "link").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(TraceError):
        confined(tmp_path, "link/escape")


@pytest.mark.parametrize("relation", ["same", "inside", "ancestor", "existing"])
def test_output_never_overlaps_or_reuses_input(tmp_path: Path, relation: str) -> None:
    root = tmp_path / "raw"
    root.mkdir()
    output = {"same": root, "inside": root / "derived", "ancestor": tmp_path, "existing": tmp_path / "existing"}[
        relation
    ]
    if relation == "existing":
        output.mkdir()
    with pytest.raises(TraceError) as error:
        prepare_output(output, (root,))
    assert error.value.code == TraceErrorCode.OUTPUT


def test_explicit_inventory_paths_preserve_raw_files(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    manifest = publish_inputs(root, transport_pair())
    before = {path: path.read_bytes() for path in root.iterdir()}
    view, index, input_paths = load_inputs(root, manifest)
    output = tmp_path / "derived"
    bundle = export_traces(view, index, output, protected=(root,), inputs=input_paths)
    assert read_bundle(output) == bundle
    assert before == {path: path.read_bytes() for path in root.iterdir()}
    assert set(input_paths) == {str(path) for path in before}
    assert (output / "quality.json").is_file()
    assert (output / "calibration.json").is_file()


def test_manifest_rejects_unknown_fields(tmp_path: Path) -> None:
    manifest = tmp_path / "inputs.json"
    manifest.write_text('{"chunks":[],"metadata":[],"guess_complete":true}')
    with pytest.raises(TraceError) as error:
        load_inputs(tmp_path, manifest)
    assert error.value.__cause__ is not None


def test_missing_processor_is_explicit_without_downloading(tmp_path: Path) -> None:
    with pytest.raises(TraceError) as error:
        verify_processor(tmp_path / "absent")
    assert error.value.code == TraceErrorCode.DEPENDENCY_MISSING
    assert list(tmp_path.iterdir()) == []


def test_wrong_processor_build_is_rejected(tmp_path: Path) -> None:
    binary = tmp_path / "processor"
    binary.write_bytes(b"different build")
    binary.chmod(0o755)
    with pytest.raises(TraceError) as error:
        verify_processor(binary)
    assert error.value.code == TraceErrorCode.TOOL_VERSION


def test_setup_checks_download_before_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    @contextmanager
    def bad_download(method: str, url: str, **kwargs: object) -> Iterator[httpx.Response]:
        yield httpx.Response(200, content=b"wrong processor", request=httpx.Request(method, url))

    monkeypatch.setattr("xpool.observability.trace.tools.httpx.stream", bad_download)
    with pytest.raises(TraceError) as error:
        setup_processor(tmp_path)
    assert error.value.code == TraceErrorCode.TOOL_VERSION
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "case", ["missing_opening", "missing_result", "execution_never_returns", "execution_returns_failure"]
)
def test_partial_intervals_do_not_become_successful_slices(tmp_path: Path, case: str) -> None:
    first, last = transport_pair()
    events = {
        "missing_opening": (last,),
        "missing_result": (first,),
        "execution_never_returns": (transport_results()[0],),
        "execution_returns_failure": (first, transport_results()[-1]),
    }[case]
    view = reconstruct(events)
    bundle = export_traces(view, build_calibration(view, ()), tmp_path / "out")
    partial = set()
    for interval in view.intervals:
        if interval.status != "complete":
            partial.add((interval.observation.entity.kind, interval.name))
    assert partial
    for member in bundle.traces:
        trace = Trace.FromString((tmp_path / "out" / member.path).read_bytes())
        for packet in trace.packet:
            event = packet.track_event
            if event.name != "xpool.interval":
                continue
            payload = json.loads(next(item.string_value for item in event.debug_annotations if item.name == "payload"))
            if payload["status"] != "complete":
                assert event.type == TrackEvent.TYPE_INSTANT


def test_unmapped_device_domains_have_no_clock_snapshots(tmp_path: Path) -> None:
    host_event = make_event(
        GraphEventKind.GRAPH_CAPTURE_BEGIN,
        producer=1,
        presence=presence(PresenceBit.GRAPH_TEMPLATE),
        graph_owner=1,
        graph_template=1,
        role=EventRole.INSTANCE,
        data0=1,
        data1=1,
    )
    view = reconstruct((*transport_pair(), host_event))
    bundle = export_traces(view, build_calibration(view, ()), tmp_path / "out")
    for member in bundle.traces:
        trace = Trace.FromString((tmp_path / "out" / member.path).read_bytes())
        assert not any(packet.HasField("clock_snapshot") for packet in trace.packet)
    assert len([entry for entry in bundle.traces if entry.kind == "raw"]) > 1


def test_missing_bundle_member_fails_before_query(tmp_path: Path) -> None:
    view = reconstruct(transport_pair())
    output = tmp_path / "out"
    bundle = export_traces(view, build_calibration(view, ()), output)
    (output / bundle.traces[0].path).unlink()
    with pytest.raises(TraceError) as error:
        read_bundle(output)
    assert error.value.code == TraceErrorCode.INPUT


def test_failed_export_has_no_completion_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "out"
    original = Path.write_bytes

    def fail_trace(path: Path, data: bytes) -> int:
        if path.parent == output:
            raise OSError("simulated storage failure")
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", fail_trace)
    view = reconstruct(transport_pair())
    with pytest.raises(TraceError) as error:
        export_traces(view, build_calibration(view, ()), output)
    assert error.value.code == TraceErrorCode.EXPORT
    assert isinstance(error.value.__cause__, OSError)
    assert not (output / "bundle.json").exists()


def test_timestamp_proximity_never_creates_flows(tmp_path: Path) -> None:
    events = tuple(
        replace(item, record=item.record.model_copy(update={"raw_time_ns": 100})) for item in transport_pair()
    )
    view = replace(reconstruct(events), edges=())
    bundle = export_traces(view, build_calibration(view, ()), tmp_path / "out")
    for member in bundle.traces:
        trace = Trace.FromString((tmp_path / "out" / member.path).read_bytes())
        assert all(
            not packet.track_event.flow_ids and not packet.track_event.terminating_flow_ids for packet in trace.packet
        )


def test_overlapping_intervals_use_reusable_tracks(tmp_path: Path) -> None:
    view = reconstruct(transport_pair())
    interval = next(
        item for item in view.intervals if item.status == "complete" and item.begin is not None and item.end is not None
    )
    # Two identities overlap at the same semantic site, requiring independent
    # slots rather than a fabricated parent/child relationship.
    assert interval.begin is not None
    second_identity = replace(interval.observation.entity, components=(*interval.observation.entity.components, 99))
    second = replace(interval, observation=replace(interval.observation, entity=second_identity))
    view = replace(view, intervals=(interval, second))
    output = tmp_path / "out"
    bundle = export_traces(view, build_calibration(view, ()), output)
    raw = next(
        member
        for member in bundle.traces
        if member.kind == "raw" and member.reference == str(interval.begin.record.clock_domain_id)
    )
    trace = Trace.FromString((output / raw.path).read_bytes())
    starts = [packet.track_event for packet in trace.packet if packet.track_event.type == TrackEvent.TYPE_SLICE_BEGIN]
    assert len(starts) == 2
    assert len({event.track_uuid for event in starts}) == 2


@pytest.mark.parametrize("kind", tuple(TimelineKind))
def test_zero_length_slice_closes_before_reusing_track(kind: TimelineKind) -> None:
    timeline = Timeline("run", kind, "domain", {}, 7)
    first = timeline.add(10, "slot", "first", None, evidence_id="first", category="graph")
    first.type = TrackEvent.TYPE_SLICE_BEGIN
    closing = TrackEvent(type=TrackEvent.TYPE_SLICE_END, track_uuid=first.track_uuid)
    timeline.packets.append((10, 1, len(timeline.packets), closing))
    second = timeline.add(10, "slot", "second", None, evidence_id="second", category="graph")
    second.type = TrackEvent.TYPE_SLICE_BEGIN
    trace = Trace.FromString(timeline.serialize())
    packets = [packet for packet in trace.packet if packet.HasField("track_event")]
    assert [packet.timestamp for packet in packets] == [3, 3, 3]
    assert len({packet.track_event.track_uuid for packet in packets}) == 1
    assert [packet.track_event.type for packet in trace.packet if packet.HasField("track_event")] == [
        TrackEvent.TYPE_SLICE_BEGIN,
        TrackEvent.TYPE_SLICE_END,
        TrackEvent.TYPE_SLICE_BEGIN,
    ]


def test_uint64_producer_identity_does_not_overflow_perfetto_sequence(tmp_path: Path) -> None:
    original = next(event for event in transport_pair() if event.source.identity.producer == 3)
    original = replace(original, record=original.record.model_copy(update={"raw_time_ns": 55}))
    producer_id = 2**40
    events = []
    for event in (*calibration_events(), original):
        document = event.metadata
        document = document.model_copy(
            update={
                "producer_id": producer_id if document.producer_id == 3 else document.producer_id,
                "producers": [
                    producer.model_copy(update={"id": producer_id}) if producer.id == 3 else producer
                    for producer in document.producers
                ],
                "endpoints": [
                    endpoint.model_copy(
                        update={
                            "sites": [
                                site.model_copy(update={"producer": producer_id}) if site.producer == 3 else site
                                for site in endpoint.sites
                            ]
                        }
                    )
                    for endpoint in document.endpoints
                ],
            }
        )
        source = event.source
        if source.identity.producer == 3:
            source = replace(source, identity=replace(source.identity, producer=producer_id))
        events.append(replace(event, source=source, metadata=document))
    view = reconstruct(events)
    index = build_calibration(
        view,
        (
            SamplerDeclaration(
                sampler=Sampler(run_id=RUN_ID, host_producer=1, device_clock_domain_id=2, raw_epoch=1),
                declared_attempt_range=(1, 10),
            ),
        ),
    )
    output = tmp_path / "out"
    bundle = export_traces(view, index, output)
    member = next(member for member in bundle.traces if member.kind == "unified")
    trace = Trace.FromString((output / member.path).read_bytes())
    snapshots = [packet for packet in trace.packet if packet.HasField("clock_snapshot")]
    assert snapshots and all(packet.trusted_packet_sequence_id < 2**32 for packet in snapshots)


@pytest.mark.parametrize(
    "kind,expected",
    [
        *((kind, "transport") for kind in TransportEventKind),
        *((kind, "fabric") for kind in FabricEventKind),
        *((kind, "graph") for kind in GraphEventKind),
        *((kind, "routing") for kind in RoutingEventKind),
        *((kind, "calibration") for kind in CalibrationEventKind),
    ],
)
def test_trace_category_follows_concrete_event_family(kind: EventKind, expected: str) -> None:
    # Category selection depends only on the raw kind, before payload interpretation.
    event = transport_pair()[0]
    event = replace(event, record=event.record.model_copy(update={"kind": int(kind)}))
    assert family(event) == expected


def test_trace_category_rejects_undeclared_kind() -> None:
    event = transport_pair()[0]
    event = replace(event, record=event.record.model_copy(update={"kind": 520}))
    with pytest.raises(ValueError, match="unknown event kind 520"):
        family(event)


def test_export_preserves_success_and_later_shutdown_results(tmp_path: Path) -> None:
    view = reconstruct(transport_results())
    output = tmp_path / "bundle"
    bundle = export_traces(view, build_calibration(view, ()), output)
    results: dict[int, int] = {}
    for member in bundle.traces:
        trace = Trace.FromString((output / member.path).read_bytes())
        for packet in trace.packet:
            for annotation in packet.track_event.debug_annotations:
                if annotation.name != "payload":
                    continue
                payload = json.loads(annotation.string_value)
                if isinstance(payload, dict) and "record" in payload:
                    record = payload["record"]
                    if record["kind"] in (107, 108, 110):
                        results[record["kind"]] = record["result_code"]
    assert results == {107: 0, 108: 0, 110: 1}
    assert all(member.kind == "raw" for member in bundle.traces)
