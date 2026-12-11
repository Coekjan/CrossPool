"""Real pinned Trace Processor acceptance; run xpool trace setup before this suite."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import Trace
from safetensors.numpy import save_file
from tests.support.observability import RUN_ID, calibration_events, event, presence
from tests.support.trace import anomaly, checkpoint, publish_inputs, transport_pair

from xpool.cli.main import main
from xpool.config import XpoolConfig
from xpool.observability import (
    Event,
    Sampler,
    SamplerDeclaration,
    build_calibration,
    reconstruct,
)
from xpool.observability.artifacts import TensorRecord
from xpool.observability.models import Artifact, RoutingAttachment
from xpool.observability.trace import (
    QueryName,
    TraceError,
    TraceErrorCode,
    TraceInputs,
    export_traces,
    load_inputs,
    query_bundle,
    verify_processor,
    write_queries,
)
from xpool.observability.trace.models import AttachmentInput
from xpool.observability.wire import EventRole, FabricEventKind, GraphEventKind, PresenceBit, RoutingEventKind


def trace_events() -> tuple[Event, ...]:
    submission = event(
        FabricEventKind.SUBMISSION_PUBLISHED,
        producer=2,
        sequence=1,
        time=150,
        presence=presence(
            PresenceBit.GENERATION,
            PresenceBit.INVOCATION,
            PresenceBit.REQUEST_FACTS,
            PresenceBit.INVOCATION_FACTS,
            PresenceBit.DP_RANK_PAYLOAD_ROWS,
            PresenceBit.PE,
        ),
        generation=1,
        invocation_sequence=1,
        payload_rows=2,
        dp_rank_payload_rows=2,
        forward_mode=2,
        output_requirement=1,
        role=EventRole.ATNAGENT,
    )
    enqueued = event(
        FabricEventKind.ENQUEUED,
        producer=5,
        sequence=1,
        time=155,
        presence=presence(
            PresenceBit.GENERATION,
            PresenceBit.INVOCATION,
            PresenceBit.INVOCATION_FACTS,
            PresenceBit.READY_TICKET,
            PresenceBit.PE,
        ),
        generation=1,
        invocation_sequence=1,
        payload_rows=2,
        ready_ticket=7,
        output_requirement=1,
        role=EventRole.COORDINATOR,
        pe=1,
    )
    leased = event(
        FabricEventKind.SCHEDULED,
        producer=5,
        sequence=2,
        time=160,
        presence=presence(
            PresenceBit.GENERATION,
            PresenceBit.INVOCATION,
            PresenceBit.LEASE,
            PresenceBit.INVOCATION_FACTS,
            PresenceBit.READY_TICKET,
            PresenceBit.PE,
        ),
        generation=1,
        invocation_sequence=1,
        lease_sequence=1,
        payload_rows=2,
        ready_ticket=7,
        output_requirement=1,
        role=EventRole.COORDINATOR,
        pe=1,
    )
    graph = event(
        GraphEventKind.GRAPH_CAPTURE_BEGIN,
        producer=1,
        sequence=20,
        time=10,
        presence=presence(PresenceBit.GRAPH_TEMPLATE),
        graph_owner=1,
        graph_template=1,
        role=EventRole.INSTANCE,
        data0=1,
        data1=1,
    )
    return (*transport_pair(), submission, enqueued, leased, graph)


def routing_event(*, published: bool) -> Event:
    return event(
        RoutingEventKind.ROUTING_PUBLISHED,
        producer=5,
        sequence=10,
        time=215,
        presence=presence(
            PresenceBit.GENERATION,
            PresenceBit.INVOCATION,
            PresenceBit.LEASE,
            PresenceBit.ATTACHMENT,
            PresenceBit.INVOCATION_FACTS,
            PresenceBit.PE,
        ),
        generation=1,
        invocation_sequence=1,
        lease_sequence=1,
        attachment_owner=5,
        attachment_sequence=1,
        payload_rows=2,
        output_requirement=1,
        role=EventRole.FFNAGENT,
        pe=1,
        data0=1 if published else 2,
        data1=2,
        data2=2 if published else 0,
    )


@pytest.fixture(scope="module")
def processor() -> Path:
    path = XpoolConfig.resolve_cache_root()[0] / "perfetto/trace_processor_shell"
    try:
        return verify_processor(path)
    except TraceError as error:
        if error.code == TraceErrorCode.DEPENDENCY_MISSING:
            pytest.skip("run uv run xpool trace setup before Trace Processor integration tests")
        raise


def test_processor_queries_all_families_and_raw_sources(tmp_path: Path, processor: Path) -> None:
    view = reconstruct((*trace_events(), routing_event(published=False)))
    output = tmp_path / "bundle"
    export_traces(view, build_calibration(view, ()), output)
    result = query_bundle(output, processor)
    categories = {row[1] for item in result for row in item.rows}
    assert {"graph", "transport", "fabric", "routing", "lease", "invocation", "quality", "calibration"} <= categories
    identities = [row[0] for item in result if item.query == QueryName.INVOCATION for row in item.rows]
    assert len(identities) == len(set(identities))
    events = [row[2] for item in result for row in item.rows if isinstance(row[2], dict) and "record" in row[2]]
    assert events
    for payload in events:
        assert isinstance(payload, dict)
        assert payload["sources"] and payload["unit"] == "ns"
    routing_rows = [row[2] for item in result if item.query == QueryName.ROUTING for row in item.rows]
    assert any(isinstance(payload, dict) and payload.get("status") == "not_collected" for payload in routing_rows)


@pytest.mark.parametrize("case", ["known_offset", "known_rate", "asymmetric_windows"])
def test_calibration_mapping_matches_processor_axis_and_snapshots(tmp_path: Path, processor: Path, case: str) -> None:
    rate, width = {
        "known_offset": (Fraction(1), 0),
        "known_rate": (Fraction(6, 5), 0),
        "asymmetric_windows": (Fraction(1), 3),
    }[case]
    samples = calibration_events(rate=rate, width=width)
    original = transport_pair()
    device = tuple(
        replace(event, record=event.record.model_copy(update={"raw_time_ns": timestamp}))
        for event, timestamp in zip(original, (55, 65), strict=True)
    )
    view = reconstruct((*samples, *device))
    declaration = SamplerDeclaration(
        sampler=Sampler(run_id=RUN_ID, host_producer=1, device_clock_domain_id=2, raw_epoch=1),
        declared_attempt_range=(1, 10),
        observation_interval=(0, 200),
    )
    index = build_calibration(view, (declaration,))
    output = tmp_path / "bundle"
    bundle = export_traces(view, index, output)
    unified = next(member for member in bundle.traces if member.kind == "unified")
    trace = Trace.FromString((output / unified.path).read_bytes())
    snapshots = [packet.clock_snapshot for packet in trace.packet if packet.HasField("clock_snapshot")]
    assert len(snapshots) == 2
    for snapshot in snapshots:
        raw = next(clock.timestamp for clock in snapshot.clocks if clock.clock_id == 64)
        displayed = next(clock.timestamp for clock in snapshot.clocks if clock.clock_id == 11)
        assert displayed + unified.origin_ns == index.map_raw(RUN_ID, 2, raw).estimate_ns
    results = query_bundle(
        output,
        processor,
        sql=(
            "SELECT ts, payload FROM xpool_evidence WHERE category = 'transport' "
            "AND name != 'xpool.interval' ORDER BY ts"
        ),
    )
    rows = next(item.rows for item in results if item.trace == unified.path)
    assert len(rows) == 2
    for timestamp, payload in rows:
        event = json.loads(str(payload))
        assert isinstance(timestamp, int)
        assert timestamp + unified.origin_ns == event["mapping"]["estimate_ns"]
        assert event["mapping"]["model_id"] is not None
    intervals = query_bundle(output, processor, names=(QueryName.TRANSPORT,))
    payloads = [row[2] for item in intervals for row in item.rows if isinstance(row[2], dict) and "duration" in row[2]]
    assert any(
        isinstance(payload, dict) and payload["duration"]["status"] == "estimated"
        for payload in payloads
        if payload["duration"]
    )


def test_cli_paths_input_preservation_and_offline_queries(
    tmp_path: Path, processor: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("XPOOL_CONFIG", raising=False)
    raw = tmp_path / "raw"
    manifest = publish_inputs(raw, trace_events())
    before = {path: path.read_bytes() for path in raw.iterdir()}
    arguments = ["--input-dir", str(raw), "--manifest", str(manifest)]
    assert main(["trace", "validate", *arguments, "--output-dir", str(tmp_path / "validation")]) == 0
    quality = json.loads((tmp_path / "validation/quality.json").read_text())
    assert quality["anomalous_operation_count_lower_bound"] == 0
    assert quality["anomalous_operation_count_exact"] is False
    bundle = tmp_path / "bundle"
    assert main(["trace", "export", *arguments, "--output-dir", str(bundle)]) == 0
    query = tmp_path / "queries.sql"
    query.write_text("SELECT 9223372036854775807 AS exact_integer, NULL AS missing")
    assert (
        main(
            [
                "trace",
                "query",
                "--input-dir",
                str(bundle),
                "--output-dir",
                str(tmp_path / "result"),
                "--processor",
                str(processor),
                "--sql",
                str(query),
            ]
        )
        == 0
    )
    results = json.loads((tmp_path / "result/query.json").read_text())
    assert all(item["rows"] == [[9223372036854775807, None]] for item in results)
    assert before == {path: path.read_bytes() for path in raw.iterdir()}


def test_user_sql_error_keeps_query_context_and_no_complete_result(tmp_path: Path, processor: Path) -> None:
    view = reconstruct(trace_events())
    output = tmp_path / "bundle"
    export_traces(view, build_calibration(view, ()), output)
    sql = tmp_path / "bad.sql"
    sql.write_text("SELECT * FROM nonexistent_table")
    with pytest.raises(TraceError) as caught:
        write_queries(output, processor, tmp_path / "results", sql_file=sql)
    assert caught.value.code == TraceErrorCode.QUERY
    assert caught.value.query == "sql"
    assert caught.value.__cause__ is not None
    assert not (tmp_path / "results/query.json").exists()


def test_overlapping_slices_are_never_nested(tmp_path: Path, processor: Path) -> None:
    view = reconstruct(trace_events())
    interval = next(item for item in view.intervals if item.status == "complete" and item.begin and item.end)
    second = replace(
        interval,
        observation=replace(interval.observation, entity=replace(interval.observation.entity, components=(999,))),
    )
    view = replace(view, intervals=(interval, second))
    output = tmp_path / "bundle"
    export_traces(view, build_calibration(view, ()), output)
    results = query_bundle(output, processor, sql="SELECT depth, dur FROM slice WHERE name = 'xpool.interval'")
    rows = [row for item in results for row in item.rows]
    assert rows
    for depth, duration in rows:
        assert isinstance(duration, int)
        assert depth == 0 and duration >= 0


def test_unavailable_cross_domain_duration_keeps_identity(tmp_path: Path, processor: Path) -> None:
    view = reconstruct(trace_events())
    output = tmp_path / "bundle"
    export_traces(view, build_calibration(view, ()), output)
    results = query_bundle(output, processor, names=(QueryName.TRANSPORT,))
    relations = [row[2] for item in results for row in item.rows if row[1] == "protocol"]
    assert relations
    for payload in relations:
        assert isinstance(payload, dict)
        duration, edge = payload["duration"], payload["edge"]
        assert isinstance(duration, dict) and duration["status"] == "unavailable"
        assert isinstance(edge, dict) and edge["sources"]


def test_query_does_not_use_upstream_download_path(
    tmp_path: Path, processor: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_download(*args: object, **kwargs: object) -> None:
        pytest.fail("query attempted an implicit tool download")

    monkeypatch.setattr("perfetto.trace_processor.platform.get_perfetto_prebuilt", forbidden_download)
    view = reconstruct(trace_events())
    output = tmp_path / "bundle"
    export_traces(view, build_calibration(view, ()), output)
    assert query_bundle(output, processor, sql="SELECT 1 AS n")


def test_same_timestamp_protocol_flow_keeps_causal_packet_order(tmp_path: Path, processor: Path) -> None:
    events = tuple(
        replace(event, record=event.record.model_copy(update={"raw_time_ns": 55}))
        for event in trace_events()
        if event.record.clock_domain_id in (3, 4)
    )
    samplers = {3: 9, 4: 4}
    samples = tuple(
        sample
        for domain, producer in samplers.items()
        for sample in calibration_events(host_producer=producer, device_clock_domain_id=domain)
    )
    declarations = tuple(
        SamplerDeclaration(
            sampler=Sampler(run_id=RUN_ID, host_producer=producer, device_clock_domain_id=domain, raw_epoch=1),
            declared_attempt_range=(1, 10),
        )
        for domain, producer in samplers.items()
    )
    view = reconstruct((*events, *samples))
    output = tmp_path / "bundle"
    export_traces(view, build_calibration(view, declarations), output)
    results = query_bundle(output, processor, sql="SELECT count(*) AS n FROM flow")
    assert any(item.rows[0][0] != 0 for item in results)


def test_slice_crossing_calibration_gap_remains_flagged(tmp_path: Path, processor: Path) -> None:
    samples = (*calibration_events(), *calibration_events(first=21))
    original = transport_pair()
    device = tuple(
        replace(event, record=event.record.model_copy(update={"raw_time_ns": timestamp}))
        for event, timestamp in zip(original, (55, 255), strict=True)
    )
    view = reconstruct((*samples, *device))
    declaration = SamplerDeclaration(
        sampler=Sampler(run_id=RUN_ID, host_producer=1, device_clock_domain_id=2, raw_epoch=1),
        declared_attempt_range=(1, 30),
        observation_interval=(0, 400),
    )
    index = build_calibration(view, (declaration,))
    assert index.map_raw(RUN_ID, 2, 55).estimate_ns is not None
    assert index.map_raw(RUN_ID, 2, 255).estimate_ns is not None
    output = tmp_path / "bundle"
    bundle = export_traces(view, index, output)
    unified = next(member for member in bundle.traces if member.kind == "unified")
    results = query_bundle(
        output, processor, sql=("SELECT dur, payload FROM xpool_evidence WHERE name = 'xpool.interval' AND dur > 0")
    )
    rows = next(item.rows for item in results if item.trace == unified.path)
    assert len(rows) == 1 and rows[0][0] == 200
    payload = json.loads(str(rows[0][1]))
    assert payload["calibration_coverage"] == "incomplete"
    assert payload["duration"]["status"] == "estimated"


def test_json_identity_queries_and_empty_results(tmp_path: Path, processor: Path) -> None:
    view = reconstruct(trace_events())
    output = tmp_path / "bundle"
    export_traces(view, build_calibration(view, ()), output)
    results = query_bundle(
        output,
        processor,
        sql=(
            "SELECT json_extract(payload, '$.identity.run_id') AS run_id "
            "FROM xpool_evidence WHERE name = 'xpool.entity' AND category = 'invocation'"
        ),
    )
    assert any(item.rows == ((view.metadata[0].run_id,),) for item in results)
    empty = query_bundle(output, processor, sql="SELECT id FROM slice WHERE 0")
    assert all(item.columns == ("id",) and item.rows == () for item in empty)


@pytest.mark.parametrize("count", [100, 2**53 + 1, 2**63])
def test_checkpoint_counters_keep_exact_counts_and_host_time(tmp_path: Path, processor: Path, count: int) -> None:
    quality_checkpoint = checkpoint(count=count)
    view = reconstruct(trace_events(), checkpoints=(quality_checkpoint,))
    output = tmp_path / "bundle"
    bundle = export_traces(view, build_calibration(view, ()), output)
    results = query_bundle(
        output,
        processor,
        sql=(
            "SELECT c.ts, c.value FROM counter c JOIN counter_track t ON c.track_id = t.id "
            "WHERE t.name = 'producer 3/counter/attempted'"
        ),
    )
    for item in results:
        member = next(member for member in bundle.traces if member.path == item.trace)
        for timestamp, value in item.rows:
            assert isinstance(timestamp, int)
            assert timestamp + member.origin_ns == quality_checkpoint.host_time_ns
            assert value == count
    if count <= 2**53 - 1:
        assert any(item.rows for item in results)
    else:
        assert not any(item.rows for item in results)
        quality = query_bundle(output, processor, names=(QueryName.QUALITY,))
        assert any(
            isinstance(row[2], dict) and row[2].get("reason") == "outside_exact_counter_range"
            for item in quality
            for row in item.rows
        )


def test_published_routing_tensor_remains_a_verified_reference(tmp_path: Path, processor: Path) -> None:
    root = tmp_path / "raw"
    artifact = root / "routing.safetensors"
    ids, weights = "records.0.topk_ids", "records.0.topk_weights"
    entry = RoutingAttachment(
        owner=5,
        sequence=1,
        status="published",
        path=artifact.name,
        tensor_keys=[ids, weights],
        generation=1,
        instance_index=0,
        invocation_sequence=1,
        lane_index=0,
        lease_sequence=1,
        layer_ordinal=0,
        publisher=5,
        pe=1,
        clock_domain_id=4,
        raw_publication_time_ns=215,
        shape=[2, 2],
        dtypes=["int32", "float32"],
    )
    payload = tmp_path / artifact.name
    save_file(
        {ids: np.array([[0, 1], [1, 0]], dtype=np.int32), weights: np.full((2, 2), 0.5, dtype=np.float32)},
        payload,
        metadata={
            "contract_version": "8",
            "run_id": RUN_ID,
            "producer_id": "5",
            "records": json.dumps([entry.model_dump(include=set(TensorRecord.model_fields))]),
        },
    )
    tensor_bytes = payload.read_bytes()
    manifest = publish_inputs(
        root,
        (routing_event(published=True),),
        artifacts=(Artifact(id=2, kind="routing", status="published", path=entry.path),),
    )
    artifact.write_bytes(tensor_bytes)
    declaration = TraceInputs.model_validate_json(manifest.read_bytes()).model_copy(
        update={
            "attachment_indices": (AttachmentInput(run_id=RUN_ID, owner=5, entries=(entry,), closing_complete=True),),
        }
    )
    manifest.write_text(declaration.model_dump_json())
    view, index, input_paths = load_inputs(root, manifest)
    output = tmp_path / "bundle"
    export_traces(view, index, output, protected=(root,), inputs=input_paths)
    results = query_bundle(output, processor, names=(QueryName.ROUTING,))
    assert any(
        isinstance(row[2], dict)
        and row[2].get("available") is True
        and row[2].get("path") == str(root / "routing.safetensors")
        for item in results
        for row in item.rows
    )
    assert (root / "routing.safetensors").read_bytes() == tensor_bytes
    assert not list(output.glob("*.safetensors"))


def test_reference_bundle_and_sql_fixtures(processor: Path) -> None:
    examples = Path(__file__).resolve().parents[4] / "tests/resources/observability/trace"
    report = json.loads((examples / "bundle/calibration.json").read_text())
    assert report["contract_version"] == 8
    model = report["samplers"][0]["models"][0]
    assert model["a"] == {"numerator": "1", "denominator": "1"}
    assert model["b"] == {"numerator": "100", "denominator": "1"}
    for name in ("identities", "durations"):
        results = query_bundle(examples / "bundle", processor, sql=(examples / f"{name}.sql").read_text())
        assert any(result.rows for result in results)


@pytest.mark.parametrize("vector_id", ["anomaly_forward_mode", "anomaly_combined", "anomaly_shutdown_zero_time"])
def test_processor_preserves_anomalous_request_and_lower_bound(tmp_path: Path, processor: Path, vector_id: str) -> None:
    retained = anomaly(vector_id)
    root = tmp_path / "raw"
    manifest = publish_inputs(root, (retained,))
    arguments = ["--input-dir", str(root), "--manifest", str(manifest)]
    assert main(["trace", "validate", *arguments, "--output-dir", str(tmp_path / "validation")]) == 0
    output = tmp_path / "bundle"
    assert main(["trace", "export", *arguments, "--output-dir", str(output)]) == 0
    results = query_bundle(output, processor, names=(QueryName.TRANSPORT, QueryName.QUALITY))
    payloads = [row[2] for result in results for row in result.rows if isinstance(row[2], dict)]
    raw = next(payload["record"] for payload in payloads if "record" in payload)
    assert isinstance(raw, dict)
    assert raw == retained.record.model_dump(mode="json")
    summary = next(payload for payload in payloads if "anomalous_operation_count_lower_bound" in payload)
    assert summary["anomalous_operation_count_lower_bound"] == 1
    assert summary["anomalous_operation_count_exact"] is False
    assert summary["run_ids"] == [retained.source.identity.run_id]
    for report in (tmp_path / "validation/quality.json", output / "quality.json"):
        quality = json.loads(report.read_text())
        assert {key: quality[key] for key in summary} == summary


def test_quality_query_retains_all_runs_and_deduplicates_inventory_summary(tmp_path: Path, processor: Path) -> None:
    event = anomaly()
    second_run = "22222222-2222-4222-8222-222222222222"
    second = replace(
        event,
        metadata=event.metadata.model_copy(update={"run_id": second_run}),
        source=replace(event.source, identity=replace(event.source.identity, run_id=second_run)),
    )
    document = event.metadata.model_copy(update={"run_id": "33333333-3333-4333-8333-333333333333"})
    quality_checkpoint = checkpoint(document.run_id)
    view = reconstruct((event, second), metadata=(document,), checkpoints=(quality_checkpoint,))
    output = tmp_path / "bundle"
    export_traces(view, build_calibration(view, ()), output)
    results = query_bundle(output, processor, names=(QueryName.QUALITY, QueryName.CALIBRATION))
    payloads = [row[2] for item in results for row in item.rows if isinstance(row[2], dict)]
    summaries = [payload for payload in payloads if "anomalous_operation_count_lower_bound" in payload]
    assert summaries == [
        {
            "run_ids": sorted((event.metadata.run_id, second_run, document.run_id)),
            "anomalous_operation_count_lower_bound": 2,
            "anomalous_operation_count_exact": False,
        }
    ]
    assert document.model_dump(mode="json") in payloads
    assert quality_checkpoint.model_dump(mode="json") in payloads
    assert any("samplers" in payload and payload.get("contract_version") == 8 for payload in payloads)


def test_query_cli_reports_missing_processor_without_network(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    view = reconstruct(trace_events())
    bundle = tmp_path / "bundle"
    export_traces(view, build_calibration(view, ()), bundle)
    assert (
        main(
            [
                "trace",
                "query",
                "--input-dir",
                str(bundle),
                "--output-dir",
                str(tmp_path / "results"),
                "--processor",
                str(tmp_path / "missing"),
            ]
        )
        == 2
    )
    assert "dependency_missing" in capsys.readouterr().err
    assert not (tmp_path / "results/query.json").exists()
