"""Published fixture inventories used by offline trace acceptance tests."""

from collections import defaultdict
from pathlib import Path

from tests.support.observability import RUN_ID, event, presence, transport

from xpool.observability import ChunkHeader, Event, encode_chunk
from xpool.observability.models import Artifact, Counters, QualityCheckpoint
from xpool.observability.trace import TraceInputs
from xpool.observability.wire import (
    EventRole,
    PresenceBit,
    ResultCode,
    TransportEventKind,
)


def transport_pair() -> tuple[Event, ...]:
    return (
        transport(TransportEventKind.REQUEST_STAGING_STARTED),
        transport(TransportEventKind.REQUEST_STAGING_COMPLETED, sequence=2),
    )


def anomaly(case: str = "anomaly_forward_mode") -> Event:
    raw_mode, raw_output, raw_layout, invalid = {
        "anomaly_forward_mode": (99, 1, 0, 1),
        "anomaly_output_requirement": (2, 99, 0, 2),
        "anomaly_dp_row_layout": (2, 1, 99, 4),
        "anomaly_combined": (2**32 - 1, 2**32 - 1, 2**32 - 1, 7),
        "anomaly_shutdown_zero_time": (99, 1, 0, 1),
    }[case]
    terminal = case == "anomaly_shutdown_zero_time"
    bits = [
        PresenceBit.GENERATION,
        PresenceBit.ENDPOINT,
        PresenceBit.OPERATION,
        PresenceBit.INSTANCE_RANK,
        PresenceBit.RAW_REQUEST,
    ]
    if terminal:
        bits.append(PresenceBit.RESULT_CODE)
    return event(
        TransportEventKind.TRANSPORT_ANOMALY,
        producer=2,
        sequence=2 if terminal else 1,
        time=0 if terminal else 130,
        presence=presence(*bits),
        generation=1,
        endpoint_owner=2,
        endpoint_sequence=1,
        operation_sequence=1,
        role=EventRole.ATNAGENT,
        data0=TransportEventKind.RESULT_PUBLISHED if terminal else TransportEventKind.REQUEST_OBSERVED,
        data1=(raw_output << 32) | raw_mode,
        data2=(invalid << 32) | raw_layout,
        data4=2,
        result_code=ResultCode.SHUTDOWN if terminal else ResultCode.OK,
    )


def checkpoint(run_id: str = RUN_ID, count: int = 5) -> QualityCheckpoint:
    counters = Counters.model_validate(
        dict.fromkeys(Counters.model_fields, 0) | {"attempted": count, "dropped_full": count}
    )
    return QualityCheckpoint(
        contract_version=8,
        run_id=run_id,
        producer_id=3,
        revision=1,
        host_time_ns=400,
        collection_state="active",
        export_state="active",
        stop_reason=None,
        last_attempted_sequence=count,
        counters=counters,
        pending=0,
        tail="pending",
        counter_exhausted=False,
        exact_totals=True,
    )


def publish_inputs(root: Path, events: tuple[Event, ...], *, artifacts: tuple[Artifact, ...] | None = None) -> Path:
    root.mkdir()
    grouped: dict[int, list[Event]] = defaultdict(list)
    for item in events:
        grouped[item.source.identity.producer].append(item)
    chunks: list[str] = []
    metadata: list[str] = []
    for producer, producer_events in sorted(grouped.items()):
        document = producer_events[0].metadata
        if artifacts is not None:
            document = document.model_copy(update={"artifacts": list(artifacts)})
        metadata_name = f"metadata-{producer}.json"
        metadata_bytes = document.model_dump_json().encode()
        (root / metadata_name).write_bytes(metadata_bytes)
        chunk_name = f"chunk-{producer}.xpool"
        header = ChunkHeader(document.run_id, producer, 1, document.revision, 0, 10000)
        (root / chunk_name).write_bytes(
            encode_chunk(
                header,
                tuple(event.record for event in sorted(producer_events, key=lambda item: item.record.event_sequence)),
                metadata_bytes,
            )
        )
        chunks.append(chunk_name)
        metadata.append(metadata_name)
    manifest = root / "inputs.json"
    manifest.write_text(TraceInputs(chunks=tuple(chunks), metadata=tuple(metadata)).model_dump_json(indent=2))
    return manifest
