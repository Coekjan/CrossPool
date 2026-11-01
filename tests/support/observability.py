"""Small valid artifact inputs shared by offline observation tests."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from xpool.observability.models import Event, EventRecord, Metadata
from xpool.observability.provenance import EventIdentity, Source
from xpool.observability.wire import (
    CalibrationEventKind,
    EventKind,
    EventRole,
    PresenceBit,
    ResultCode,
    TransportEventKind,
)

RUN_ID = "11111111-1111-4111-8111-111111111111"


def metadata(producer: int = 3) -> Metadata:
    instance = dict(creation_id="22222222-2222-4222-8222-222222222222", pid=101, runtime_role="instance")
    atnagent = dict(creation_id="33333333-3333-4333-8333-333333333333", pid=102, runtime_role="atnagent")
    ffnagent = dict(creation_id="44444444-4444-4444-8444-444444444444", pid=103, runtime_role="ffnagent")
    processes = {1: instance, 2: atnagent, 3: instance, 4: ffnagent, 5: ffnagent, 9: atnagent}
    domains = {1: 1, 2: 3, 3: 2, 4: 1, 5: 4, 9: 1}
    producers = [
        dict(
            id=id_,
            source="host" if domain == 1 else "device",
            process=processes[id_],
            process_creation_id=processes[id_]["creation_id"],
            clock_domain_id=domain,
        )
        for id_, domain in domains.items()
    ]
    clock_domains = [
        dict(id=1, kind="host_monotonic", host_creation_id="55555555-5555-4555-8555-555555555555", unit="ns"),
        *(
            dict(
                id=domain,
                kind="device_globaltimer",
                process_creation_id=processes[id_]["creation_id"],
                physical_device_uuid=f"GPU-test-{domain}",
                logical_device=0,
                raw_epoch=1,
                unit="ns",
            )
            for id_, domain in domains.items()
            if domain != 1
        ),
    ]
    model_id = "test/test-model"
    generation = dict(
        id=1,
        fabric_generation="a" * 32,
        atnagent_count=1,
        ffnagent_count=1,
        scheduler="fifo",
        model_topologies=[dict(atn_tp_size=1, atn_dp_size=1)],
        models=[dict(instance_index=0, model_id=model_id)],
        pe_members=[dict(pe=0, host_producer=9, device_producer=2), dict(pe=1, host_producer=4, device_producer=5)],
    )
    endpoint = dict(
        owner_producer=2,
        endpoint_sequence=1,
        generation=1,
        instance_index=0,
        instance_rank=0,
        model_id=model_id,
        sites=[dict(producer=3, site="instance"), dict(producer=2, site="atnagent")],
    )
    return Metadata.model_validate_json(
        json.dumps(
            dict(
                contract_version=8,
                run_id=RUN_ID,
                producer_id=producer,
                revision=1,
                process=processes[producer],
                clock_domain_id=domains[producer],
                producers=producers,
                generations=[generation],
                clock_domains=clock_domains,
                endpoints=[endpoint],
                artifacts=[],
                configuration={},
                graph_templates=[
                    dict(owner_producer=1, template_sequence=1, kind="sglang_decode", backend_class="TestBackend")
                ],
                capabilities=dict.fromkeys(("transport", "fabric", "graph", "routing", "calibration"), "enabled"),
            )
        )
    )


def presence(*bits: PresenceBit) -> int:
    return sum(1 << bit for bit in bits)


def event(kind: EventKind, *, producer: int = 3, sequence: int = 1, time: int = 100, **fields: int) -> Event:
    document = metadata(producer)
    record = EventRecord.model_validate(
        dict.fromkeys(EventRecord.model_fields, 0)
        | dict(kind=kind, event_sequence=sequence, raw_time_ns=time, clock_domain_id=document.clock_domain_id)
        | fields
    )
    source = Source(
        EventIdentity(document.run_id, producer, sequence),
        Path("events.xpool"),
        104 + (sequence - 1) * 256,
        document.process.creation_id,
        record.clock_domain_id,
        (record.endpoint_owner, record.endpoint_sequence) if record.has(PresenceBit.ENDPOINT) else None,
        record.instance_rank if record.has(PresenceBit.INSTANCE_RANK) else None,
        record.pe if record.has(PresenceBit.PE) else None,
    )
    return Event(record, source, document)


def transport(
    kind: EventKind, *, sequence: int = 1, time: int | None = None, result: ResultCode = ResultCode.OK
) -> Event:
    return event(
        kind,
        sequence=sequence,
        time=100 + sequence if time is None else time,
        presence=presence(
            PresenceBit.GENERATION,
            PresenceBit.ENDPOINT,
            PresenceBit.OPERATION,
            PresenceBit.GRAPH_TEMPLATE,
            PresenceBit.GRAPH_EXECUTION,
            PresenceBit.REQUEST_FACTS,
            PresenceBit.INVOCATION_FACTS,
            PresenceBit.RESULT_CODE,
            PresenceBit.INSTANCE_RANK,
        ),
        generation=1,
        endpoint_owner=2,
        endpoint_sequence=1,
        operation_sequence=1,
        graph_owner=1,
        graph_template=1,
        graph_execution=1,
        payload_rows=2,
        forward_mode=2,
        output_requirement=1,
        role=EventRole.INSTANCE,
        result_code=result,
    )


def transport_results() -> tuple[Event, ...]:
    return (
        transport(TransportEventKind.RESULT_OBSERVED),
        transport(TransportEventKind.OUTPUT_COPIED, sequence=2),
        transport(TransportEventKind.CLOSED, sequence=3, result=ResultCode.SHUTDOWN),
    )


def calibration_events(
    *,
    first: int = 1,
    step: int = 10,
    rate: Fraction = Fraction(1),
    offset: int = 100,
    width: int = 0,
    host_producer: int = 1,
    device_clock_domain_id: int = 2,
    event_sequence_base: int = 0,
    document: Metadata | None = None,
) -> tuple[Event, ...]:
    events = []
    for attempt in range(first, first + 10):
        raw = attempt * step
        before = int(rate * raw) + offset
        sample = event(
            CalibrationEventKind.CALIBRATION_SAMPLE_SUCCEEDED,
            producer=host_producer,
            sequence=attempt + event_sequence_base,
            time=before + width,
            role=EventRole.COLLECTOR,
            data0=before,
            data1=raw,
            data2=before + width,
            data3=device_clock_domain_id,
            data4=attempt,
        )
        events.append(sample if document is None else replace(sample, metadata=document))
    return tuple(events)
