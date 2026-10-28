"""Independent frozen byte vectors exercise the public wire boundary."""

import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.observability import metadata, transport_results

from xpool.observability import ChunkHeader
from xpool.observability.codec import encode_chunk, parse_chunk, validate_event
from xpool.observability.errors import ErrorCode, ObservationError
from xpool.observability.models import Metadata, QualityCheckpoint
from xpool.observability.wire import (
    CHUNK_HEADER_BYTES,
    CONTRACT_VERSION,
    EVENT_BYTES,
    MAX_CHUNK_BYTES,
    MAX_EVENTS_PER_CHUNK,
    MIN_EVENTS_PER_CHUNK,
    ChunkHeaderOffset,
    EventOffset,
    PresenceBit,
)


def metadata_bytes() -> bytes:
    return metadata().model_dump_json().encode()


def encoded() -> bytes:
    event = transport_results()[0]
    header = ChunkHeader(event.metadata.run_id, 3, 1, 1, 0, 1000)
    return encode_chunk(header, (event.record,), metadata_bytes())


def test_single_record_wire_layout() -> None:
    data = encoded()
    assert data[:16] == b"XPOOLC08\x08\x00\x68\x00\x00\x01\x00\x00"
    assert len(data) == 360
    assert struct.unpack_from("<QQQII", data, 104) == (1, 101, 2, 107, 99871)
    assert parse_chunk(data, metadata_bytes()).events[0].record == transport_results()[0].record


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("model", [Metadata, QualityCheckpoint])
def test_artifact_version_is_rejected_before_schema_validation(
    model: type[Metadata] | type[QualityCheckpoint], version: int
) -> None:
    path = Path("artifact.json")
    with pytest.raises(ObservationError) as caught:
        model.parse_artifact(json.dumps({"contract_version": version}).encode(), path, ErrorCode.INVALID_EVENT)
    assert caught.value.code == ErrorCode.UNSUPPORTED_VERSION
    assert caught.value.path == path


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5, 6, 7])
def test_chunk_version_is_rejected_before_metadata_lookup(version: int) -> None:
    data = bytearray(encoded())
    struct.pack_into("<H", data, ChunkHeaderOffset.VERSION, version)
    with pytest.raises(ObservationError) as caught:
        parse_chunk(bytes(data), None)
    assert caught.value.code == ErrorCode.UNSUPPORTED_VERSION
    assert caught.value.offset == ChunkHeaderOffset.VERSION
    assert type(caught.value.offset) is int


@pytest.mark.parametrize(
    "offset,value,code",
    [
        (EventOffset.FORWARD_MODE, 3, "invalid_event"),
        (EventOffset.ROLE, 99, "invalid_event"),
        (EventOffset.CLOCK_DOMAIN_ID, 99, "invalid_event"),
    ],
)
def test_invalid_event_semantics_are_rejected(offset: int, value: int, code: str) -> None:
    data = bytearray(encoded())
    struct.pack_into("<I", data, CHUNK_HEADER_BYTES + offset, value)
    with pytest.raises(ObservationError) as caught:
        parse_chunk(bytes(data), metadata_bytes())
    assert caught.value.code == code
    assert caught.value.producer == 3
    assert caught.value.event_sequence == 1


@pytest.mark.parametrize(
    "mutation,code",
    [
        (b'{"contract_version":1}', "unsupported_version"),
        (b'{"contract_version":8,"contract_version":8}', "metadata_unavailable"),
        (b'{"contract_version":8,"configuration":{"bad":NaN}}', "metadata_unavailable"),
        (b'{"contract_version":8,"configuration":{"bad":1e400}}', "metadata_unavailable"),
    ],
)
def test_json_boundary_rejects_versions_duplicates_and_nonfinite(mutation: bytes, code: str) -> None:
    with pytest.raises(ObservationError) as caught:
        Metadata.parse_artifact(mutation, Path("metadata.json"), ErrorCode.METADATA_UNAVAILABLE)
    assert caught.value.code == code


def test_equivalent_metadata_encoding_is_accepted() -> None:
    reformatted = json.dumps(json.loads(metadata_bytes()), sort_keys=True, indent=2).encode()
    assert parse_chunk(encoded(), reformatted).metadata == metadata()


def test_membership_semantics_precede_event_validation() -> None:
    document = metadata().model_dump(mode="json")
    del document["generations"][0]["pe_members"]
    metadata_bytes = json.dumps(document).encode()
    data = bytearray(encoded())
    data[CHUNK_HEADER_BYTES] ^= 1
    with pytest.raises(ObservationError) as caught:
        parse_chunk(bytes(data), metadata_bytes)
    assert caught.value.code == ErrorCode.INVALID_EVENT
    assert caught.value.metadata_field_path == "generations[0].pe_members"
    assert caught.value.generation == 1


def test_metadata_publication_identity_precedes_membership_semantics() -> None:
    document = metadata().model_dump(mode="json")
    del document["generations"][0]["pe_members"]
    document["revision"] += 1
    metadata_bytes = json.dumps(document).encode()
    data = bytearray(encoded())
    with pytest.raises(ObservationError) as caught:
        parse_chunk(bytes(data), metadata_bytes)
    assert caught.value.code == ErrorCode.METADATA_UNAVAILABLE
    assert caught.value.producer == 3


@pytest.mark.parametrize("bit", list(PresenceBit))
def test_presence_queries_distinguish_each_wire_group(bit: PresenceBit) -> None:
    chunk = parse_chunk(encoded(), metadata_bytes())
    record = chunk.events[0].record.model_copy(update={"presence": 1 << bit})
    assert record.has(bit)
    assert not any(record.has(other) for other in PresenceBit if other != bit)


@pytest.mark.parametrize("unknown_bit", [8, 19, 31])
def test_unknown_presence_bits_are_rejected(unknown_bit: int) -> None:
    event = transport_results()[0]
    record = event.record.model_copy(update={"presence": event.record.presence | (1 << unknown_bit)})
    with pytest.raises(ObservationError, match="unknown presence bits") as caught:
        validate_event(replace(event, record=record))
    assert caught.value.code == ErrorCode.INVALID_EVENT


@pytest.mark.parametrize(
    "count", [MIN_EVENTS_PER_CHUNK - 1, MIN_EVENTS_PER_CHUNK, MAX_EVENTS_PER_CHUNK, MAX_EVENTS_PER_CHUNK + 1]
)
def test_chunk_event_count_boundaries(count: int) -> None:
    metadata = metadata_bytes()
    reference = parse_chunk(encoded(), metadata)
    record = reference.events[0].record
    records = tuple(record.model_copy(update={"event_sequence": sequence}) for sequence in range(1, count + 1))
    if not MIN_EVENTS_PER_CHUNK <= count <= MAX_EVENTS_PER_CHUNK:
        with pytest.raises(ObservationError) as caught:
            encode_chunk(reference.header, records, metadata)
        assert caught.value.code == ErrorCode.INVALID_LENGTH
    else:
        data = encode_chunk(reference.header, records, metadata)
        assert len(data) == CHUNK_HEADER_BYTES + count * EVENT_BYTES
        assert len(data) <= MAX_CHUNK_BYTES
        parsed = parse_chunk(data, metadata)
        assert len(parsed.events) == count
        assert parsed.events[-1].source.offset == CHUNK_HEADER_BYTES + (count - 1) * EVENT_BYTES


def test_wire_constants_match_independent_reference_layout_and_schema() -> None:
    assert (CONTRACT_VERSION, CHUNK_HEADER_BYTES, EVENT_BYTES) == (8, 104, 256)
    assert Metadata.model_json_schema()["$defs"]["ContractVersion"]["const"] == 8
