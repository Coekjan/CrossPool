"""Exercise the file reader and Routing validator with temporary inputs."""

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from tests.support.observability import RUN_ID, metadata, transport_results

from xpool.observability import ArtifactInputs, ChunkHeader, encode_chunk, read_artifacts
from xpool.observability.artifacts import TensorRecord, verify_tensors
from xpool.observability.errors import ErrorCode, ObservationError
from xpool.observability.models import RoutingAttachment


def test_reader_retains_record_and_source(tmp_path: Path) -> None:
    event = transport_results()[0]
    document = tmp_path / "producer.json"
    chunk = tmp_path / "events.xpool"
    raw_metadata = event.metadata.model_dump_json().encode()
    document.write_bytes(raw_metadata)
    chunk.write_bytes(encode_chunk(ChunkHeader(RUN_ID, 3, 1, 1, 0, 1000), (event.record,), raw_metadata))

    reformatted = tmp_path / "reformatted.json"
    reformatted.write_text(json.dumps(json.loads(raw_metadata), sort_keys=True, indent=2))
    (decoded,) = read_artifacts(ArtifactInputs((chunk,), (document, reformatted))).events
    assert decoded.record == event.record
    assert decoded.metadata == event.metadata
    assert (decoded.source.path, decoded.source.offset) == (chunk, 104)


@pytest.mark.parametrize(
    "failure,code",
    [
        (None, None),
        ("identity", ErrorCode.IDENTITY_CONFLICT),
        ("shape", ErrorCode.INVALID_EVENT),
        ("dtype", ErrorCode.INVALID_EVENT),
        ("unexpected", ErrorCode.IDENTITY_CONFLICT),
        ("missing_contract_version", ErrorCode.IDENTITY_CONFLICT),
        ("missing_run_id", ErrorCode.IDENTITY_CONFLICT),
        ("missing_producer_id", ErrorCode.IDENTITY_CONFLICT),
        ("missing_records", ErrorCode.IDENTITY_CONFLICT),
    ],
)
def test_routing_tensor_validation(tmp_path: Path, failure: str | None, code: ErrorCode | None) -> None:
    path = tmp_path / "routing.safetensors"
    ids_key, weights_key = "records.0.topk_ids", "records.0.topk_weights"
    entry = RoutingAttachment(
        owner=5,
        sequence=1,
        status="published",
        path=path.name,
        tensor_keys=[ids_key, weights_key],
        generation=1,
        instance_index=0,
        invocation_sequence=1,
        lane_index=0,
        lease_sequence=1,
        layer_ordinal=0,
        publisher=5,
        pe=1,
        clock_domain_id=4,
        raw_publication_time_ns=100,
        shape=[1, 1],
        dtypes=["int32", "float32"],
    )

    tensor_metadata = {
        "contract_version": "6" if failure == "identity" else "8",
        "run_id": RUN_ID,
        "producer_id": "5",
        "records": json.dumps([entry.model_dump(include=set(TensorRecord.model_fields))]),
    }
    if failure == "unexpected":
        tensor_metadata[failure] = "1"
    elif failure is not None and failure.startswith("missing_"):
        del tensor_metadata[failure.removeprefix("missing_")]

    save_file(
        {
            ids_key: np.array([[3, 4]] if failure == "shape" else [[3]], dtype=np.int32),
            weights_key: np.array([[1.0]], dtype=np.float64 if failure == "dtype" else np.float32),
        },
        path,
        metadata=tensor_metadata,
    )
    if code is None:
        verify_tensors(path, entry, metadata(5))
    else:
        with pytest.raises(ObservationError) as caught:
            verify_tensors(path, entry, metadata(5))
        assert caught.value.code == code
        assert caught.value.path == path
