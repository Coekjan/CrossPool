import json
from pathlib import Path

import pytest
from tests.support.observability import metadata

from xpool.observability.errors import ErrorCode, ObservationError
from xpool.observability.models import Metadata


def test_metadata_resolves_generation_pe_publishers() -> None:
    document = metadata(5)
    (generation,) = document.generations
    assert [(member.pe, member.host_producer, member.device_producer) for member in generation.pe_members] == [
        (0, 9, 2),
        (1, 4, 5),
    ]


@pytest.mark.parametrize("field,value", [("device_producer", 999), ("host_producer", 5), ("pe", 9)])
def test_bad_pe_member_reports_metadata_context(field: str, value: int) -> None:
    data = metadata().model_dump(mode="json")
    data["generations"][0]["pe_members"][0][field] = value
    path = Path("metadata.json")
    with pytest.raises(ObservationError) as caught:
        Metadata.parse_artifact(json.dumps(data).encode(), path, ErrorCode.METADATA_UNAVAILABLE)
    assert caught.value.path == path
    assert caught.value.generation == 1
    assert "pe_members" in (caught.value.metadata_field_path or "")
