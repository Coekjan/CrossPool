"""Published raw files remain authoritative through calibration and reporting."""

from pathlib import Path

from tests.support.observability import RUN_ID, calibration_events

from xpool.observability import (
    ArtifactInputs,
    ChunkHeader,
    Sampler,
    SamplerDeclaration,
    build_calibration,
    build_calibration_report,
    encode_chunk,
    read_artifacts,
    reconstruct,
)


def test_published_calibration_inventory_to_report_keeps_raw_bytes(tmp_path: Path) -> None:
    events = calibration_events(width=10)
    metadata_bytes = events[0].metadata.model_dump_json().encode()
    metadata = tmp_path / "metadata.json"
    metadata.write_bytes(metadata_bytes)
    chunk = tmp_path / "samples.xpool"
    chunk.write_bytes(
        encode_chunk(ChunkHeader(RUN_ID, 1, 1, 1, 0, 10000), tuple(event.record for event in events), metadata_bytes)
    )
    inputs = ArtifactInputs(chunks=(chunk,), metadata=(metadata,))
    before = {path: path.read_bytes() for path in (metadata, chunk)}
    view = reconstruct(read_artifacts(inputs))
    declaration = SamplerDeclaration(
        sampler=Sampler(run_id=RUN_ID, host_producer=1, device_clock_domain_id=2, raw_epoch=1),
        declared_attempt_range=(1, 10),
        observation_interval=(0, 200),
    )
    index = build_calibration(view, (declaration,))
    result = index.map_raw(RUN_ID, 2, 55)
    assert (result.estimate_ns, result.lower_ns, result.upper_ns) == (160, 155, 165)
    report = build_calibration_report(index, view)
    assert report.samplers[0].models[0].block.samples[0].source.path == chunk
    assert report.samplers[0].models[0].block.samples[0].source.offset >= 104
    assert report.to_json().endswith("\n")
    assert before == {path: path.read_bytes() for path in (metadata, chunk)}
