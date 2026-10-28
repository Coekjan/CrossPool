from dataclasses import replace

from tests.support.observability import transport_results

from xpool.observability import reconstruct


def test_input_order_does_not_change_reconstruction() -> None:
    events = transport_results()
    assert reconstruct(events) == reconstruct(reversed(events))


def test_exact_event_duplicate_retains_both_locations() -> None:
    first = transport_results()[0]
    duplicate = replace(first, source=replace(first.source, offset=1024))
    result = reconstruct((first, duplicate))
    assert set(result.events) == {first.source.identity}
    assert set(result.event_sources[first.source.identity]) == {first.source, duplicate.source}
    assert len(result.of_kind("operation")) == 1


def test_reversed_boundaries_report_temporal_conflict() -> None:
    first, second, _ = transport_results()
    second = replace(second, record=second.record.model_copy(update={"raw_time_ns": 0}))
    result = reconstruct((first, second))
    assert "temporal_conflict" in result.quality.codes
    assert all(interval.duration_ns is None for interval in result.intervals)


def test_graph_to_operation_edge_uses_retained_identity_and_source() -> None:
    first = transport_results()[0]
    result = reconstruct((first,))
    (edge,) = (edge for edge in result.edges if edge.relation == "graph_to_operation")
    assert edge.origin == result.of_kind("graph_execution")[0].identity
    assert edge.destination == result.of_kind("operation")[0].identity
    assert edge.sources == (first.source,)
