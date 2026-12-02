from typing import get_type_hints

from app.graph.state import TicketState, append_history


def test_append_history_appends_instead_of_overwriting() -> None:
    assert append_history(["received"], ["classified:billing"]) == [
        "received",
        "classified:billing",
    ]


def test_append_history_handles_none_and_empty() -> None:
    assert append_history(None, ["received"]) == ["received"]
    assert append_history(["received"], None) == ["received"]
    assert append_history([], []) == []


def test_append_history_does_not_mutate_inputs() -> None:
    left, right = ["a"], ["b"]
    append_history(left, right)
    assert left == ["a"]
    assert right == ["b"]


def test_route_history_is_annotated_with_reducer() -> None:
    hint = get_type_hints(TicketState, include_extras=True)["route_history"]
    assert append_history in hint.__metadata__
