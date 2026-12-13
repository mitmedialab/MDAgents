"""Whitebox tests for models.py and team.py.

The blackbox suites follow the specifications. These tests follow the code:
each one reaches a branch or path the blackbox suites leave unexercised.
"""
import pytest

from mdcep.models import DecisionRecord, MedicalCase
from mdcep.team import TeamNode, find_route, team_depth

CASE = dict(case_id="c1", question="Which drug?",
            options={"A": "Aspirin", "B": "Ibuprofen"})
RECORD = dict(case_id="c1", difficulty="intermediate",
              members=["cardiologist"], answer="A")


@pytest.mark.parametrize("field, value", [
    ("case_id", 1),
    ("options", ["Aspirin", "Ibuprofen"]),
    ("options", {1: "Aspirin", "B": "Ibuprofen"}),
    ("options", {"A": 1, "B": "Ibuprofen"}),
    ("image_path", 1),
])
def test_case_type_checks(field, value):
    with pytest.raises(TypeError):
        MedicalCase(**{**CASE, field: value})


@pytest.mark.parametrize("field, value", [
    ("case_id", 1),
    ("difficulty", None),
    ("members", "cardiologist"),
    ("answer", None),
])
def test_record_type_checks(field, value):
    with pytest.raises(TypeError):
        DecisionRecord(**{**RECORD, field: value})


@pytest.mark.parametrize("args, error", [
    ((1, ("doctor",)), TypeError),
    (("A", "doctor"), TypeError),
    (("A", ("  ",)), ValueError),
    (("A", ("doctor",), "child"), TypeError),
])
def test_team_validation_branches(args, error):
    with pytest.raises(error):
        TeamNode(*args)


def test_non_string_role_rejected():
    with pytest.raises(TypeError):
        find_route(TeamNode("A", ("doctor",)), 1)


def test_depth_rejects_non_team():
    with pytest.raises(TypeError):
        team_depth("A")


def test_search_backtracks_from_a_dead_end_subtree():
    dead_end = TeamNode("B", ("x",), (TeamNode("C", ("y",)),))
    target = TeamNode("D", ("nurse",))
    root = TeamNode("A", ("doctor",), (dead_end, target))
    assert find_route(root, "nurse") == ("A", "D")


def test_depth_follows_the_deepest_child_not_the_first():
    shallow = TeamNode("B", ("x",))
    deep = TeamNode("C", ("y",), (TeamNode("D", ("z",)),))
    assert team_depth(TeamNode("A", ("r",), (shallow, deep))) == 3