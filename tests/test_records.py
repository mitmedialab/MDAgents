
"""Blackbox tests for DecisionRecord.

Equivalence partitions:
  difficulty : basic | intermediate | advanced | anything else
  members    : 1 agent (lower boundary) | several | empty
  answer     : valid | empty/blank
  case_id    : valid | empty
Invariant: a 'basic' decision uses exactly one agent.
Immutability: frozen fields, defensive copies in and out.
"""
import pytest
from dataclasses import FrozenInstanceError
from mdcep.models import DecisionRecord


def make(**overrides):
    args = dict(case_id="c1", difficulty="intermediate",
                members=["cardiologist", "pediatrician"], answer="A) Aspirin")
    args.update(overrides)
    return DecisionRecord(**args)


# ---- valid inputs ----
@pytest.mark.parametrize("level", ["basic", "intermediate", "advanced"])
def test_all_three_difficulties_accepted(level):
    members = ["solo"] if level == "basic" else ["a", "b"]
    assert make(difficulty=level, members=members).difficulty == level


def test_single_member_is_the_lower_boundary():
    assert len(make(difficulty="basic", members=["solo"]).members) == 1


# ---- invalid inputs ----
@pytest.mark.parametrize("bad", ["", "easy", "BASIC", "hard"])
def test_unknown_difficulty_rejected(bad):
    with pytest.raises(ValueError):
        make(difficulty=bad)


def test_empty_members_rejected():
    with pytest.raises(ValueError):
        make(members=[])


def test_basic_with_more_than_one_member_rejected():
    with pytest.raises(ValueError):
        make(difficulty="basic", members=["a", "b"])


@pytest.mark.parametrize("bad_answer", ["", "   "])
def test_blank_answer_rejected(bad_answer):
    with pytest.raises(ValueError):
        make(answer=bad_answer)


def test_empty_case_id_rejected():
    with pytest.raises(ValueError):
        make(case_id="")


def test_non_string_member_rejected():
    with pytest.raises(TypeError):
        make(members=["cardiologist", 42])


# ---- immutability ----
def test_cannot_assign_attributes():
    record = make()
    with pytest.raises(FrozenInstanceError):
        record.answer = "changed"


def test_members_are_stored_as_a_tuple():
    assert isinstance(make().members, tuple)


def test_defensive_copy_on_the_way_in():
    team = ["cardiologist", "pediatrician"]
    record = make(members=team)
    team.append("intruder")
    assert "intruder" not in record.members


def test_defensive_copy_on_the_way_out():
    record = make()
    copy = record.members_list()
    copy.append("intruder")
    assert "intruder" not in record.members_list()
