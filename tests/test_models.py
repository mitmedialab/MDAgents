"""Blackbox tests for MedicalCase.

Equivalence partitions:
  question   : valid | empty "" | whitespace only | not a string
  case_id    : valid | empty
  options    : 2 (lower boundary) | 5 (typical) | 1 (just below) | 0 (empty)
  option text/key : valid | empty text | empty key
  image_path : None | valid string | empty string
Immutability: no attribute assignment, defensive copy in and out.
"""
import pytest
from dataclasses import FrozenInstanceError
from mdcep.models import MedicalCase


def make(**overrides):
    args = dict(case_id="c1", question="Which drug?",
                options={"A": "Aspirin", "B": "Ibuprofen"}, image_path=None)
    args.update(overrides)
    return MedicalCase(**args)


# ---- valid inputs ----
def test_minimal_valid_case_with_two_options():
    case = make()
    assert case.question == "Which drug?"
    assert len(case.options) == 2


def test_typical_five_options_keep_order():
    opts = {"A": "a", "B": "b", "C": "c", "D": "d", "E": "e"}
    case = make(options=opts)
    assert list(case.options_dict().keys()) == ["A", "B", "C", "D", "E"]


def test_image_path_is_optional():
    assert make(image_path=None).image_path is None
    assert make(image_path="scan.png").image_path == "scan.png"


# ---- invalid inputs ----
@pytest.mark.parametrize("bad_question", ["", "   "])
def test_empty_or_blank_question_rejected(bad_question):
    with pytest.raises(ValueError):
        make(question=bad_question)


def test_non_string_question_rejected():
    with pytest.raises(TypeError):
        make(question=None)


def test_empty_case_id_rejected():
    with pytest.raises(ValueError):
        make(case_id="")


@pytest.mark.parametrize("bad_options", [
    {},                                  # zero options
    {"A": "only one"},                   # just below the boundary
    {"A": "text", "B": ""},              # empty option text
    {"": "text", "B": "other"},          # empty option key
])
def test_bad_options_rejected(bad_options):
    with pytest.raises(ValueError):
        make(options=bad_options)


def test_empty_image_path_rejected():
    with pytest.raises(ValueError):
        make(image_path="")


# ---- immutability ----
def test_cannot_assign_attributes():
    case = make()
    with pytest.raises(FrozenInstanceError):
        case.question = "changed"


def test_options_are_stored_as_a_tuple():
    assert isinstance(make().options, tuple)


def test_defensive_copy_on_the_way_in():
    opts = {"A": "Aspirin", "B": "Ibuprofen"}
    case = make(options=opts)
    opts["C"] = "Paracetamol"            # caller changes their own dict
    assert "C" not in case.options_dict()


def test_defensive_copy_on_the_way_out():
    case = make()
    copy = case.options_dict()
    copy["Z"] = "hacked"                 # caller changes the returned dict
    assert "Z" not in case.options_dict()