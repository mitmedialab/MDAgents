"""Tests for determine_difficulty (bugs 1 and 2). No API calls are made.

Partitions of the model's reply:
  one level | two or more levels | no level
Partitions of the difficulty argument:
  adaptive | valid level | anything else
"""
import sys
from unittest.mock import MagicMock

import pytest

LEVELS = ("basic", "intermediate", "advanced")


@pytest.fixture
def run(monkeypatch):
    """Return a function that runs determine_difficulty on a fake reply."""
    for name in ("tqdm", "prettytable", "termcolor", "pptree",
                 "google", "google.generativeai", "openai"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    import utils

    def _run(reply, difficulty="adaptive"):
        agent = MagicMock()
        agent.return_value.chat.return_value = reply
        monkeypatch.setattr(utils, "Agent", agent)
        return utils.determine_difficulty("question", difficulty)

    return _run


@pytest.mark.parametrize("reply, expected", [
    ("1) basic", "basic"),
    ("2) intermediate", "intermediate"),
    ("3) advanced", "advanced"),
    ("ADVANCED", "advanced"),
])
def test_single_level(run, reply, expected):
    assert run(reply) == expected


@pytest.mark.parametrize("reply", [
    "This is not basic; it is advanced.",
    "3) advanced, needs 2) or more teams",
])
def test_several_levels_picks_most_severe(run, reply):
    assert run(reply) == "advanced"


@pytest.mark.parametrize("reply", ["High complexity.", ""])
def test_unrecognised_reply_escalates(run, reply):
    assert run(reply) == "advanced"


@pytest.mark.parametrize("level", LEVELS)
def test_fixed_level_is_returned(run, level):
    assert run("unused", level) == level


def test_invalid_argument_rejected(run):
    with pytest.raises(ValueError):
        run("unused", "hard")