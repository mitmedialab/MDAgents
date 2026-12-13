"""Blackbox tests for TeamNode, find_route and team_depth.

Partitions for find_route(node, role):
  where the role is : in the root team | in a child | in a grandchild | nowhere
  tree shape        : single team (leaf) | one level | two levels
  duplicates        : role in two teams -> first one in depth-first order wins
  bad input         : empty role | node that is not a TeamNode
TeamNode: empty name, empty members, bad child type, defensive copy.
"""
import pytest
from dataclasses import FrozenInstanceError
from mdcep.team import TeamNode, find_route, team_depth


def tree():
    grand = TeamNode("FRDT", ("senior",))
    child = TeamNode("DET", ("endocrinologist", "neurologist"), (grand,))
    other = TeamNode("PHT", ("psychiatrist",))
    return TeamNode("IAT", ("surgeon", "anesthesiologist"), (child, other))


# ---- find_route: base cases and recursion ----
def test_role_in_root_team():
    assert find_route(tree(), "surgeon") == ("IAT",)


def test_role_in_child_team():
    assert find_route(tree(), "neurologist") == ("IAT", "DET")


def test_role_in_grandchild_team():
    assert find_route(tree(), "senior") == ("IAT", "DET", "FRDT")


def test_role_in_second_child_team():
    assert find_route(tree(), "psychiatrist") == ("IAT", "PHT")


def test_role_not_found_returns_none():
    assert find_route(tree(), "dentist") is None


def test_single_team_found():
    assert find_route(TeamNode("Solo", ("doctor",)), "doctor") == ("Solo",)


def test_single_team_not_found():
    assert find_route(TeamNode("Solo", ("doctor",)), "nurse") is None


def test_duplicate_role_first_in_depth_first_order_wins():
    a = TeamNode("A", ("x",))
    b = TeamNode("B", ("x",))
    root = TeamNode("R", ("r",), [a, b])
    assert find_route(root, "x") == ("R", "A")


def test_empty_role_rejected():
    with pytest.raises(ValueError):
        find_route(tree(), "")


def test_node_must_be_a_teamnode():
    with pytest.raises(TypeError):
        find_route("not a node", "surgeon")


# ---- team_depth ----
def test_depth_of_single_team_is_one():
    assert team_depth(TeamNode("Solo", ("doctor",))) == 1


def test_depth_of_three_level_tree_is_three():
    assert team_depth(tree()) == 3


# ---- TeamNode validation ----
def test_empty_name_rejected():
    with pytest.raises(ValueError):
        TeamNode("", ("doctor",))


def test_empty_members_rejected():
    with pytest.raises(ValueError):
        TeamNode("A", ())


def test_non_string_member_rejected():
    with pytest.raises(TypeError):
        TeamNode("A", ("doctor", 7))


def test_non_teamnode_child_rejected():
    with pytest.raises(TypeError):
        TeamNode("A", ("doctor",), ("not a node",))


# ---- immutability ----
def test_cannot_assign_attributes():
    node = TeamNode("A", ("doctor",))
    with pytest.raises(FrozenInstanceError):
        node.name = "changed"


def test_members_and_children_are_tuples():
    node = TeamNode("A", ["doctor"], [TeamNode("B", ("nurse",))])
    assert isinstance(node.members, tuple)
    assert isinstance(node.children, tuple)


def test_defensive_copy_on_the_way_in():
    kids = [TeamNode("B", ("nurse",))]
    node = TeamNode("A", ("doctor",), kids)
    kids.append(TeamNode("C", ("intruder",)))
    assert len(node.children) == 1