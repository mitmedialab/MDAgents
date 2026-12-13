"""Nested medical teams and recursive routing.

Mirrors the MDAgents advanced path: multidisciplinary teams (MDTs) that
contain members and may contain sub-teams.
"""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class TeamNode:
    """An immutable team: a name, its members, and optional sub-teams.

    Requires:
        name is a non-blank string.
        members is a non-empty list or tuple of non-blank strings (roles).
        children is a list or tuple of TeamNode objects (may be empty).
    Ensures:
        The object never changes after construction.
        members and children are stored as tuple copies of the inputs.
        The tree is finite and has no cycles: a child must already exist
        (and is immutable) before its parent is built.
    Raises:
        TypeError: if a field has the wrong type.
        ValueError: if name or a member is blank, or members is empty.
    """
    name: str
    members: Tuple[str, ...]
    children: Tuple["TeamNode", ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str):
            raise TypeError("name must be a string")
        if not self.name.strip():
            raise ValueError("name must not be blank")

        if not isinstance(self.members, (list, tuple)):
            raise TypeError("members must be a list or tuple of strings")
        members = tuple(self.members)                # defensive copy in
        if len(members) == 0:
            raise ValueError("a team needs at least one member")
        for member in members:
            if not isinstance(member, str):
                raise TypeError("every member must be a string")
            if not member.strip():
                raise ValueError("members must not be blank")
        object.__setattr__(self, "members", members)

        if not isinstance(self.children, (list, tuple)):
            raise TypeError("children must be a list or tuple of TeamNode")
        children = tuple(self.children)              # defensive copy in
        for child in children:
            if not isinstance(child, TeamNode):
                raise TypeError("every child must be a TeamNode")
        object.__setattr__(self, "children", children)


def find_route(node: TeamNode, role: str) -> Optional[Tuple[str, ...]]:
    """Find the path of team names from `node` down to the first team
    that has a member with the given role (depth-first, left to right).

    Requires:
        node is a TeamNode.
        role is a non-blank string.
    Ensures:
        Returns None if no team in the tree has that role.
        Otherwise returns a tuple of team names (root first) whose last
        team has `role` among its members, and whose first element is
        node.name.
        If `node` itself has the role, the result is (node.name,).
    Raises:
        TypeError: if node is not a TeamNode or role is not a string.
        ValueError: if role is blank.

    Termination argument:
        Base cases: (1) the role is in node.members, so we return at once;
        (2) node has no children, so the loop body never runs and we
        return None.
        Every recursive call is made on a child of the current node.
        Define height(n) = 0 for a leaf, else 1 + max(height of children).
        A child's height is strictly smaller than its parent's height, and
        height is a non-negative integer, so the height cannot decrease
        forever. The tree is finite and acyclic (see TeamNode), so every
        call chain reaches a base case. Hence find_route terminates.
    """
    if not isinstance(node, TeamNode):
        raise TypeError("node must be a TeamNode")
    if not isinstance(role, str):
        raise TypeError("role must be a string")
    if not role.strip():
        raise ValueError("role must not be blank")
    return _search(node, role)


def _search(node: TeamNode, role: str) -> Optional[Tuple[str, ...]]:
    """Recursive helper for find_route (inputs already validated)."""
    if role in node.members:                         # base case 1: found
        return (node.name,)
    for child in node.children:                      # empty for a leaf: base case 2
        sub_route = _search(child, role)             # smaller subtree
        if sub_route is not None:
            route = (node.name,) + sub_route
            assert route[0] == node.name             # runtime assertion
            assert len(route) == len(sub_route) + 1  # runtime assertion
            return route
    return None


def team_depth(node: TeamNode) -> int:
    """Return the number of levels in the team tree.

    Requires: node is a TeamNode.
    Ensures: result >= 1; a team with no children has depth 1.
    Raises: TypeError if node is not a TeamNode.

    Termination: each recursive call is on a child, whose height is
    strictly smaller; a leaf is the base case (see find_route).
    """
    if not isinstance(node, TeamNode):
        raise TypeError("node must be a TeamNode")
    deepest_child = max((team_depth(c) for c in node.children), default=0)
    depth = 1 + deepest_child
    assert depth >= 1                                # runtime assertion
    return depth