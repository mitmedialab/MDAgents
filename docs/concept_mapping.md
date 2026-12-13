# Concept mapping

## Phase 1

| Concept | Where | Reasoning |
|---|---|---|
| UML | docs/uml.md | Shows entities and dependencies before building them. |
| Contracts | models.py, team.py | Docstrings state Requires, Ensures and Raises (Python's form of Javadoc). |
| Partition and boundary testing | tests/test_models.py, test_records.py, test_team.py | Inputs are split into classes, with edges such as 1 and 2 options. |
| Whitebox testing | tests/test_whitebox.py | Covers every branch of models.py and team.py. |
| Immutability and defensive copying | MedicalCase, DecisionRecord, TeamNode | Frozen dataclasses, with collections copied to tuples. |
| Recursion | find_route, team_depth | Each call moves to a child of smaller height, so it terminates. |
| Runtime assertions and bug fixing | docs/bug_log.md | Three baseline bugs reproduced, located and fixed. |

## Phases 2 and 3 (planned)
ADTs with rep invariants, ANTLR grammar and AST, thread-safe workers, DSL execution.