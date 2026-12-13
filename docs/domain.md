# Domain: Smart Health and Telemedicine

## System
An agentic AI system built on MDAgents (MIT Media Lab, NeurIPS 2024) that
answers medical questions by adapting how many AI agents it uses to the
difficulty of each case.

## Domain fit
Emergency triage routing: easy cases go to one agent, harder cases go to a
team of experts, the hardest go to multidisciplinary teams.

## Input (telemetry)
Medical cases: a question, answer options, and an optional image path.

## Policy rules (DSL)
Users write rules that control routing, for example:
WHEN difficulty == basic THEN use solo_agent;
WHEN difficulty == advanced THEN recruit 3 teams of 3;

## Invariants
- A case always has a non-empty question and at least two options.
- A team always has at least one member and exactly one moderator.
- Every decision is logged and never changed after it is created.

## Concurrency
Worker threads take cases from a shared queue, evaluate the policy rules,
and write results to a shared, lock-protected decision log.

## Course concept mapping
See docs/concept_mapping.md.