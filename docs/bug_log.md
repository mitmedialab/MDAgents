# Bug log

## Bug 1: under-triage from substring matching
- Reproduce: reply "This is not basic; it is advanced." returned "basic".
- Location: utils.py, determine_difficulty.
- Cause: substring checks ran in order, "basic" first.
- Fix: match whole words and pick the most severe level mentioned.
- Test: test_several_levels_picks_most_severe.

## Bug 2: no level returned
- Reproduce: reply "High complexity." returned None.
- Location: utils.py, determine_difficulty.
- Cause: no fallback branch, so main.py left final_decision unset or stale.
- Fix: escalate to "advanced", reject invalid arguments, assert the result.
- Tests: test_unrecognised_reply_escalates, test_invalid_argument_rejected.

## Bug 3: utils.py fails to import below Python 3.12
- Reproduce: on Python 3.10, `import utils` raises SyntaxError.
- Location: utils.py, final print in process_advanced_query.
- Cause: backslash escapes inside an f-string expression.
- Fix: use a plain string, since nothing needed formatting.
- Test: tests/test_difficulty.py imports utils.