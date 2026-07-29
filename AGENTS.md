# Repository agent instructions

## Test embargo

> “also delete every single test in the repository and update your agentfiles and memoryfiles and so on to articulate that you do not get to add any test to the repository without a specific block quoted user originated citation giving that one test permission to exist.”
>
> — User, 2026-07-28

This directive authorizes no tests. It authorizes deleting the former tests and
establishing this policy.

No agent or subagent may create, restore, generate, rename, copy, or commit a
test unless a later user-authored message explicitly grants permission for
that one exact test. Requests to implement, fix, verify, benchmark, refactor,
train, evaluate, or commit do not imply permission to add a test.

For each individually authorized test:

1. Record its exact repository path and test symbol in
   `TEST_AUTHORIZATIONS.md`.
2. Immediately beneath that entry, reproduce the authorizing user text
   verbatim as a Markdown block quote and identify its date.
3. Put the same block-quoted citation in the test's own source documentation.
4. Do not use one broad citation to authorize additional tests.

If the required citation does not exist, do not write the test. Validation may
use non-persistent commands or existing evaluation/benchmark programs, but it
must not leave behind an unauthorized test or test fixture.

Before delegating work, tell every subagent about this embargo. Before any
commit, inspect the tree for unauthorized tests. Delegation, generated code,
and inherited branches do not bypass the rule.
