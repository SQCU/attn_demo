# Claude repository instructions

## Test creation is prohibited by default

> “also delete every single test in the repository and update your agentfiles and memoryfiles and so on to articulate that you do not get to add any test to the repository without a specific block quoted user originated citation giving that one test permission to exist.”
>
> — User, 2026-07-28

This quote grants no test permission. Do not create, restore, generate, copy,
rename, or commit any test unless a later user message explicitly authorizes
that one exact test. Each authorized test must have a separate verbatim
Markdown block-quoted citation in `TEST_AUTHORIZATIONS.md` and in the test's
source documentation. General requests to code, fix, validate, benchmark,
train, evaluate, or commit are not authorization.

Read and follow `AGENTS.md`, `MEMORY.md`, `TEST_AUTHORIZATIONS.md`, and
`docs/representation-ontology-and-metric-authority.md` before changing the
repository or delegating work. The representation-ontology document defines
why a raster is not canonical task truth and why primary error must remain in
the basis the model is trained to emit.
