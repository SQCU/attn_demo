# Durable repository memory

## No tests without one-test user authorization

> “also delete every single test in the repository and update your agentfiles and memoryfiles and so on to articulate that you do not get to add any test to the repository without a specific block quoted user originated citation giving that one test permission to exist.”
>
> — User, 2026-07-28

The repository currently has no authorized tests. Never infer test permission
from implementation or verification work. Every future individual test must
have its own explicit user-originated authorization, recorded verbatim as a
Markdown block quote in `TEST_AUTHORIZATIONS.md` and in that test's source
documentation. Without that citation, the test must not exist.

This rule applies equally to primary agents, subagents, generated files,
restored historical files, fixtures, snapshots, and renamed checks.

## Codec data defines training

Every executable trainer was removed while the codec data contract was
rewritten. `src.data.open_source()` now resolves an imported coefficient
producer, and `CoefficientBatch` is the only admitted in-process codec data
document. Future training work must start from that interface; it must not
restore an RGB-first loader or materialize a raster-shaped torch image.

Display conversion is terminal-only through `src.data.export`, which streams
inverse lifting scanlines into CPU arrays or encoded image files.
