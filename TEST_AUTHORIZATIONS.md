# Authorized test ledger

## Governing user directive

> “also delete every single test in the repository and update your agentfiles and memoryfiles and so on to articulate that you do not get to add any test to the repository without a specific block quoted user originated citation giving that one test permission to exist.”
>
> — User, 2026-07-28

This directive authorizes zero tests.

## Individually authorized tests

### 2026-12-22 · Random bytes through CCC and back

`tools/closure_atlas/ccc_laws.cc` · `observations::random_bytes` (end-to-end mode)

> "I’m changing the byte reader in attn_demo. It reads CCC bytes and returns the data and the closure information it can establish."
> define the tokenize function and detokenize funciton in the same header. call them tokenize nad detokenize. write a simple e2e tester which puts random bytes into tokenize then detokenizes them. random bytes must autoencode through ccc tokenizer.
> e2e test generating random bites, slicing them at the middle, adding or deleting a 0-16 number of random bytes, concatenating, then detokenizing. we expect partial matching instead of 0% matching of bytes in -> corrupting ccc bytes -> bytes out.

An entry may be added only after a later user-authored message explicitly
authorizes one exact test. Each entry must name its repository path and test
symbol and reproduce that authorizing message verbatim as a Markdown block
quote. One entry and citation authorize only the named test.
