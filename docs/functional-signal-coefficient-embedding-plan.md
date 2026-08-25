# Functional signal–coefficient–embedding implementation plan

This plan supersedes the orchestration proposed before the [direct sparse Haar producer refactor](direct-sparse-haar-producer-refactor.md), while retaining that document as the numerical and data-plane history of the shared transforms.
Python 3.12 product aliases, structural pattern matching, and module-level generic functions will express source preparation, signal-to-coefficient transformation, measure-to-predicate rejection, embedding, unembedding, and coefficient-to-signal reconstruction as construction-time compositions over caller-owned arenas.
Every public step consumes an immutable operand product and returns the next product plus zero-copy output views, so callers destructure named cases and never manually index representation products while physical tensor addressing remains owned by one shared kernel functional.
The transformer backbone remains ordinary, and existing train/eval entry points demonstrate the same outputs, losses, and performance through the new composition before any nominal wrapper or duplicated implementation is retired.
Thereafter a feature is one typed function or one new composition of existing functions, making addition, ablation, backend specialization, and subagent review smaller, calmer, and locally accountable.
