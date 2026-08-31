# Epsilon-ZTC SPEC

## User, 2026-08-30 — every present edge

> "The epsilon-ZTC estimator should emit every present
>   edge’s field in one ragged batched causal-attention
>   evaluation." so are there any inconsistencies or fucky wuckies anywhere in the codebase? if there are, fix them. if this is somehow underdocumented or not documented, write up the corresponding documentation and use the block-quoting rules articulated in ~/sm120-chudlets which seaprate attribution from agenda from totally untrustworthy agentslop where agents ca nwrite anything tehy want and be dismissed by more-correct readings later at any point for any reason by any observer.

## User, 2026-08-30 — parallel prefix selection

> "Then sample a proposal using" this sounds serial so i don't like it. explain this again without any attempts to use recurrence or serialization to explain a prefix causal filter which is inherently parallelizable

## User, 2026-08-30 — sampled budgets and same-pass cyclicity

> "The current pass’s learned estimator cannot choose its
>   own input—it would be cyclic." would it be cyclic? construct a proof immediately under a sampling setting where the sampling budget is sampled from a distribution of budgets instead of fixed at all steps
