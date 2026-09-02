# Task-basis source boundary SPEC

## User, 2026-09-01 — eliminate the repository-wide duplicate authorities

> wipe out these bihs. document this previous turn in repo. thereafter i want
> a total elimination of all 16 issues, then the 'additional concrete
> duplications' eliminated as well. there should be a substantial reduction in
> the volume of source code, documentation, 'tests', 'scripts', 'helpers',
> etcetera. this does not entail the removal of features and you and i both
> know it.

## User, 2026-08-31 — products are not transcribed adapters

> are you writing hundreds of lines of code htat could have been *args,
> **kwargs? please fix all struct unloading and repacking pythonslop

> use structural pattern matching where relevant too

## User, 2026-08-31 — one construction, old alternatives deleted

> "the old x still does y" then make it use the new contract and modules or
> subsume it into the current code by replacing all callers with the current
> caller then get rid o the old one. refactoring means recovering capabilities
> then *getting rid of old shit*. we *have to refactor* or our code becomes
> unusable

> why is there a pattern of push and pull instead of using the esingle correct
> construction in one place, deleting all attempts to inline alternatives, and
> settling the issue forever?

## User, 2026-08-30 — eliminate specialized shared semantics

> why or how are there specialized types which exist only for audio and not for other data? what has been inlined or placed at the wrong site of responsibility in the codebase if this happened? who fucked around and what repo rules were violated? how is this to be handled and how are you going to eliminate all duplicated or 'specialized' (never allwoed) code?

## User, 2026-08-26 — no source-kind model path

> "without any rampant excesses in allocation, performance, flops, runtime
> complexity, or multiplicity of specially named and string-typed special
> casing of different chirplet using fields (e.g. the encoder shouldn't have
> an audio document class anywhere in the source at all, since we use
> chirplets for motion, audio, and also wiggling phase pulse scanned
> geometry)"

## User-supplied repository instruction, 2026-08-30 — one row boundary

> Audio chirplets, motion chirplets, pulse-echo chirplets,
> and Haar all lower to the one `PackedBasisRows` relation before model execution. Each row names one explicit
> basis coordinate and carries one H-rank value vector through the shared embedding/unembedding.

## User, 2026-08-30 — selection has two realized operands

> rejection smapling was specified in terms of two things: budget and pdf. a pdf that covers the entire coefficient tensor is complete. a budget which has a scalar value is compelte. that is two fields and if the serialization/morton lowering for representing causally ordered coarse-to-fine ordered coefficients was written at all, there is only one way to impose budgets on inputs. that way of imposing budgets could be a pdf drawn from converting the eps ztc field into a pdf, but any pdf would do, including a uniform pdf.

## User, 2026-08-30 — one parallel ragged edge field

> The epsilon-ZTC estimator should emit every present edge’s field in one ragged batched causal-attention evaluation.

## User, 2026-09-01 — the value-free fine-to-coarse prior

> why not recover these next? 'true pre-read skipping' isn't important as a
> feature when, as noted earlier, we always have our good friend the fine to
> coarse log linear pdf (fine pdf of drop exp higher than coarse, sampled from
> uniformly) for situations where want budgets but don't want an inductive
> bias about 'scales'.

## User, 2026-09-01 — no post-selection source or document forks

> 'duplicated source transport' 'duplicated checkpoint evaluatoin' 'duplicated s tructural match integration module' all of that has to be corrected in turn to avoid even the appearance of forking or cased-by-document tensor operations or data preparation specializations after we have selected coefficients of a certain dimensionality and sparsity pattern from a signal source.

> "  - mandatory enumeration of every configured source member,
>   - a separate catalog-backed selectable PDF producer,
>   - two coequal publisher systems,
>   - splitting every packed layout back into singleton layouts merely to
>     obtain identities." all these gotta go byebye...

## User, 2026-09-01 — external priors are ordinary PDF operands

> "but only the uniform producer
> is presently connected" lets think about how, as a data flow, pdfs which
> need an external prior should be implemented in eval and training. lets also
> think about this in terms of pragmatic and bullheaded 'winner that wins more'
> strategies for writing code instead of tabula rasa blankslateism where we do
> everything ourselves even if it doesn't make sense. is the opus compression
> curve for audio like a pdf? well, not really. but what if we telescope three
> different rate configurations? now it has something a lot like a pdf over a
> space. huh.
> the same is true of mpeg. maybe also of gzip as a 'very stupid prior over
> values'. basically we should *never* be without at least a few different
> priors over how to wipe out coefficients in high dimensional or very large
> signals, and pretending we don't know how to translate other encoders into
> priors is a point of extreme confusion which is more important than 'not
> knowing how to use our eps ztc estimaor field like a prior over probability
> of inclusion of coefficient blocks'

## User, 2026-09-02 — restore the text population from the commit tree

> most critically you refused to enable the text dataset and have no reason
> for this afaict?

> why is there an implementatino boundary instead of reimplementing and
> undisabling things that were in the commit tree and then mangled later?

## User, 2026-09-02 — text is an analytic scene, not a compulsory raster

> text is also not raster ontologically so grow up. you cna describe all text
> rendering applications in terms of coefficeint bases just as well as
> rasterization ,and rasterization to densely materialize then convert a haar
> image sounds stupid and backwards in like 3 ways. reconcile this antinomy by
> recovering the functional behavior of the old text renderer without
> introducing performance pathologies or resolution limits by presuming image
> fine frequency a priori

## User, 2026-09-02 — restore the generic raster-source control population

> there's a third data loader which was specified and apaprently deleted, for
> arbitrary images known only as raster sources, e.g. literally any image ever.
> include this by using one of the canonical datasets for this package (e.g.
> the anime reference datasets) sampled uniformly rather than over a distorted
> a priori selection to ensure that neither text nor dragon curves end up
> 'entangled' in implementation for the coefficient basis, embedding,
> unembedding, etc.
