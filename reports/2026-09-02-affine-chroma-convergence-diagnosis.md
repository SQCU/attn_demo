# Production affine chroma-convergence diagnosis

## Finding

The retained optimized Animatrix run does not show a channel-routing, rank,
precision, normalization-inversion, loss-reduction, or optimizer-state defect.
It shows the expected first-eigenmode dynamics of a two-affine linear
autoencoder trained on strongly correlated, uncentered RGB coefficients.  The
shared scalar population RMS normalizes magnitude but does not center or whiten
the RGB covariance.  Consequently, the dominant luminance-like covariance mode
learns first; the two lower-energy chroma modes remain near their random initial
gain after eleven updates.

This conclusion concerns the production affine map only.  The run also selected
4,096 rows with the configured complete-row PDF and ancestor closure.  Missing
unselected fine coefficients can independently limit rendered edges even after
the affine map converges, so that policy effect must not be diagnosed as an
embedding or unembedding channel defect.

## Exact checkpoint evidence

The evidence is the committed initial, middle (step 6), and final (step 11)
checkpoints under
`runs/sit_haar_animatrix_raster_production_autoembedding_layout_templates_0d163ee7/`.
For each projection family, define the effective map on the three live lanes as
`A = W_unembed[:3, :] @ W_embed[:, :3]` and
`b = W_unembed[:3, :] @ b_embed + b_unembed[:3]`.

### Coarsest family

| checkpoint | effective `A` | `b` | singular values |
| --- | --- | --- | --- |
| initial | `[[-.004068,.029468,.004421],[-.002664,.003702,.005425],[.006885,-.007360,-.024623]]` | `[.035487,-.008287,-.003607]` | `[.034873,.021111,.000883]` |
| step 6 | entries range `.048` to `.104` | `[.082206,.049201,.050317]` | `[.230188,.020784,.011844]` |
| step 11 | `[[.149786,.173480,.132154],[.147547,.162489,.143378],[.147170,.136235,.116272]]` | `[.126363,.104478,.100988]` | `[.438216,.017590,.010991]` |

At step 11 the leading left and right singular vectors have cosine
`.998233` and `.997071` with `[1,1,1]/sqrt(3)`, and the leading singular value
contains `.997765` of squared singular-value mass.

### Refined family

| checkpoint | effective `A` | `b` | singular values |
| --- | --- | --- | --- |
| initial | `[[.000442,.000385,-.005238],[.006879,-.003019,.000871],[.026963,.000777,.021187]]` | `[.042247,-.025919,-.017980]` | `[.034924,.005935,.002557]` |
| step 6 | entries range `.069` to `.105` | `[-.002348,.016035,.012373]` | `[.247570,.015796,.001091]` |
| step 11 | `[[.164035,.149086,.137676],[.154263,.146237,.136562],[.179338,.146815,.169548]]` | `[-.010487,.019092,.010135]` | `[.462597,.019221,.004233]` |

At step 11 the leading-vector luminance cosines are `.998505` and `.998419`,
and the leading singular value contains `.998193` of squared singular-value
mass.  These matrices demonstrate an almost rank-one sum-and-broadcast RGB map,
not grayscale introduced by the raster renderer.

The training trajectory is consistent with that map growth: normalized loss
fell from `1.02145` at update 1 to `.68276` at update 6 and `.41949` at update
11, while evaluation coefficient MSE followed `.129433 -> .074177 -> .038698`.
The leading gains grew substantially and monotonically; the two chroma gains
did not collapse from a previously learned state because they began small.

## Dataflow and optimizer audit

- `src/dnn/modules/task_basis_operations.py` obtains the exact population sigma
  for each row, divides every live lane by that scalar, masks invalid lanes,
  pads the lane vector to hidden rank 512, and applies the shared
  coarsest/refined embedding projection.  Unembedding applies the corresponding
  shared decoder projection and selects lanes `0..C-1` without reordering.
- `src/data/coefficient_population_preconditioning.py` implements exact matching
  `c_in = value / sigma` and `c_out = normalized_value * sigma`.  One scalar RMS
  per statistical class and resolution band cannot whiten a 3-by-3 RGB
  covariance matrix.
- `src/data/task_basis_document_execution.py` measures normalized target and
  output on live lanes before `c_out` and measures task/source values after
  `c_out`; repeated physical-tail lanes are excluded.
- `tools/train_sit_task_basis_autoembedding.py` computes a normalized scalar
  mean per document and then a mean across the 640-document optimizer batch.
  For these fixed-budget RGB documents, this has the same expected mean gradient
  scaling as the earlier scalar mean.
- `tools/task_basis_training_runtime.py` accumulates and updates FP32 masters.
  At step 11 all live encoder columns and decoder rows have changed, Adam first
  and second moments are nonzero FP32 tensors, and updates are not being lost to
  BF16 quantization.  Only three encoder columns and three decoder rows receive
  data gradients because only three lanes are live; that sparsity is expected.
- A three-lane map through hidden rank 512 can have rank three.  The measured
  second and third singular values are nonzero, excluding a hard rank-one or
  channel-aliasing implementation.

The random projections use fan-in 512 although only three padded input lanes
are live, so the initial composed gain is strongly contractive.  That is a real
conditioning cost, but the repository authority explicitly accepts the
independent random production projections.  The historical coefficient
implementation initialized affine biases to zero whereas the current generic
projection uses its standard random bias initialization; the learned
luminance-aligned matrices, rather than bias alone, explain the observed color
behavior.

## Historical cadence and bounded next experiment

The endorsed rapid-fit implementation at
`59fce01b7aa8e2a6c973654eceb5dcebc7dab8d9` used AdamW with the same constant
learning rate `.001`, betas `.9/.95`, epsilon `1e-8`, and zero weight decay, but
stepped after every four-document microbatch.  The current required optimizer
batch is 640 documents, hence it performs 160 times fewer optimizer updates per
document.  Because both objectives are means, the expected gradient of an
individual update is not 160 times smaller; multiplying the learning rate by
160 would therefore have no algebraic justification.

The next configuration-only measurement is a bracket of two otherwise
identical fresh runs at constant learning rates `.002` and `.004`, retaining
`.001` as the baseline.  The bracket is grounded by the stable `.001` trajectory,
the roughly five-update loss halving, and leading singular gains still below
`.47` after eleven updates.  It tests 2x and 4x update displacement without
changing batch semantics or pretending that document cadence is a linear
learning-rate scaling law.

Acceptance must examine all three effective singular values, leading-vector
luminance alignment, normalized loss, and the retained per-image spatial,
gradient, RGB-histogram, and chroma trajectories.  MSE or the leading singular
value alone cannot establish chroma/edge recovery.  The standalone
autoembedding trainer currently reads a constant optimizer learning rate and
does not apply the full trainer's wall-clock one-cycle hook, so a dynamic
schedule is not configuration-only today and is outside this proposed bracket.

## Authority bounds

No identity, tied, pseudoinverse, orthogonal, or source-specific initialization
is proposed.  No channel-specific loss, source-specific model branch, smaller
optimizer batch, or extra model path is proposed.  Replacing scalar population
RMS with centered covariance whitening would change the declared
preconditioning law and requires separate authority; it is not a corrective
patch justified by this audit.  The `.002`/`.004` bracket changes only the
existing optimizer configuration and makes no success claim until its retained
artifacts are evaluated.
