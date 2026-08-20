# Factorized Noise-Task Gradient Tensor Programs

## Scope

The research compiler requires five tensor programs before it requires a new
optimizer class. They operate in scheduler-authored retained coordinates and
do not choose tasks, roles, phases, routes, or execution order. The H3 trainer
can compose them later without coupling this algebra to one optimizer or model.

The implementation is in codec/factorized_noise_task_gradient.py.

## 1. Task-cover basis

task_cover_basis maps the finite log-SNR schedule into:

- triangular partition-of-unity chart coordinates;
- Fourier coordinates for globally smooth variation;
- scheduler-authored categorical coordinates; and
- the exact first moment of that basis under the semantic target measure.

The proposal distribution does not enter this function. This prevents the
sampling schedule from becoming the objective.

## 2. Predictable control variate

predictable_control_variate implements

\[
\widehat g
=
{d\nu\over dp}(g-b(c))
+\mathbb E_\nu b(c).
\]

The current estimate reads coefficients accumulated strictly before the
current draw. Current normal equations construct only the returned next state.
This enforces filtration discipline structurally. Gradient rows are retained
role coordinates; a trainer owns their projection from and lift back to the
semantic parameter block.

## 3. Factorized matrix geometry

factorized_matrix_geometry uses the exact layer identity

\[
\nabla_W\ell=\delta h^\top
\]

to form chart-indexed input and output Kronecker factors after fixed
accelerator-affordable projections. It diagonalizes the mass-weighted aggregate
only to define a candidate common basis. Per-chart off-diagonal energy is the
neutral CPC rejection measurement; no endpoint band is privileged.

## 4. Quotient-state transport

transport_quotient_statistics applies the covector and quadratic-form laws

\[
m'=T^{-\top}m,\qquad
S'=T^{-\top}ST^{-1},\qquad
M'=T^{-\top}MT^{-1}.
\]

The compiler must call it whenever a retained quotient chart is regauged.
States without a valid transport are restarted by trainer policy rather than
silently reused.

## 5. Simultaneous chart trust step

chart_trust_region_step performs a fixed eight-iteration projected dual
program over every supplied linear chart row. It then applies the analytic
global scalar root for all retained low-rank quadratic bounds. The scalar
fallback makes the final update safe even when the finite dual iteration has
not reached its optimum.

All chart rows execute in one fixed tensor call. Violations affect tensor
values, never Python call order. The returned chart values and zero-step
feasibility form the admission metric for the update.

## Deliberately not claimed

These functions do not yet:

- capture per-example H3 gradients;
- choose retained projections or semantic parameter roles;
- implement random-matrix eigenvalue shrinkage;
- mutate FP32 master weights; or
- establish that the factorized update improves an end-to-end trajectory.

Those are trainer and evaluation work. This tranche establishes the formal
algebra they require without introducing a second configuration authority or
an implicit model baseline change.
