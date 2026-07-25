"""Aurora -- a leverage-aware spectral optimizer, in the Muon family.

    Alec Dewulf, Dhruv Pai, Li Yang, Ashley Zhang, Ben Keigwin.
    "Aurora: A Leverage-Aware Spectral Optimizer". arXiv:2606.27715, June 2026.
    https://blog.tilderesearch.com/blog/aurora
    reference code: https://github.com/tilde-research/aurora-release (MIT)

WHAT IT IS, mechanically. Muon replaces the raw momentum buffer M with its polar factor
polar(M) = U V^T (the nearest semi-orthogonal matrix), computed by a Newton-Schulz
iteration rather than an SVD. For a TALL matrix -- an MLP up/gate projection, [m, n] with
m > n -- polar(M) is orthonormal in its COLUMNS, and says nothing at all about its ROWS.
The row norms of polar(M) are the square roots of the leverage scores of M, and they can
be arbitrarily non-uniform. Since row i of the weight matrix is neuron i, a row that comes
out of the orthogonalization with a small norm is a neuron that gets a small update; a
neuron that gets a small update keeps its small gradient row; the momentum buffer keeps
its anisotropy; and the neuron is dead for the rest of the run. The paper's claim is that
this is not a rare pathology but a structural property of the polar factor, and that the
fraction of the MLP it kills grows with the expansion factor -- which is exactly the
regime this trunk is in (fused_denseproj_in is [8*dim, dim], aspect ratio 8).

Aurora asks for the same thing Muon asks for, plus one constraint:

    max_U  <G, U>    s.t.   U^T U = I_n   and   ||U_i,:||^2 = n/m  for every row i

i.e. the intersection of the Stiefel manifold with the row-oblique manifold. It is solved
by an alternating iteration: rescale the rows by a diagonal preconditioner D, re-polarize,
look at how far the row norms still are from the target, update D, repeat. The LAST step
is always a polar call, so the returned update is on the Stiefel manifold exactly as
Muon's is -- the row balancing is bought by moving WITHIN the polar factor's fibre, not by
normalizing after it (which would break orthogonality and is what previous row-norm fixes
did). Square and wide matrices get the standard Muon update, unchanged.

THIS FILE IS A PORT OF THE REFERENCE, NOT A RECONSTRUCTION FROM THE PAPER. Where the two
disagree, the reference wins, and the disagreements are written down:

  * the paper's Algorithm 3 damps as D_k <- D_{k-1}^beta . diag(r_k)^(1-beta), an
    EMA-in-log-space between the previous preconditioner and the current row norms. the
    released code instead does D <- D . (target_row_sq / row_sq)^beta, a multiplicative
    correction toward the target with exponent beta, and its README says "default 0.5
    gives undamped square-root steps" -- 0.5 is undamped there because row_sq is a
    SQUARED norm, so the 0.5 power is the square root that makes the correction exact.
    the two schemes agree in fixed point (row norms = sqrt(n/m)) and differ on the path.
    ported: the reference's.
  * the paper writes X_0 <- M / ||M||_F and D_{-1} <- I. the reference initializes
    D <- 1/rownorm(M) directly, i.e. it takes the first row-balancing step before the
    first polar rather than after it. this matters: it is why pp_iterations=2 already
    gives a balanced answer. ported: the reference's.
  * the paper's sqrt(n/m) factor in X~_k is a GLOBAL scalar on the argument of polar(),
    and polar() is invariant to a global positive scale, so it has no effect on the
    returned update. the reference omits it. ported: the reference's (omitted).

DELIBERATE DEVIATIONS FROM THE REFERENCE, all of them non-numeric:

  * the reference's `aurora()` ends with `if not update.isfinite().all(): raise`. that is
    a device-to-host sync on every parameter on every step, which this repo does not put
    in a hot path (see the readme's rule and _sync_if_cuda in loader.py). it is available
    here as `check_finite=True` and is OFF by default. what it was guarding against --
    a NaN gradient -- shows up in the loss on the next step regardless.
  * the reference computes the Nesterov combine as `G.lerp_(momentum, mu)`, which
    OVERWRITES p.grad in place. this trainer's instrumentation reads p.grad after the
    step in some configurations, so the combine is done on a clone. the arithmetic, the
    dtypes and the order of operations are identical; only the destination differs.
  * `state[p]["exp_avg"]` is the momentum buffer, named for Adam's key on purpose:
    mtp_instrumentation.dequantize_optimizer_moment reads that key, and the buffer IS
    the same object (an EMA of the gradient). Aurora has no second moment, so there is
    no `exp_avg_sq`; when `track_update=True` the applied direction is cached under
    `update` and the instrumenter reads that instead of forming m/sqrt(v). see
    mtp_instrumentation.record_optimizer_state.

WHAT IT DOES NOT DO. Aurora is a matrix-shaped update rule; it is meaningless on a vector
or a scalar (there is no polar factor of a bias) and wrong on an embedding table (rows are
tokens, not neurons, and the whole point of the Muon family's split is that embeddings and
the unembedding go to Adam). loader.build_optimizers enforces that; this class refuses
anything that is not 2-D rather than silently reshaping it.
"""
import math

import torch


# the CANS-12 coefficient schedule, verbatim from the reference's polar.py: nine
# Chebyshev-optimized cubic iterations (https://arxiv.org/abs/2506.10935) followed by
# three classic Newton-Schulz (1.5, -0.5) iterations. the numbers are a fitted schedule --
# they are not derivable from anything here and must not be "tidied".
CANS12 = (
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
    (1.5, -0.5),
    (1.5, -0.5),
)

# the reference's spectral-norm guard inside polar(). it is 1e-7 there and it is NOT the
# same constant as Aurora's row-norm floor even though both happen to be 1e-7; they are
# separate because they guard different divisions.
POLAR_NORM_EPS = 1e-7


def polar(G):
    """Approximate the polar factor U V^T of G = U S V^T, via CANS-12 Newton-Schulz.

    Runs in fp32 regardless of G's dtype and returns fp32. Transposes tall inputs so the
    Gram matrix formed inside the iteration is the SMALL one (n x n, not m x m) -- for the
    [8*dim, dim] MLP matrices this is a 64x reduction in the cost of every one of the 24
    matmuls, and it is why the transpose is in the reference rather than being a nicety.
    """
    assert G.ndim >= 2
    X = G.to(torch.float32)
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    # the iteration converges to the polar factor only for spectral norm <= 1, and the
    # Frobenius norm is the cheap upper bound on it.
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + POLAR_NORM_EPS)
    for a, b in CANS12:
        A = X @ X.mT
        X = a * X + b * A @ X
    return X.mT if tall else X


def aurora_direction(update, pp_iterations=2, pp_beta=0.5, eps=1e-7, row_balance=True):
    """momentum buffer -> the update direction Aurora steps along.

    Everything between the Nesterov combine and the write to the weight: the leverage-
    uniform polar for tall matrices, the plain Muon polar for square/wide ones, and the
    spectral aspect-ratio scale. Pure and free of host syncs, so it is the piece that is
    handed to torch.compile.

    `row_balance=False` IS MUON. it drops the tall-matrix branch entirely, leaving
    polar(M) and the aspect scale -- which is the whole of the Muon update, and is the
    thing arXiv:2606.27715 says kills neurons. it is here because the paper's claim is a
    CONTRAST and a contrast needs both arms: without it this trainer can only compare
    Aurora against Adam, which answers a different question. it is exposed as
    optimizer="muon" and is the ablation, not a recommendation.

    Returns fp32 with the same shape as `update`.
    """
    m, n = update.size(-2), update.size(-1)
    if m <= n or not row_balance:
        # square/wide: there is no row-leverage problem to fix -- an m <= n polar factor
        # is orthonormal in its ROWS -- so this is Muon, exactly. (and with
        # row_balance=False, so is the tall case: that is the point of the flag.)
        out = polar(update)
    else:
        G32 = update.to(torch.float32)
        target_row_sq = n / m
        # D starts at 1/||row||, which is the first balancing step taken BEFORE the first
        # polar. see the header: this is the reference's initialization, not the paper's.
        row_norm = G32.norm(dim=-1, keepdim=True).clamp(min=eps)
        D = 1.0 / row_norm
        for k in range(pp_iterations):
            out = polar(D * G32)
            if k < pp_iterations - 1:
                # how far the row norms of the CURRENT polar factor are from sqrt(n/m),
                # in squared units; the pp_beta power turns that into the next
                # preconditioner. beta = 0.5 makes the correction exact (undamped).
                row_sq = out.pow(2).sum(dim=-1, keepdim=True).clamp(min=eps * eps)
                D = D * (target_row_sq / row_sq).pow(pp_beta)
    # Muon's convention: the update's RMS is made shape-independent so one lr transfers
    # across aspect ratios. sqrt(max(1, m/n)).
    #
    # this one line is the whole of what constrains how this function compiles, and the
    # failure it causes is delayed, so it is worth being precise about. `update.size(-2)`
    # is a SymInt under dynamic shapes, `m / n` is then a SymFloat, and both `** 0.5` and
    # math.sqrt on it produce a non-Tensor float -- which torch 2.5.1's dynamo rejects
    # outright under fullgraph=True ("torch.* op returned non-Tensor float").
    #
    # WHEN THAT BITES: not on the first compile, which specializes on concrete sizes and
    # succeeds. it bites on the SECOND DISTINCT MATRIX SHAPE, when dynamo's automatic-
    # dynamic kicks in on recompile -- i.e. on every real model, since a trunk block has
    # square attention projections, a tall MLP in and a wide MLP out. dynamic=False turns
    # automatic-dynamic off, the sizes stay concrete ints, the scalar constant-folds, and
    # the function traces to one graph per shape. an optimizer sees a fixed set of
    # parameter shapes for the life of a run, so that is the correct setting rather than
    # a workaround. tests/test_aurora.py pins both halves.
    return out * math.sqrt(max(1, m / n))


class Aurora(torch.optim.Optimizer):
    """Aurora over 2-D weight matrices. See the module header.

    Hyperparameters are the reference's, at the reference's defaults except where noted:

      lr             -- eta. the reference's `aurora(..., eta=)`; 0.05 in its CIFAR MLP.
                        NOT comparable to this trainer's Adam matrix-group lr of 0.02:
                        a Muon-family update has unit RMS by construction, an Adam one
                        does not, so the two lrs are on different scales and a swap that
                        keeps the number is not a controlled comparison.
      weight_decay   -- DEFAULTS TO 0.0 HERE, where the reference defaults to 0.025.
                        deliberate: Hyperparameters.weight_decay is 0 for every arm of
                        this study and the Adam groups apply none, so defaulting Aurora
                        to 0.025 would confound an optimizer swap with a regularization
                        change. set it to 0.025 to run the reference recipe.
      momentum (mu)  -- 0.95, nesterov -- True: the reference's.
      pp_iterations  -- 2. number of (balance, polar) rounds. pp_iterations=1 with the
                        reference's D-initialization is one balancing step and one polar;
                        the paper reports the fixed point is essentially reached at 3.
      pp_beta        -- 0.5, i.e. undamped.

    `row_balance=False` turns this class into MUON -- the same momentum, the same polar,
    the same aspect scale, and none of the leverage correction. it is the ablation the
    paper's central claim is stated against ("Muon kills a fraction of MLP neurons and
    Aurora does not"), and without it this trainer could only ever compare Aurora to
    Adam, which is a different question. loader exposes it as optimizer="muon".

    `track_update=True` caches the applied direction in state so the group instrumenter
    has something to report in place of Adam's m/sqrt(v); it costs one fp32 tensor per
    parameter and is off by default.
    """

    def __init__(self, params, lr=0.05, weight_decay=0.0, momentum=0.95, nesterov=True,
                 pp_iterations=2, pp_beta=0.5, eps=1e-7, check_finite=False,
                 track_update=False, compile=False, row_balance=True):
        if lr <= 0.0:
            raise ValueError(f"lr must be positive, got {lr}")
        if not 0.0 < momentum < 1.0:
            raise ValueError(f"momentum must be in (0, 1), got {momentum}")
        if pp_iterations < 1:
            raise ValueError(f"pp_iterations must be >= 1, got {pp_iterations}")
        if pp_beta <= 0.0:
            raise ValueError(f"pp_beta must be positive, got {pp_beta}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay,
                                      momentum=momentum, nesterov=nesterov,
                                      pp_iterations=pp_iterations, pp_beta=pp_beta,
                                      eps=eps, row_balance=bool(row_balance)))
        # the 2-D check is at CONSTRUCTION, once, not per step: a hot path in this repo
        # does not inspect shapes, and "which optimizer owns which parameter" is a
        # question that is answered when the ensemble is built or never.
        for pg in self.param_groups:
            for p in pg["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Aurora governs 2-D weight matrices only, got shape "
                        f"{tuple(p.shape)}. embeddings, the unembedding, norms, gates, "
                        f"biases, scalars and >2-D codebooks belong in the AdamW half of "
                        f"the split -- see loader.build_optimizers.")
        self.check_finite = bool(check_finite)
        self.track_update = bool(track_update)
        # `compile` is False, True, or a dict of torch.compile kwargs (so a caller --
        # or a cpu test box with no inductor toolchain -- can say backend="eager").
        # fullgraph=True is asserted rather than hoped for: if a future edit puts a host
        # sync or a data-dependent branch in aurora_direction, this raises at the first
        # step instead of silently falling back to eager and costing a graph break per
        # parameter per step. dynamic=False is NOT optional -- see aurora_direction.
        if compile:
            kw = dict(fullgraph=True, dynamic=False)
            if isinstance(compile, dict):
                kw.update(compile)
            self._direction = torch.compile(aurora_direction, **kw)
        else:
            self._direction = aurora_direction

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for pg in self.param_groups:
            lr, wd = pg["lr"], pg["weight_decay"]
            mu, nesterov = pg["momentum"], pg["nesterov"]
            for p in pg["params"]:
                g = p.grad
                if g is None:
                    continue
                st = self.state[p]
                if "exp_avg" not in st:
                    # zeros_like(p), as the reference's caller-managed buffer is.
                    st["exp_avg"] = torch.zeros_like(p)
                buf = st["exp_avg"]
                # the reference does this in place on p.grad; see the header for why the
                # clone is here. `g.clone()` first so buf.lerp_ sees the same dtype the
                # reference's would.
                scratch = g.clone()
                buf.lerp_(scratch, 1 - mu)
                update = scratch.lerp_(buf, mu) if nesterov else buf.clone()
                update = self._direction(update, pp_iterations=pg["pp_iterations"],
                                         pp_beta=pg["pp_beta"], eps=pg["eps"],
                                         row_balance=pg["row_balance"])
                if self.check_finite and not update.isfinite().all():
                    raise RuntimeError(
                        f"aurora produced a non-finite update for a parameter of shape "
                        f"{tuple(p.shape)}; check the gradients")
                if self.track_update:
                    st["update"] = update
                # decoupled weight decay, then the step.
                if wd != 0.0:
                    p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss
