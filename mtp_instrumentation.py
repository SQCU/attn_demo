# mtp_instrumentation.py -- per-parameter-group gradient and optimizer-state telemetry.
#
# WHY: the MTP study compared runs by LOSS ALONE, which is exactly what let the
# contaminated-main-loss bug (pgptlformer.py:575, fixed 2026-07-24) hide for four
# commits. loss is one scalar per step summarizing millions of parameters; it cannot
# tell you WHERE the auxiliary objective's gradient went. the actual question -- does
# joint MTP change how the trunk trains -- is a question about gradients and optimizer
# state per part of the trunk, and specifically about the BORROWED decoder blocks,
# because those are the only trunk blocks the MTP head's attention gradient reaches
# directly (everything else only sees it through the shared embedder and unembed).
#
# COST MODEL (read this before enabling it in a timed run):
#   * disabled (grad_instrument_every == 0): the trainer holds `instrumenter = None`
#     and every call site is a python `is not None` test. zero tensor work, zero
#     transfers, zero graph impact. not "cheap" -- zero.
#   * enabled: the trainer builds FusedInstrumentedAdam instead of the default optimizers
#     and every reduction is taken INSIDE that optimizer's compiled kernel, while theta,
#     grad, m and v are already in registers. the instrument makes no second pass over any
#     parameter. results stay ON DEVICE and leave in a SINGLE .cpu() at emit() time --
#     no per-group .item(), no python branch on a tensor value, no cuda synchronize.
#     see bench_instrumentation.py for the measured numbers and the kernel counts.
#   * the one exception is alignment, which is a second BACKWARD rather than a second pass
#     over memory. fusion cannot help it, so it has its own interval (align_every).
#   * if the optimizers are NOT FusedInstrumentedAdam (a bnb Adam8bit run, or a test
#     holding torch.optim.Adam) the original eager path still runs, unchanged and
#     correct, at the original cost.
#
# WHAT IT EMITS. two files per run: `<out_path>` (JSONL, one record per recorded step,
# per-GROUP scalars -- the schema every existing figure reads) and the sidecar
# `<out_path stem>_arrays.npz`, which is the primary record and holds the VECTORS:
#   * per-TENSOR reductions, (n_records, n_tensors, N_ACC), columns ACC_COLUMNS. a group
#     total is a sum of rows, so nothing is lost by keeping both; a depth x step field is
#     available where before there was one line per group.
#   * per-group log2 HISTOGRAMS of |m|, v, |u| and |drift|, (n_records, n_groups, 4, 64).
#     distributions, not three quantiles off them -- the p50/p90/p99 in the JSONL are
#     recovered from these same counts host-side.
#   * per-group count-SKETCHES of the grad / update / drift direction into a fixed
#     64-dimensional basis seeded from the parameter NAME, (n_records, n_groups, 3, 64).
#     identical architecture => identical basis => two runs' directions are comparable in
#     one shared space (angle between arms per group per step), which no norm can express.
# load both with load_run(path); the layout is written into the JSONL header under
# "arrays" so the consumer does not have to guess it.
#
# THE OPTIONAL FAMILIES (each switchable on its own; all default OFF, and OFF means the
# flag is False, no tensor is allocated and no key reaches the jsonl):
#   * drift=True      -- ||theta_t - theta_0|| and its relative form. costs 4 BYTES PER
#     PARAMETER of permanent device memory for the fp32 theta_0 snapshot (bf16 is
#     available and is a bad idea: early drift is small against ||theta_0|| and bf16's
#     8 mantissa bits are the ones being subtracted). in the fused step it is one
#     subtract and one square-sum on a theta the kernel has already loaded.
#   * alignment=True  -- cos(grad_main, grad_mtp) per group, and ||grad_mtp||/||grad_main||.
#     costs A SECOND BACKWARD on aligned steps. requires the trainer to call
#     backward_with_alignment() instead of losses.total().backward() on those steps; the
#     gradient the parameters end up with is the same one, tested. WORKS UNDER DDP -- see
#     backward_with_alignment and _allreduce_align.
#   * quantiles=True  -- the four log2 histograms above, plus p50/p90/p99 of |exp_avg| and
#     exp_avg_sq recovered from them. this REPLACED torch.quantile, which sorts (O(n log n),
#     unfusable) and which additionally had to subsample on a stride to stay under a
#     2**24-element limit -- so the histogram is both cheaper AND strictly more faithful
#     than what it replaced. resolution is the bin width: 2**0.75 = 1.68x for |m| and
#     |u| and |drift|, 2**1.5 = 2.83x for v, improved by log-linear interpolation inside
#     the crossing bin.
#   * effective_step=True -- lr*||update||/||theta||, with the lr read per param_group.
#   * sketch=True     -- the direction sketch. costs ONE BYTE PER PARAMETER of permanent
#     device memory (the int8 sign vector) and one extra strided reduction per sketched
#     quantity; the hash is i mod k precisely so that no index tensor has to be
#     materialized or read. see _sketch.
#   * stable_rank=True -- ||A||_F^2 / ||A||_2^2 per 2D weight for the update and the drift:
#     is the auxiliary objective causing low-rank or high-rank adaptation. two matvecs per
#     2D weight per step, against a power iterate persisted across steps. the priciest of
#     the fused families, hence rank_every.
#
# BITSANDBYTES: the trainer's matrix/scalar optimizers are bnb.optim.Adam8bit, whose
# exp_avg/exp_avg_sq are 8-bit blockwise-quantized ("state1"/"state2" + "absmax1"/
# "absmax2" + "qmap1"/"qmap2"). reading those bytes as if they were values would
# produce plausible-looking garbage, so this module does not: it dequantizes through
# bitsandbytes' own dequantize_blockwise, and if the state does not have the shape it
# expects it RAISES instead of guessing. bitsandbytes does not install on macos, so the
# bnb branch is exercised on the H200 and the fp32 branch is what the cpu tests cover
# --- run the with-MTP/without-MTP comparison with `instrument_fp32_adam: true` if you
# want the optimizer-state columns to be exact rather than 8-bit-quantized.

import json
import os
import types
import zlib
from collections import OrderedDict

import torch

EPS = 1e-8

GROUP_ORDER = (
    "embedding",           # shared token embedding: MTP CE reaches it via the head's anchor rows
    "unembed",             # shared tokenpicker_head: MTP CE reaches it directly
    "encoder",             # T5 encoder stack: MTP gradient can only arrive via cross-attention
    "decoder_borrowed",    # THE experiment: decoder blocks whose K/V the head borrows
    "decoder_other",       # every other decoder block, as the control
    "mtp_head",            # the head itself
)


def _strip_wrappers(name):
    for prefix in ("module.", "_orig_mod."):
        while name.startswith(prefix):
            name = name[len(prefix):]
    return name


def classify_param(name, borrow_layers):
    """parameter name -> group name. pure function so the partition is testable without
    a model."""
    n = _strip_wrappers(name)
    if n.startswith("what_the_embedder_doin."):
        return "embedding"
    if n.startswith("tokenpicker_head.") or n.startswith("chatbot_tokenpicker_head."):
        return "unembed"
    if n.startswith("mtp_head."):
        return "mtp_head"
    if n.startswith("encoder."):
        return "encoder"
    if n.startswith("decoder."):
        layer = int(n.split(".", 2)[1])
        return "decoder_borrowed" if layer in borrow_layers else "decoder_other"
    if n.startswith("lambdaformer."):
        return "decoder_other"   # AR mode: one stack, no borrow contrast to draw
    raise KeyError(f"unclassified parameter {name!r}: add it to classify_param or the "
                   f"groups no longer partition the model")


def build_param_groups(model, borrow_layers=None):
    """OrderedDict group -> [(name, param)], covering every parameter exactly once.

    the partition is asserted, not assumed: a group scheme that silently drops or
    double-counts parameters produces per-group norms that do not add up to the total,
    which is the failure mode that makes this entire instrument useless."""
    if borrow_layers is None:
        head = getattr(model, "mtp_head", None)
        borrow_layers = set(getattr(head, "borrow_layers", ()) or ())
    borrow_layers = set(borrow_layers)
    groups = OrderedDict((g, []) for g in GROUP_ORDER)
    seen = {}
    for name, p in model.named_parameters():
        g = classify_param(name, borrow_layers)
        assert id(p) not in seen, (
            f"parameter {name!r} is the same tensor as {seen[id(p)]!r}; shared "
            f"parameters would be counted in two groups")
        seen[id(p)] = name
        groups[g].append((name, p))
    total = sum(len(v) for v in groups.values())
    assert total == len(list(model.named_parameters())), \
        f"groups hold {total} parameters, model has {len(list(model.named_parameters()))}"
    return OrderedDict((g, v) for g, v in groups.items() if v)


# ---------------------------------------------------------------------------------
# bitsandbytes 8-bit state
# ---------------------------------------------------------------------------------

def dequantize_optimizer_moment(state, which):
    """(exp_avg | exp_avg_sq) for one parameter, as a real-valued tensor.

    fp32/fp16 torch.optim.Adam stores them directly. bnb.optim.Adam8bit stores
    state1/state2 as int8 plus per-block absmax and a 256-entry quantization map; the
    value is qmap[byte] * absmax[block]. we call bitsandbytes' own
    dequantize_blockwise rather than reimplementing its codebook.

    raises rather than returning something plausible-but-wrong if the state is neither
    shape -- an instrument that lies is worse than no instrument."""
    key = "exp_avg" if which == 1 else "exp_avg_sq"
    if key in state:
        return state[key]
    qk, ak, mk = f"state{which}", f"absmax{which}", f"qmap{which}"
    if qk in state:
        moment = state[qk]
        # bnb only QUANTIZES tensors above `min_8bit_size` (4096 elements by default).
        # anything smaller -- every norm weight, gate, bias and learned scalar in this
        # model -- keeps ordinary fp32 state stored under the SAME `state1`/`state2`
        # keys, with no absmax/qmap beside it. the first version of this function read
        # "state1 present, absmax1 absent" as "the non-blockwise 8-bit path" and raised,
        # which meant an instrumented run on real hardware died on the first small
        # parameter it met. discovered by running it on an H200; the cpu suite could not
        # reach this code at all, because bitsandbytes requires CUDA to import.
        # so: branch on DTYPE, which is the thing that actually distinguishes them.
        if moment.dtype != torch.uint8:
            return moment
        if ak not in state or mk not in state:
            raise NotImplementedError(
                f"optimizer state has a uint8 {qk!r} but not {ak!r}/{mk!r}: this looks "
                f"like bitsandbytes' non-blockwise 8-bit path (max/new_max), which this "
                f"module does not decode. run with instrument_fp32_adam=true.")
        import bitsandbytes.functional as bnbF
        return bnbF.dequantize_blockwise(moment, absmax=state[ak], code=state[mk])
    raise NotImplementedError(
        f"cannot read moment {which} from optimizer state with keys {sorted(state)}; "
        f"refusing to interpret quantized bytes as values. "
        f"run with instrument_fp32_adam=true for an exact comparison.")


# ---------------------------------------------------------------------------------
# deferred scalar logging (one async transfer, consumed one step late)
# ---------------------------------------------------------------------------------

# DeferredScalarLog USED TO LIVE HERE. it does not any more.
#
# the trunk grew its own implementation of the same idea, with the same name, at the same
# time -- `loader.DeferredScalarLog`. two implementations of one mechanism is how they
# drift: this one had the cuda Event that makes the deferred read correct, the trunk's had
# the better home and the call sites. they are reconciled into ONE, in loader.py, carrying
# this one's semantics (event-synchronized read, named keys, drain()). import it from
# there:
#
#     from loader import DeferredScalarLog
#
# loader.py is importable without a gpu, so that costs a test nothing.


# ---------------------------------------------------------------------------------
# the instrument
# ---------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------
# the fused optimizer: Adam in source, torch.compile'd, with the telemetry reductions
# taken while theta / grad / m / v are already in registers.
# ---------------------------------------------------------------------------------
#
# WHY THIS EXISTS. every metric here is MEMORY-bound, not compute-bound. an Adam step
# already reads theta, grad, m, v and writes theta, m, v. the original instrument then
# made a SECOND pass over all of it (and drift a third, and quantiles a SORT), which is
# pure extra bandwidth for arithmetic that is free once the values are loaded. writing
# Adam in source and compiling it lets inductor put every reduction in the SAME kernel as
# the update: extra FLOPs on data already in registers instead of extra traffic.
#
# WHAT IT IS NOT: a faster Adam, or a new algorithm. the update is torch.optim.Adam's,
# formula for formula, and test_fused_adam_matches_torch_adam_trajectory holds it to the
# same parameter trajectory over several steps.
#
# WHAT IT EMITS -- and this is the part that is not just a speed story. because the
# reductions are free-ish, they are not collapsed to one scalar per group. a scalar per
# group per step cannot distinguish two runs that adapt completely different subspaces at
# the same gradient norm. so the accumulators are VECTORS:
#
#   * PER TENSOR, not per group. every reduction is already computed per tensor before
#     being summed; the sum is simply not taken. `encoder` is ~40 tensors indexed by
#     depth, so every series is a depth x step field rather than a line. group totals are
#     recovered by summing the rows, which costs nothing and keeps the old JSONL schema.
#   * FULL HISTOGRAMS of |m|, v, |u| and |theta - theta_0|, per group, as bin counts --
#     the distribution itself, not three quantiles off it. (p50/p90/p99 are still written
#     into the JSONL, recovered host-side from those same counts, because the existing
#     figures read them; the counts are the primary record.)
#   * A COUNT-SKETCH of the direction of grad, update and drift, per group, into a fixed
#     k-dimensional basis seeded from the PARAMETER NAME. identical architecture in both
#     arms => identical basis => the two runs' directions are directly comparable in one
#     low-dimensional space: angle between arms per group per step, trajectory geometry,
#     divergence over training. none of which a norm can express.
#   * STABLE RANK per 2D weight, ||A||_F^2 / ||A||_2^2, for the update and the drift --
#     a structural number ("how is this group adapting") rather than a magnitude ("how
#     much"). the spectral norm comes from ONE power iteration per step against an
#     iterate persisted across steps, so it tracks rather than being recomputed.
#
# everything above is accumulated on device and leaves in the SAME single transfer at
# emit(). the per-group scalars go to the JSONL; the vectors go to a sidecar .npz beside
# it (see GroupInstrumenter.emit / load_run).

# ---- the per-tensor accumulator layout -------------------------------------------
# one (n_tensors, N_ACC) fp32 tensor lives on the device for the whole run; the fused
# step writes its rows; ONE transfer at emit() reads it.
ACC_GRAD_SQ, ACC_M_SQ, ACC_V_SQ, ACC_U_SQ, ACC_U_ABS = 0, 1, 2, 3, 4
ACC_THETA_SQ, ACC_DRIFT_SQ, ACC_LRU_SQ, ACC_LR_NUMEL = 5, 6, 7, 8
ACC_SIGMA_U, ACC_SIGMA_D = 9, 10
N_ACC = 11
ACC_COLUMNS = ("grad_sq", "m_sq", "v_sq", "u_sq", "u_abs", "theta_sq", "drift_sq",
               "lru_sq", "lr_numel", "sigma_u", "sigma_d")

# ---- histogram bins, fixed at import and documented ------------------------------
# a data-dependent bin range would need a host round trip to choose, so the range is
# fixed. bins are log2-spaced and the bin index is ARITHMETIC -- (log2|x| - LO) * scale,
# clamped -- so there is no searchsorted and no sort, and it fuses into the kernel that
# already holds m and v.
#   |exp_avg|, |update|, |drift| : log2 in [-44, +4) over 64 bins = 0.75 log2/bin
#   exp_avg_sq                   : log2 in [-88, +8) over 64 bins = 1.50 log2/bin
# v is roughly m squared, hence twice the span at twice the bin width. exact zeros and
# anything below 2**LO land in bin 0; anything at or above 2**HI lands in the last bin,
# so a quantile recovered from either edge bin is a BOUND and is visibly equal to 2**LO
# or 2**HI.
HIST_BINS = 64
HIST_LO = (-44.0, -88.0, -44.0, -44.0)     # per stat, in the HIST_STATS order below
HIST_HI = (4.0, 8.0, 4.0, 4.0)
HIST_STATS = ("exp_avg_abs", "exp_avg_sq", "update_abs", "drift_abs")
# the sketched directions, in the order they are stored
SKETCH_STATS = ("grad", "update", "drift")
SKETCH_DIM = 64


HIST_PRIVATE_ROWS = 1024
HIST_PRIVATE_MIN = HIST_PRIVATE_ROWS * 8


def _log_hist(x, lo, hi, nbins, rows=HIST_PRIVATE_ROWS):
    """counts of |x| in `nbins` log2-spaced bins over [2**lo, 2**hi).

    PRIVATIZED, and that is not a detail. the obvious version -- one bin index per element
    and one scatter_add into a 64-entry histogram -- has EVERY thread on the device
    contending for one of 64 addresses, and it measures 8.7 ms for 2**24 elements on an
    H200 against 0.06 ms for merely reading them: 145x the cost of the read, and it was
    what made an early version of the enabled path 2.2x instead of 1.1x. scattering into
    1024 private rows first and summing them afterwards spreads the atomics over 65536
    addresses and measures 0.494 ms for the same input -- 18x faster, and BIT-IDENTICAL
    counts (asserted in tests). torch.histc is comparable (0.451 ms) but is an aten
    fallback with its own edge convention; bincount is 0.864 ms. this stays in torch ops
    that inductor can schedule beside the update."""
    xf = x.reshape(-1)
    n = xf.numel()
    scale = nbins / (hi - lo)
    dev = x.device

    def _idx(t):
        return ((t.abs().log2() - lo) * scale).clamp_(0, nbins - 1).to(torch.int64)

    R = rows if n >= HIST_PRIVATE_MIN else 1
    nf = (n // R) * R
    i = _idx(xf[:nf]).view(R, -1)
    priv = torch.zeros(R, nbins, device=dev, dtype=torch.float32)
    out = priv.scatter_add_(1, i, torch.ones_like(i, dtype=torch.float32)).sum(0)
    if nf < n:
        j = _idx(xf[nf:])
        tail = torch.zeros(nbins, device=dev, dtype=torch.float32)
        out = out + tail.scatter_add_(0, j, torch.ones_like(j, dtype=torch.float32))
    return out


def _sketch(x, signs, k):
    """count-sketch of a flattened tensor into k buckets: sum of s_i * x_i over the
    elements hashed to each bucket.

    THE HASH IS `i % k`, WHICH IS WHY THIS IS FREE. a general count-sketch needs a
    materialized hash index (8 bytes per parameter, read every step) and a scatter_add;
    with h(i) = i mod k the sketch is exactly a strided sum, i.e. a reshape to (-1, k)
    and a reduction over dim 0 -- an ordinary fusible reduction with no index tensor at
    all. the random SIGNS are what carry the Johnson-Lindenstrauss property (unbiasedness
    of <Sx, Sy> needs only E[s_i s_j] = 0 for i != j, whatever the hash does), and they
    are stored as int8 -- one byte per parameter, cast in-register.

    the tail (fewer than k elements) folds into the low buckets rather than being dropped;
    it is the same tail in both arms because the shapes are the same."""
    xf = x.reshape(-1)
    n = xf.numel()
    nf = (n // k) * k
    if nf:
        out = (xf[:nf].view(-1, k) * signs[:nf].view(-1, k).to(xf.dtype)).sum(0)
    else:
        out = torch.zeros(k, device=x.device, dtype=xf.dtype)
    if nf < n:
        tail = xf[nf:] * signs[nf:].to(xf.dtype)
        out = torch.cat([out[:n - nf] + tail, out[n - nf:]])
    return out


def _power_sigma(A, vec):
    """one power iteration on a 2D A against an iterate persisted from the previous step.

    returns (sigma_estimate, next_iterate). one iteration per step is enough BECAUSE the
    iterate is not restarted: the update matrix changes slowly, so `vec` tracks its top
    right singular vector instead of chasing it from random. two matvecs, O(numel) flops,
    no materialized matrix beyond A itself."""
    w = A @ vec
    z = w @ A
    nz, nw = z.norm(), w.norm()
    return nz / (nw + EPS), z / (nz + EPS)


def _fused_adam_body(params, grads, exp_avgs, exp_avg_sqs, theta0s, signs, pvec_u,
                     pvec_d, gidx, n_groups, lr, step_t, beta1, beta2, eps, weight_decay,
                     collect, want_drift, want_eff, want_hist, want_sketch, want_rank):
    """one Adam step over one param_group, plus every reduction the instrument wants.

    `collect` and every `want_*` are PYTHON bools, so dynamo specializes one graph per
    enabled configuration instead of branching on a tensor per step (which would be a host
    sync). the accumulators are returned FUNCTIONALLY -- nothing is scattered into a live
    buffer in here -- so inductor is free to fuse the reductions back into the kernel that
    does the update."""
    fp = torch.float32
    bc1 = 1.0 - torch.pow(torch.as_tensor(beta1, dtype=step_t.dtype,
                                          device=step_t.device), step_t)
    bc2s = (1.0 - torch.pow(torch.as_tensor(beta2, dtype=step_t.dtype,
                                            device=step_t.device), step_t)).sqrt()
    step_size = (lr / bc1).to(fp)
    bc2s = bc2s.to(fp)

    zero = torch.zeros((), device=lr.device, dtype=fp)
    rows = []
    hist = [[None] * len(HIST_STATS) for _ in range(n_groups)]
    sk = [[None] * len(SKETCH_STATS) for _ in range(n_groups)]

    def _bump(store, k, j, val):
        store[k][j] = val if store[k][j] is None else store[k][j] + val

    for i, p in enumerate(params):
        g, m, v = grads[i], exp_avgs[i], exp_avg_sqs[i]
        if weight_decay:
            g = g + weight_decay * p
        m.lerp_(g, 1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        sv = v.sqrt()
        # THE ACTUAL UPDATE, formula for formula torch.optim.Adam:
        #     denom = sqrt(v)/sqrt(bc2) + eps ; theta -= (lr/bc1) * m / denom
        p.sub_(step_size * m / (sv / bc2s + eps))
        if not collect:
            continue
        k = gidx[i]
        # `u` is the REPORTED update direction, m/(sqrt(v)+eps), deliberately WITHOUT the
        # bias correction: that is the definition the pre-fusion instrument emitted and
        # every existing figure is drawn against. it costs one extra divide per element on
        # values already in registers -- the flops-for-bandwidth trade this file is for.
        gf, mf, vf = g.to(fp), m.to(fp), v.to(fp)
        uf = mf / (sv.to(fp) + eps)
        row = [zero] * N_ACC
        row[ACC_GRAD_SQ] = (gf * gf).sum()
        row[ACC_M_SQ] = (mf * mf).sum()
        row[ACC_V_SQ] = (vf * vf).sum()
        row[ACC_U_SQ] = (uf * uf).sum()
        row[ACC_U_ABS] = uf.abs().sum()
        d = None
        if want_drift:
            d = p.to(fp) - theta0s[i]
            row[ACC_DRIFT_SQ] = (d * d).sum()
        if want_eff:
            pf = p.to(fp)
            row[ACC_THETA_SQ] = (pf * pf).sum()
            row[ACC_LRU_SQ] = (lr.to(fp) ** 2) * row[ACC_U_SQ]
            row[ACC_LR_NUMEL] = lr.to(fp) * float(p.numel())
        if want_hist:
            _bump(hist, k, 0, _log_hist(mf, HIST_LO[0], HIST_HI[0], HIST_BINS))
            _bump(hist, k, 1, _log_hist(vf, HIST_LO[1], HIST_HI[1], HIST_BINS))
            _bump(hist, k, 2, _log_hist(uf, HIST_LO[2], HIST_HI[2], HIST_BINS))
            if d is not None:
                _bump(hist, k, 3, _log_hist(d, HIST_LO[3], HIST_HI[3], HIST_BINS))
        if want_sketch:
            s = signs[i]
            _bump(sk, k, 0, _sketch(gf, s, SKETCH_DIM))
            _bump(sk, k, 1, _sketch(uf, s, SKETCH_DIM))
            if d is not None:
                _bump(sk, k, 2, _sketch(d, s, SKETCH_DIM))
        if want_rank and p.dim() == 2:
            su, nvu = _power_sigma(uf, pvec_u[i])
            pvec_u[i].copy_(nvu)
            row[ACC_SIGMA_U] = su
            if d is not None:
                sd, nvd = _power_sigma(d, pvec_d[i])
                pvec_d[i].copy_(nvd)
                row[ACC_SIGMA_D] = sd
        rows.append(torch.stack(row))

    if not collect:
        return None, None, None
    zb = torch.zeros(HIST_BINS, device=lr.device, dtype=fp)
    zs = torch.zeros(SKETCH_DIM, device=lr.device, dtype=fp)
    return (torch.stack(rows),
            torch.stack([torch.stack([zb if c is None else c for c in r]) for r in hist])
            if want_hist else None,
            torch.stack([torch.stack([zs if c is None else c for c in r]) for r in sk])
            if want_sketch else None)


class MetricSink:
    """the device-side accumulators the fused optimizer writes into.

    one per GroupInstrumenter, shared by every optimizer in the ensemble, because the
    METRIC partition (embedding / encoder / decoder_borrowed / ...) and the OPTIMIZER
    partition (embedding / unembed / matrices / scalars) are different partitions of the
    same parameters, and a metric group can straddle two optimizers."""

    def __init__(self, tensors, n_groups, device, theta0=None, drift=False,
                 effective_step=False, hist=False, sketch=False, rank=False):
        # tensors: [(name, param, group_index)] in the emitted row order
        self.tensor_names = [n for n, _, _ in tensors]
        self.group_index = [k for _, _, k in tensors]
        self.n_groups = int(n_groups)
        self.row_of = {id(p): i for i, (_, p, _) in enumerate(tensors)}
        self.numels = [p.numel() for _, p, _ in tensors]
        self.shapes = [tuple(p.shape) for _, p, _ in tensors]
        self.drift, self.effective_step = bool(drift), bool(effective_step)
        self.hist, self.sketch, self.rank = bool(hist), bool(sketch), bool(rank)
        self.theta0 = dict(theta0 or {})
        # THE SKETCH BASIS IS SEEDED FROM THE PARAMETER NAME, not from a run seed and not
        # from an enumeration order: two runs with the same architecture then project onto
        # the SAME basis, which is the entire point -- their directions become comparable
        # in one k-dimensional space. generated on the cpu so the basis does not depend on
        # which device the run happens to be on, then moved once. one int8 per parameter.
        self.signs = {}
        if self.sketch:
            for name, p, _ in tensors:
                gen = torch.Generator().manual_seed(zlib.crc32(name.encode()) & 0x7fffffff)
                s = (torch.randint(0, 2, (p.numel(),), generator=gen,
                                   dtype=torch.int8) * 2 - 1)
                self.signs[id(p)] = s.to(p.device)
        # persisted power-iteration iterates, one per 2D tensor per sketched matrix
        self.pvec_u, self.pvec_d = {}, {}
        if self.rank:
            for name, p, _ in tensors:
                if p.dim() != 2:
                    continue
                gen = torch.Generator().manual_seed(zlib.crc32(b"pi:" + name.encode())
                                                    & 0x7fffffff)
                v = torch.randn(p.shape[1], generator=gen)
                v = (v / v.norm()).to(device=p.device, dtype=torch.float32)
                self.pvec_u[id(p)] = v.clone()
                self.pvec_d[id(p)] = v.clone()
        t = len(self.tensor_names)
        self.acc = torch.zeros(t, N_ACC, device=device, dtype=torch.float32)
        self.hist_acc = torch.zeros(n_groups, len(HIST_STATS), HIST_BINS,
                                    device=device) if hist else None
        self.sketch_acc = torch.zeros(n_groups, len(SKETCH_STATS), SKETCH_DIM,
                                      device=device) if sketch else None
        self.armed = False
        self.want = dict(drift=self.drift, eff=self.effective_step, hist=self.hist,
                         sketch=self.sketch, rank=self.rank)

    def arm(self, **overrides):
        """called immediately before the optimizers step, on a recorded step. zeroing is
        three small device kernels; on the unrecorded steps `armed` stays False and the
        fused optimizer runs a graph with no reductions in it at all. `overrides` carries
        the per-step interval knobs (rank_every, sketch_every)."""
        self.acc.zero_()
        if self.hist_acc is not None:
            self.hist_acc.zero_()
        if self.sketch_acc is not None:
            self.sketch_acc.zero_()
        self.want = dict(drift=self.drift, eff=self.effective_step, hist=self.hist,
                         sketch=self.sketch, rank=self.rank)
        self.want.update(overrides)
        self.armed = True

    def add(self, row_ids, acc, h, s):
        self.acc.index_copy_(0, row_ids, acc)
        if h is not None:
            self.hist_acc += h
        if s is not None:
            self.sketch_acc += s


class FusedInstrumentedAdam(torch.optim.Optimizer):
    """fp32 Adam written in source so torch.compile can fuse the telemetry into it.

    identical update to torch.optim.Adam (no amsgrad; weight_decay is the coupled L2 form,
    and this trainer uses none). with no MetricSink attached, or the sink unarmed, the
    compiled body is the bare update and the instrument costs nothing.

    lr and the step counter are passed in as DEVICE TENSORS rather than python floats: the
    scheduler rewrites pg["lr"] every step and the counter increments every step, and
    either as a python scalar would make dynamo recompile the graph every single step."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 compile=True):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      weight_decay=weight_decay))
        self.compiled = bool(compile)
        # A FRESH CODE OBJECT PER OPTIMIZER, and a raised cache limit. dynamo caches
        # compiled variants against the FUNCTION'S CODE OBJECT, which every optimizer in
        # the ensemble would otherwise share: four optimizers x {collect on, collect off}
        # is already 8 entries, which is exactly torch 2.5's default cache_size_limit, and
        # the ninth silently FALLS BACK TO EAGER -- an unfused "fused" optimizer, i.e. the
        # precise failure mode this whole change can have without saying so. measured on
        # the H200 before this line existed: the enabled path hit the limit, dropped to
        # eager, and then tripped the zero-sync check because the eager path is not the
        # path that was designed. `.replace()` mints a distinct code object per instance so
        # the caches cannot collide, and the limit is raised for the want_* variants.
        torch._dynamo.config.cache_size_limit = max(
            64, torch._dynamo.config.cache_size_limit)
        torch._dynamo.config.accumulated_cache_size_limit = max(
            512, getattr(torch._dynamo.config, "accumulated_cache_size_limit", 0))
        body = types.FunctionType(_fused_adam_body.__code__.replace(),
                                  _fused_adam_body.__globals__,
                                  _fused_adam_body.__name__,
                                  _fused_adam_body.__defaults__,
                                  _fused_adam_body.__closure__)
        self._body = torch.compile(body, dynamic=False) if compile else body
        self._sink = None
        self._plan = {}

    def attach_sink(self, sink):
        self._sink = sink
        self._plan = {}

    def _group_plan(self, pg, sink):
        """the per-param-group lists, built once. only p.grad is re-read per step (the
        trainer zeroes with set_to_none=True, so the grad TENSOR changes identity even
        though the parameter set does not)."""
        key = id(pg)
        plan = self._plan.get(key)
        if plan is not None:
            return plan
        params = [p for p in pg["params"] if p.grad is not None]
        dev = params[0].device if params else torch.device("cpu")
        for p in params:
            st = self.state[p]
            if not st:
                st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
        rows = [sink.row_of[id(p)] for p in params] if sink is not None else []
        plan = dict(
            params=params,
            ms=[self.state[p]["exp_avg"] for p in params],
            vs=[self.state[p]["exp_avg_sq"] for p in params],
            theta0=[sink.theta0.get(id(p)) if sink is not None else None for p in params],
            signs=[sink.signs.get(id(p)) if sink is not None else None for p in params],
            pvec_u=[sink.pvec_u.get(id(p)) if sink is not None else None for p in params],
            pvec_d=[sink.pvec_d.get(id(p)) if sink is not None else None for p in params],
            gidx=[sink.group_index[r] for r in rows] if sink is not None else
                 [0] * len(params),
            row_ids=torch.tensor(rows, device=dev, dtype=torch.int64) if rows else None,
            step_t=torch.zeros((), device=dev, dtype=torch.float64),
            lr_t=torch.zeros((), device=dev, dtype=torch.float32),
        )
        self._plan[key] = plan
        return plan

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None, "FusedInstrumentedAdam does not take a closure"
        sink = self._sink
        collect = bool(sink is not None and sink.armed)
        for pg in self.param_groups:
            plan = self._group_plan(pg, sink)
            if not plan["params"]:
                continue
            beta1, beta2 = pg["betas"]
            plan["step_t"] += 1
            plan["lr_t"].fill_(pg["lr"])          # device write, no host sync
            w = sink.want if collect else {}
            acc, h, s = self._body(
                plan["params"], [p.grad for p in plan["params"]], plan["ms"], plan["vs"],
                plan["theta0"], plan["signs"], plan["pvec_u"], plan["pvec_d"],
                plan["gidx"], sink.n_groups if sink is not None else 1,
                plan["lr_t"], plan["step_t"], beta1, beta2, pg["eps"],
                pg["weight_decay"], collect,
                collect and w.get("drift", False), collect and w.get("eff", False),
                collect and w.get("hist", False), collect and w.get("sketch", False),
                collect and w.get("rank", False))
            if collect:
                sink.add(plan["row_ids"], acc, h, s)
        return None


def _hist_quantiles(counts, lo, hi, qs=None):
    """p50/p90/p99 recovered from a log2-spaced histogram, host-side, off the numbers that
    already came over in emit()'s single transfer.

    within the bin holding the crossing the position is interpolated LINEARLY IN LOG2,
    which is the right interpolation for log-spaced bins and is what makes the recovered
    value better than the bin width. bin 0 (underflow / exact zeros) and the last bin
    (overflow) return their own edge -- a bound, visible as such because it is exactly
    2**lo or 2**hi."""
    qs = QUANTILE_Q if qs is None else qs
    n = float(sum(counts))
    if n <= 0:
        return [0.0] * len(qs)
    w = (hi - lo) / len(counts)
    out, cum, i = [], 0.0, 0
    for q in qs:
        target = q * n
        while i < len(counts) - 1 and cum + counts[i] < target:
            cum += counts[i]
            i += 1
        c = counts[i]
        frac = 0.0 if c <= 0 else min(1.0, max(0.0, (target - cum) / c))
        out.append(2.0 ** (lo + w * (i + frac)))
    return out


GRAD_METRICS = ("grad_l2",)
STATE_METRICS = ("exp_avg_l2", "exp_avg_sq_l2", "update_l2", "snr_mean")

# the opt-in families. each is switchable ON ITS OWN because they do not cost the same
# thing: drift costs memory for a theta_0 snapshot, alignment costs a SECOND BACKWARD on
# recorded steps, the sketch costs one int8 per parameter, stable rank costs two matvecs
# per 2D weight. everything except alignment is folded into the fused optimizer step.
DRIFT_METRICS = ("drift_l2", "drift_rel")
RANK_METRICS = ("stable_rank_update", "stable_rank_drift")
ALIGN_METRICS = ("grad_main_l2", "grad_mtp_l2", "grad_cos_main_mtp", "grad_ratio_mtp_main")
QUANTILE_METRICS = ("exp_avg_abs_p50", "exp_avg_abs_p90", "exp_avg_abs_p99",
                    "exp_avg_sq_p50", "exp_avg_sq_p90", "exp_avg_sq_p99")
EFFSTEP_METRICS = ("param_l2", "lr_mean", "eff_step")

QUANTILE_Q = (0.5, 0.9, 0.99)
# torch.quantile refuses inputs above 2**24 elements. staying an octave under that keeps
# the sort itself cheap as well; above the limit the group is subsampled on a FIXED
# STRIDE computed once in __init__ from the (static) group numel -- deterministic, no
# rng, no per-step branch on a tensor value.
QUANTILE_MAX_ELEMS = 1 << 23


class GroupInstrumenter:
    """per-group gradient and Adam-state telemetry, emitted as JSONL.

    usage in a trainer:
        inst = GroupInstrumenter(model, optimizers, out_path=..., every=50)
        ...
        if inst is not None and inst.should_record(step):
            inst.record_gradients(step, phase="pre_clip")
        opt.step()
        if inst is not None and inst.should_record(step):
            inst.record_optimizer_state(step)
            inst.emit(step, extra=loss_scalars)
    """

    def __init__(self, model, optimizers, out_path, every=50, run_name="", meta=None,
                 drift=False, alignment=False, quantiles=False, effective_step=False,
                 drift_dtype=torch.float32, quantile_max_elems=QUANTILE_MAX_ELEMS,
                 mtp_aux_key="mtp", grad_accum_steps=1, borrow_layers=None,
                 align_every=1, ddp_world_size=1, master=True,
                 sketch=False, stable_rank=False, sketch_every=1, rank_every=1):
        assert every > 0, "construct GroupInstrumenter only when it is enabled"
        # BORROW LAYERS MUST BE PASSED EXPLICITLY ON THE BASELINE ARM. build_param_groups
        # defaults to reading them off model.mtp_head, and a run with no head therefore
        # has NO decoder_borrowed group at all -- every decoder block falls into
        # decoder_other and the one contrast this whole instrument exists to draw cannot
        # be drawn, because the two files do not even share a partition. the trainer
        # passes the treatment arm's borrow_layers to both arms; the header records them
        # so the analysis can refuse to compare two runs that partitioned differently.
        self.borrow_layers = sorted(borrow_layers) if borrow_layers is not None else \
            sorted(set(getattr(getattr(model, "mtp_head", None), "borrow_layers", ()) or ()))
        self.groups = build_param_groups(model, borrow_layers=set(self.borrow_layers))
        self.group_names = list(self.groups.keys())
        self.optimizers = list(optimizers)
        self.every = int(every)
        self.out_path = out_path
        self.run_name = run_name
        self.meta = dict(meta or {})
        self.meta.setdefault("groups", {g: sum(p.numel() for _, p in v)
                                        for g, v in self.groups.items()})
        self.drift = bool(drift)
        self.alignment = bool(alignment)
        self.quantiles = bool(quantiles)
        self.effective_step = bool(effective_step)
        self.sketch = bool(sketch)
        self.stable_rank = bool(stable_rank)
        # the two structural families get their own intervals for the same reason
        # alignment does: they are the ones whose cost is not obviously ~0, so they are
        # separable in a measurement rather than bundled into one number.
        self.sketch_every = max(1, int(sketch_every))
        self.rank_every = max(1, int(rank_every))
        self.mtp_aux_key = mtp_aux_key
        # ALIGNMENT GETS ITS OWN INTERVAL. it is the one family fusion cannot help: it is a
        # second BACKWARD, not a second pass over memory, so it costs what a backward costs
        # no matter how the reductions are expressed. `align_every` counts RECORDED steps,
        # so every=1, align_every=10 gives the cheap metrics on every step and the cosine
        # on every tenth -- which is the configuration this module is built for.
        self.align_every = max(1, int(align_every))
        self.ddp_world_size = int(ddp_world_size)
        self.master = bool(master)
        # the alignment accumulators sum over grad-accumulation micro-steps, i.e. they are
        # PRE-normalization, while record_gradients runs after the trainer's
        # `p.grad /= train_accumulation_steps`. dividing the two component norms by the
        # same factor puts grad_main_l2/grad_mtp_l2 on the same scale as grad_l2. the
        # cosine and the ratio are scale-invariant and unaffected either way.
        self.grad_accum_steps = float(grad_accum_steps)
        self._param_to_opt = {}
        self._param_to_pg = {}
        for opt in self.optimizers:
            for pg in opt.param_groups:
                for p in pg["params"]:
                    self._param_to_opt[id(p)] = opt
                    # the param_group DICT, not its lr: schedulers rewrite pg["lr"] in
                    # place every step, so the lr must be read at record time or the
                    # effective-step column reports the lr the run started with.
                    self._param_to_pg[id(p)] = pg
        # device-side staging: rows accumulated per recorded step, transferred once.
        self._pending = {}

        # -- (a) theta_0 snapshot ------------------------------------------------------
        # WHERE IT LIVES: on the parameters' own device, in `drift_dtype` (fp32 by
        # default). the alternative -- pinned host memory -- would make every recorded
        # step move the whole snapshot across pcie, which is the one thing this module
        # is built not to do; and a bf16 snapshot cancels catastrophically early in
        # training, when ||theta_t - theta_0|| is small against ||theta_0|| and bf16's
        # 8 mantissa bits are exactly the bits being subtracted away. cost is stated in
        # the readme: 4 bytes per parameter of extra DEVICE memory, permanently.
        self._theta0 = None
        self._theta0_l2 = None
        self._theta0_by_id = {}
        if self.drift:
            self._theta0 = {g: [p.detach().to(drift_dtype).clone()
                                for _, p in self.groups[g]] for g in self.group_names}
            for g in self.group_names:
                for (_, p), t in zip(self.groups[g], self._theta0[g]):
                    self._theta0_by_id[id(p)] = t
            # ONE sync, at construction, off the hot path: the header carries ||theta_0||
            # so drift_rel is reconstructible from the file without the snapshot.
            self._theta0_l2 = {
                g: float(torch.stack([t.to(torch.float32).pow(2).sum()
                                      for t in ts]).sum().sqrt()
                         if ts else torch.zeros(()))
                for g, ts in self._theta0.items()}

        # -- (c) quantile subsample stride, computed once from static group sizes -------
        self._q_stride = {}
        if self.quantiles:
            for g in self.group_names:
                n = sum(p.numel() for _, p in self.groups[g])
                self._q_stride[g] = max(1, -(-n // int(quantile_max_elems)))

        # -- (b) alignment accumulators (summed across grad-accumulation micro-steps) ---
        self._align = None
        self._grad_phase = "pre_clip"

        # -- THE FUSED PATH -------------------------------------------------------------
        # if every optimizer in the ensemble is a FusedInstrumentedAdam and it owns every
        # parameter, the reductions are taken inside the optimizer's own kernel and this
        # object never makes a second pass over grads or moments at all. otherwise (bnb
        # Adam8bit, plain torch.optim.Adam) the original eager path below still runs,
        # unchanged, so a non-instrumented bnb run and the existing tests keep working.
        self._sink = None
        self._tensors = [(n, p, gi) for gi, g in enumerate(self.group_names)
                         for n, p in self.groups[g]]
        covered = all(id(p) in self._param_to_opt for _, p, _ in self._tensors)
        if covered and self.optimizers and \
                all(isinstance(o, FusedInstrumentedAdam) for o in self.optimizers):
            self._sink = MetricSink(
                self._tensors, len(self.group_names), self._ref_device(),
                theta0=self._theta0_by_id, drift=self.drift,
                effective_step=self.effective_step, hist=self.quantiles,
                sketch=self.sketch, rank=self.stable_rank)
            for o in self.optimizers:
                o.attach_sink(self._sink)
        else:
            assert not (self.sketch or self.stable_rank), (
                "sketch and stable_rank exist only in the fused optimizer path; build the "
                "run with FusedInstrumentedAdam (loader: grad_instrument_every > 0) or "
                "switch them off")
        # the sidecar arrays, accumulated host-side and flushed to .npz
        self._npz_path = os.path.splitext(out_path)[0] + "_arrays.npz"
        self._arrays = {k: [] for k in ("step", "tensor_acc", "hist", "sketch")}
        self._npz_dirty = False

        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        header = {"record": "header", "run": run_name,
                  "group_order": self.group_names,
                  "borrow_layers": self.borrow_layers,
                  "grad_metrics": list(GRAD_METRICS),
                  "state_metrics": list(STATE_METRICS),
                  "optional_metrics": {
                      "drift": list(DRIFT_METRICS) if self.drift else [],
                      "alignment": list(ALIGN_METRICS) if self.alignment else [],
                      "quantiles": list(QUANTILE_METRICS) if self.quantiles else [],
                      "effective_step": list(EFFSTEP_METRICS) if self.effective_step else [],
                      "stable_rank": list(RANK_METRICS) if self.stable_rank else [],
                  },
                  "fused": self._sink is not None,
                  **self.meta}
        if self.drift:
            header["theta0_l2"] = self._theta0_l2
            header["drift_dtype"] = str(drift_dtype).replace("torch.", "")
        if self.quantiles:
            header["quantile_q"] = list(QUANTILE_Q)
            header["quantile_stride"] = dict(self._q_stride)
        if self.alignment:
            header["alignment_mtp_key"] = mtp_aux_key
            header["align_every"] = self.align_every
        if self._sink is not None:
            # THE LAYOUT OF THE SIDECAR, written down so the consumer never has to guess.
            header["arrays"] = {
                "path": os.path.basename(self._npz_path),
                "tensor_names": self._sink.tensor_names,
                "tensor_group": self._sink.group_index,
                "tensor_numel": self._sink.numels,
                "tensor_shape": [list(s) for s in self._sink.shapes],
                "tensor_acc_columns": list(ACC_COLUMNS),
                "tensor_acc_shape": ["n_records", len(self._sink.tensor_names), N_ACC],
                "hist_stats": list(HIST_STATS),
                "hist_bins": HIST_BINS,
                "hist_log2_lo": list(HIST_LO),
                "hist_log2_hi": list(HIST_HI),
                "hist_shape": ["n_records", len(self.group_names), len(HIST_STATS),
                               HIST_BINS],
                "sketch_stats": list(SKETCH_STATS),
                "sketch_dim": SKETCH_DIM,
                "sketch_shape": ["n_records", len(self.group_names), len(SKETCH_STATS),
                                 SKETCH_DIM],
                "sketch_seed": "crc32(parameter name); hash h(i)=i mod k, signs +-1",
                "sketch_every": self.sketch_every,
                "rank_every": self.rank_every,
            }
        if self.master:
            with open(self.out_path, "w") as fh:
                fh.write(json.dumps(header) + "\n")

    def should_record(self, step):
        return (step % self.every) == 0

    def should_align(self, step):
        """alignment's own interval, counted in RECORDED steps."""
        return self.alignment and self.should_record(step) and \
            ((step // self.every) % self.align_every) == 0

    # -- gradients -----------------------------------------------------------------

    def record_gradients(self, step, phase="pre_clip"):
        """per-group grad L2, and the point at which the fused optimizer is ARMED.

        called immediately before opt.step(). on the fused path the gradient norm is taken
        inside the optimizer's own kernel from the same p.grad this would have read, so
        there is nothing to do here but arm the sink; on the eager path it is one
        torch._foreach_norm per group. no sync either way."""
        self._grad_phase = phase
        if self._sink is not None:
            self._sink.arm(sketch=self.sketch and self._on(step, self.sketch_every),
                           rank=self.stable_rank and self._on(step, self.rank_every))
            self._stage_alignment()
            return
        norms = []
        for g in self.group_names:
            grads = [p.grad for _, p in self.groups[g] if p.grad is not None]
            if grads:
                per = torch._foreach_norm(grads)
                norms.append(torch.linalg.vector_norm(torch.stack(per)))
            else:
                norms.append(torch.zeros((), device=self._ref_device()))
        self._pending[f"grad::{phase}"] = torch.stack(norms)
        # the alignment rows are finalized HERE, against the same p.grad the norms above
        # were taken from, so grad_main + grad_mtp == grad exactly.
        self._stage_alignment()

    def _on(self, step, k):
        """is this recorded step one of every k-th recorded steps?"""
        return ((step // self.every) % max(1, int(k))) == 0

    def _ref_device(self):
        for g in self.group_names:
            if self.groups[g]:
                return self.groups[g][0][1].device
        return torch.device("cpu")

    # -- (b) gradient alignment ------------------------------------------------------

    def backward_with_alignment(self, losses, retain_graph=False):
        """drop-in replacement for `losses.total().backward()` ON RECORDED STEPS ONLY.

        the decisive measurement for "is the auxiliary task helping or fighting the
        trunk" is cos(grad_main, grad_mtp) per group, and it is only obtainable by
        separating the two backwards. so:

            g_main = autograd.grad(main + non-mtp aux, params, retain_graph=True)
            g_mtp  = autograd.grad(alpha * mtp,        params)
            p.grad += g_main + g_mtp

        the sum is what the parameter sees, so the instrumented step trains the same way
        the uninstrumented one does (tested to 1e-5 relative in
        test_alignment_backward_matches_plain_total_backward -- if it did not, the whole
        with/without comparison would be void).

        NOTE ON THE MAIN SIDE. the split is two backwards, not three, so any NON-mtp
        auxiliary term (z-loss) rides with `main`. that is stated rather than hidden:
        the cosine is cos(grad(main + z), grad(alpha*mtp)), and z's coefficient is 1e-4.
        a three-way split would cost a third backward for a term nobody is asking about.

        NOTE ON DDP. autograd.grad() does not run the AccumulateGrad hooks DDP installs,
        so a split backward would skip the gradient all-reduce. under ddp this therefore
        takes a different route to the same numbers: the TRAINING backward is the ordinary
        losses.total().backward() (hooks fire, DDP all-reduces p.grad, training is
        untouched), and autograd.grad is used only to obtain the mtp component for the
        metric. that component is rank-local while p.grad is rank-averaged, so it is
        all-reduced in _stage_alignment -- see there for why the tensors and not just the
        scalars.

        returns True if the split was taken, False if the bundle has no mtp term (in
        which case a plain total().backward() was done and no alignment row is staged --
        this is the BASELINE arm, and it must not crash).
        """
        assert self.alignment, ("alignment is switched off; call losses.total().backward() "
                                "directly rather than paying for a second backward whose "
                                "result is then dropped")
        mtp_side = None
        aux = getattr(losses, "aux", {}) or {}
        term_w = aux.get(self.mtp_aux_key)
        if term_w is not None and term_w[0] is not None and term_w[1]:
            mtp_side = term_w[1] * term_w[0]
        if mtp_side is None:
            losses.total().backward(retain_graph=retain_graph)
            return False

        main_side = losses.main
        assert main_side is not None, "no main loss; there is nothing to align against"
        for name, (term, weight) in aux.items():
            if name == self.mtp_aux_key or term is None or not weight:
                continue
            main_side = main_side + weight * term

        params = [p for g in self.group_names for _, p in self.groups[g] if p.requires_grad]

        if self.ddp_world_size > 1:
            # UNDER DDP THE TRAINING BACKWARD IS THE ORDINARY ONE. autograd.grad() does not
            # fire the AccumulateGrad hooks DDP installs, so a split backward would skip
            # the all-reduce and desync the ranks. so: take the mtp component with
            # autograd.grad FOR THE METRIC ONLY, then run total().backward() exactly as an
            # uninstrumented run does -- hooks fire, DDP all-reduces p.grad, and the
            # TRAINING IS BIT-FOR-BIT UNTOUCHED by the instrument. the reconciliation of
            # the rank-local mtp component against the rank-averaged p.grad happens in
            # _stage_alignment; see the algebra there.
            # THE TRAINING BACKWARD GOES FIRST, and it is the ordinary one. taking the
            # metric's autograd.grad first was measured to perturb DDP intermittently:
            # with find_unused_parameters the reducer decides what is used by walking the
            # graph when the backward starts, and a prior traversal of the same graph made
            # the embedding's reduced gradient come out different on roughly one run in
            # five (||g_mtp||/||g_main|| 0.312 against a single-rank 0.221 -- not fp32
            # noise, a different gradient). ordering the ordinary backward first leaves
            # DDP looking at exactly what an uninstrumented run gives it; the metric pass
            # then reads the retained graph and touches nothing DDP owns.
            losses.total().backward(retain_graph=True)
            g_mtp = torch.autograd.grad(mtp_side, params, retain_graph=retain_graph,
                                        allow_unused=True)
            g_main = [None] * len(params)
        else:
            g_main = torch.autograd.grad(main_side, params, retain_graph=True,
                                         allow_unused=True)
            g_mtp = torch.autograd.grad(mtp_side, params, retain_graph=retain_graph,
                                        allow_unused=True)

        # ACCUMULATE THE MTP COMPONENT, NOT ITS PER-MICRO-STEP STATISTICS. under gradient
        # accumulation the gradient that is actually applied is the SUM over micro-steps,
        # and cos(sum a_i, sum b_i) is not any function of the per-micro-step dots and
        # norms -- the first version of this accumulated sum-of-squares and reported a
        # cosine of gradients no optimizer ever saw (caught by the triangle-inequality
        # check in test_alignment_backward_matches_plain_total_backward).
        #
        # only ONE extra buffer is kept, not two: the combined gradient already lands in
        # p.grad, so main = p.grad - mtp is recovered by subtraction at record time. cost
        # is 4 bytes per parameter, allocated on the recorded step and freed at the end of
        # record_gradients -- not permanently, unlike the drift snapshot.
        if self._align is None:
            self._align = {}
        for p, b in zip(params, g_mtp):
            if b is None:
                continue
            cur = self._align.get(id(p))
            b32 = b.detach().to(torch.float32)
            self._align[id(p)] = b32 if cur is None else cur + b32

        for p, a, b in zip(params, g_main, g_mtp):
            if self.ddp_world_size > 1:
                break            # p.grad came from the ordinary backward above
            if a is None and b is None:
                continue
            contrib = a if b is None else (b if a is None else a + b)
            if p.grad is None:
                p.grad = contrib.detach().clone()
            else:
                p.grad.add_(contrib.detach())
        return True

    def _allreduce_align(self):
        """average the accumulated mtp gradient component across ranks, so that the group
        cosine equals the one a single-rank run over the union batch would report.

        WHY THE TENSORS AND NOT JUST THE SCALARS. the tempting cheap version is to compute
        <a_r,b_r>, ||a_r||^2, ||b_r||^2 per rank and SUM those three scalars. it does not
        give the right answer, and the algebra says so in one line: DDP leaves each rank
        holding the AVERAGED total gradient ghat = mean_r g_r, so the global mtp component
        is bhat = mean_r b_r and

            ||bhat||^2 = (1/R^2) * sum_{r,s} <b_r, b_s>

        which needs the CROSS terms r != s. sum_r ||b_r||^2 is only the diagonal, and the
        two differ by exactly the between-rank agreement -- the very thing a cosine is
        measuring. so a scalar all-reduce reports cos of a gradient no optimizer ever saw,
        which is the same class of error the per-micro-step accumulation bug was.
        (<ghat, bhat> alone WOULD be scalar-reducible, since ghat is already replicated;
        it is ||bhat||^2 that is not.)

        the honest fix is one all-reduce of the mtp component itself, coalesced into a
        single flat buffer: model-sized traffic, once per ALIGNED step (align_every
        recorded steps, i.e. once in every*align_every training steps), against DDP's own
        model-sized all-reduce every step. after it, every rank holds identical bhat and
        ghat, so the three scalars are computed locally and no further collective is
        needed."""
        import torch.distributed as dist
        keys = sorted(self._align)
        flat = torch._utils._flatten_dense_tensors([self._align[k] for k in keys])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat /= self.ddp_world_size
        for k, t in zip(keys, torch._utils._unflatten_dense_tensors(
                flat, [self._align[k] for k in keys])):
            self._align[k].copy_(t)

    def _stage_alignment(self):
        """per-group cos(grad_main, grad_mtp) and ||grad_mtp||/||grad_main||, from the
        gradients that are actually applied. called from record_gradients, i.e. AFTER the
        trainer's `p.grad /= train_accumulation_steps`, so the stored mtp component is
        divided by the same factor and main = p.grad - mtp holds exactly."""
        if not self._align:
            self._align = None
            return
        if self.ddp_world_size > 1:
            self._allreduce_align()
        k = self.grad_accum_steps
        cos, ratio, mn, tn = [], [], [], []
        for g in self.group_names:
            dot = torch.zeros((), device=self._ref_device(), dtype=torch.float32)
            msq = torch.zeros_like(dot)
            tsq = torch.zeros_like(dot)
            for _, p in self.groups[g]:
                b = self._align.get(id(p))
                # one branch covers "gradient in one side but not the other": a parameter
                # the mtp graph never touched contributes a zero vector to grad_mtp and
                # its full p.grad to grad_main, which is what the group cosine wants.
                if b is None:
                    if p.grad is not None:
                        msq = msq + p.grad.to(torch.float32).pow(2).sum()
                    continue
                b = b / k
                a = (p.grad.to(torch.float32) - b) if p.grad is not None else -b
                msq = msq + a.pow(2).sum()
                tsq = tsq + b.pow(2).sum()
                dot = dot + (a * b).sum()
            a_n = msq.clamp(min=0).sqrt()
            b_n = tsq.clamp(min=0).sqrt()
            mn.append(a_n)
            tn.append(b_n)
            # EPS-guarded rather than nan. a group the auxiliary gradient never reaches has
            # ||grad_mtp|| == 0, and a nan there would poison every plot and every
            # is-finite assertion downstream; 0.0 sitting next to a 0.0 norm says exactly
            # what happened. the RATIO's guard is the weaker one: mtp_head has
            # ||grad_main|| == 0 by construction (the main CE does not reach it), so its
            # ratio is 1/EPS-limited garbage -- read grad_main_l2 beside it, and note that
            # the plotter drops ratio points whose grad_main_l2 is zero.
            cos.append(dot / (a_n * b_n + EPS))
            ratio.append(b_n / (a_n + EPS))
        self._pending["align::grad_main_l2"] = torch.stack(mn)
        self._pending["align::grad_mtp_l2"] = torch.stack(tn)
        self._pending["align::grad_cos_main_mtp"] = torch.stack(cos)
        self._pending["align::grad_ratio_mtp_main"] = torch.stack(ratio)
        self._align = None       # the extra gradient buffer is freed here

    # -- optimizer state -----------------------------------------------------------

    def record_optimizer_state(self, step):
        """per-group ||exp_avg||, ||exp_avg_sq||, ||m/(sqrt(v)+eps)|| (the effective
        update direction magnitude), and mean elementwise |m|/(sqrt(v)+eps) -- the
        signal-to-noise ratio Adam actually steps on. all on device."""
        if self._sink is not None:
            return self._stage_from_sink()
        dev = self._ref_device()
        rows = {m: [] for m in STATE_METRICS}
        drows = {m: [] for m in DRIFT_METRICS}
        qrows = {m: [] for m in QUANTILE_METRICS}
        erows = {m: [] for m in EFFSTEP_METRICS}
        zero = lambda: torch.zeros((), device=dev, dtype=torch.float32)
        for g in self.group_names:
            m_sq, v_sq, u_sq, snr_sum = zero(), zero(), zero(), zero()
            d_sq, t_sq, lru_sq = zero(), zero(), zero()
            lr_weighted, lr_count, count = 0.0, 0, 0
            q_m, q_v = [], []
            stride = self._q_stride.get(g, 1)
            theta0 = self._theta0[g] if self.drift else None
            for i, (_, p) in enumerate(self.groups[g]):
                # -- (a) drift and (d) ||theta||: parameter-side, so they are computed
                # BEFORE the "no optimizer state" continue below.
                if self.drift:
                    d_sq = d_sq + (p.detach().to(theta0[i].dtype) - theta0[i]) \
                        .to(torch.float32).pow(2).sum()
                if self.effective_step:
                    t_sq = t_sq + p.detach().to(torch.float32).pow(2).sum()
                opt = self._param_to_opt.get(id(p))
                if opt is None:
                    continue
                st = opt.state.get(p, None)
                if not st:
                    continue
                m = dequantize_optimizer_moment(st, 1).to(torch.float32)
                v = dequantize_optimizer_moment(st, 2).to(torch.float32)
                u = m / (v.clamp(min=0).sqrt() + EPS)
                m_sq = m_sq + m.pow(2).sum()
                v_sq = v_sq + v.pow(2).sum()
                u_sq = u_sq + u.pow(2).sum()
                snr_sum = snr_sum + u.abs().sum()
                count += p.numel()
                if self.quantiles:
                    q_m.append(m.reshape(-1)[::stride].abs())
                    q_v.append(v.reshape(-1)[::stride])
                if self.effective_step:
                    # (d) the lr is READ HERE, per param_group, not assumed global: this
                    # trainer runs four optimizers at four different lrs and one group can
                    # straddle two of them (embedding at 0.3 vs matrices at 0.02). the
                    # numerator is ||lr .* u||, i.e. each parameter's update scaled by ITS
                    # OWN lr -- a single group lr would be wrong by 15x here.
                    lr = float(self._param_to_pg[id(p)]["lr"])
                    lru_sq = lru_sq + (lr * lr) * u.pow(2).sum()
                    lr_weighted += lr * p.numel()
                    lr_count += p.numel()
            denom = max(count, 1)
            rows["exp_avg_l2"].append(m_sq.sqrt())
            rows["exp_avg_sq_l2"].append(v_sq.sqrt())
            rows["update_l2"].append(u_sq.sqrt())
            rows["snr_mean"].append(snr_sum / denom)
            if self.drift:
                drows["drift_l2"].append(d_sq.sqrt())
                drows["drift_rel"].append(
                    d_sq.sqrt() / max(self._theta0_l2[g], EPS))
            if self.effective_step:
                erows["param_l2"].append(t_sq.sqrt())
                erows["lr_mean"].append(torch.full((), lr_weighted / max(lr_count, 1),
                                                   device=dev, dtype=torch.float32))
                erows["eff_step"].append(lru_sq.sqrt() / (t_sq.sqrt() + EPS))
            if self.quantiles:
                qm = self._quantiles(q_m, dev)
                qv = self._quantiles(q_v, dev)
                for j, tag in enumerate(("p50", "p90", "p99")):
                    qrows[f"exp_avg_abs_{tag}"].append(qm[j])
                    qrows[f"exp_avg_sq_{tag}"].append(qv[j])
        for m in STATE_METRICS:
            self._pending[f"state::{m}"] = torch.stack(rows[m])
        if self.drift:
            for m in DRIFT_METRICS:
                self._pending[f"drift::{m}"] = torch.stack(drows[m])
        if self.effective_step:
            for m in EFFSTEP_METRICS:
                self._pending[f"eff::{m}"] = torch.stack(erows[m])
        if self.quantiles:
            for m in QUANTILE_METRICS:
                self._pending[f"quant::{m}"] = torch.stack(qrows[m])

    def _quantiles(self, chunks, dev):
        """p50/p90/p99 of a group's values, staying on device.

        a norm collapses the exact thing the m/v distribution is being read for -- whether
        MTP changes WHICH parameters adapt, not how much in aggregate -- so the quantiles
        are computed on the values themselves. torch.quantile refuses inputs over 2**24
        elements, so groups above the configured limit are subsampled on a fixed stride
        (chosen once in __init__ from the group's static numel), which is deterministic
        and needs no host round trip."""
        if not chunks:
            return [torch.zeros((), device=dev, dtype=torch.float32)] * 3
        flat = torch.cat(chunks) if len(chunks) > 1 else chunks[0]
        q = torch.quantile(flat, torch.tensor(QUANTILE_Q, device=dev,
                                              dtype=flat.dtype))
        return [q[0], q[1], q[2]]

    # -- the fused path: nothing to recompute, just take the accumulators --------------

    def _stage_from_sink(self):
        """the fused optimizer already summed everything into the sink while theta/g/m/v
        were in registers. this stages the LIVE accumulator tensors -- they are read by
        emit()'s cat on the same stream before the next arm() zeroes them, so no copy is
        needed and no second pass over any parameter happens here at all."""
        s = self._sink
        self._pending["vec::acc"] = s.acc
        if s.hist_acc is not None:
            self._pending["vec::hist"] = s.hist_acc
        if s.sketch_acc is not None:
            self._pending["vec::sketch"] = s.sketch_acc
        s.armed = False

    def _rollup(self, A, H):
        """per-group scalars from the per-tensor accumulator, host-side, after the single
        transfer. this is a sum over ~130 rows of 11 floats -- the group totals are a
        by-product of keeping the per-tensor vector, not an extra device pass."""
        G = len(self.group_names)
        gi = torch.tensor(self._sink.group_index, dtype=torch.long)
        S = torch.zeros(G, N_ACC).index_add_(0, gi, A)
        numel = torch.zeros(G).index_add_(
            0, gi, torch.tensor(self._sink.numels, dtype=torch.float32)).clamp(min=1)
        out = {f"grad::{self._grad_phase}": S[:, ACC_GRAD_SQ].sqrt().tolist(),
               "state::exp_avg_l2": S[:, ACC_M_SQ].sqrt().tolist(),
               "state::exp_avg_sq_l2": S[:, ACC_V_SQ].sqrt().tolist(),
               "state::update_l2": S[:, ACC_U_SQ].sqrt().tolist(),
               "state::snr_mean": (S[:, ACC_U_ABS] / numel).tolist()}
        if self.drift:
            d = S[:, ACC_DRIFT_SQ].sqrt()
            out["drift::drift_l2"] = d.tolist()
            out["drift::drift_rel"] = [float(x) / max(self._theta0_l2[g], EPS)
                                       for x, g in zip(d, self.group_names)]
        if self.effective_step:
            t = S[:, ACC_THETA_SQ].sqrt()
            out["eff::param_l2"] = t.tolist()
            out["eff::lr_mean"] = (S[:, ACC_LR_NUMEL] / numel).tolist()
            out["eff::eff_step"] = (S[:, ACC_LRU_SQ].sqrt() / (t + EPS)).tolist()
        if self.stable_rank and float(A[:, ACC_SIGMA_U].abs().sum()) > 0:
            # ||A||_F^2 / ||A||_2^2 is a PER-TENSOR quantity; the npz keeps it per tensor.
            # the JSONL column is the plain mean over the group's 2D weights, which is a
            # summary and is labelled as one.
            for col, sig, key in ((ACC_U_SQ, ACC_SIGMA_U, "stable_rank_update"),
                                  (ACC_DRIFT_SQ, ACC_SIGMA_D, "stable_rank_drift")):
                vals = [[] for _ in range(G)]
                for r, k in enumerate(self._sink.group_index):
                    s2 = float(A[r, sig]) ** 2
                    if s2 > 0:
                        vals[k].append(float(A[r, col]) / s2)
                out[f"rank::{key}"] = [sum(v) / len(v) if v else 0.0 for v in vals]
        if H is not None:
            for j, name in ((0, "exp_avg_abs"), (1, "exp_avg_sq")):
                qs = [_hist_quantiles(H[k, j].tolist(), HIST_LO[j], HIST_HI[j])
                      for k in range(G)]
                for t, tag in enumerate(("p50", "p90", "p99")):
                    out[f"quant::{name}_{tag}"] = [q[t] for q in qs]
        return out

    def flush_arrays(self):
        """rewrite the sidecar .npz. called every 50 records and at close(); the file is
        small enough (a few MB for a 2000-step run) that a whole rewrite is cheaper than
        any appending format worth the dependency."""
        if not self._npz_dirty or not self.master:
            return
        import numpy as np
        payload = {"step": np.asarray(self._arrays["step"], dtype=np.int64)}
        for k in ("tensor_acc", "hist", "sketch"):
            if self._arrays[k]:
                payload[k] = np.stack(self._arrays[k])
        payload["tensor_names"] = np.asarray(self._sink.tensor_names)
        payload["tensor_group"] = np.asarray(self._sink.group_index, dtype=np.int64)
        payload["tensor_numel"] = np.asarray(self._sink.numels, dtype=np.int64)
        payload["group_order"] = np.asarray(self.group_names)
        payload["acc_columns"] = np.asarray(list(ACC_COLUMNS))
        payload["hist_stats"] = np.asarray(list(HIST_STATS))
        payload["hist_log2_lo"] = np.asarray(HIST_LO, dtype=np.float64)
        payload["hist_log2_hi"] = np.asarray(HIST_HI, dtype=np.float64)
        payload["sketch_stats"] = np.asarray(list(SKETCH_STATS))
        np.savez_compressed(self._npz_path, **payload)
        self._npz_dirty = False

    def close(self):
        self.flush_arrays()

    # -- emit ----------------------------------------------------------------------

    def emit(self, step, extra=None):
        """ONE device->host transfer of everything staged for this step, then a JSONL
        line. extra: name -> 0-dim device tensor (e.g. the loss bundle scalars); it is
        stacked into the same transfer rather than .item()-ed separately."""
        if not self._pending:
            return None
        extra = dict(extra or {})
        keys = sorted(self._pending)
        widths = [self._pending[k].numel() for k in keys]
        shapes = [tuple(self._pending[k].shape) for k in keys]
        flat = [self._pending[k].reshape(-1).to(torch.float32) for k in keys]
        extra_keys = sorted(extra)
        for k in extra_keys:
            flat.append(torch.as_tensor(extra[k]).detach().to(torch.float32).reshape(1))
        host = torch.cat(flat).cpu()             # <-- the single transfer
        self._pending = {}

        out, vecs, off = {}, {}, 0
        for k, w, sh in zip(keys, widths, shapes):
            seg = host[off:off + w]
            off += w
            if k.startswith("vec::"):
                vecs[k[5:]] = seg.reshape(sh)
            else:
                out[k] = seg.tolist()
        if "acc" in vecs:
            # the vectors go to the sidecar; the per-group scalars the JSONL has always
            # carried are rolled up from the same numbers, so the two files agree by
            # construction rather than by a second measurement.
            self._arrays["step"].append(int(step))
            self._arrays["tensor_acc"].append(vecs["acc"].numpy())
            if "hist" in vecs:
                self._arrays["hist"].append(vecs["hist"].numpy())
            if "sketch" in vecs:
                self._arrays["sketch"].append(vecs["sketch"].numpy())
            self._npz_dirty = True
            if len(self._arrays["step"]) % 50 == 0:
                self.flush_arrays()
            out.update(self._rollup(vecs["acc"], vecs.get("hist")))
        keys = sorted(out)
        extras = {}
        for k in extra_keys:
            extras[k] = float(host[off])
            off += 1

        rec = {"record": "step", "step": int(step), "run": self.run_name, "groups": {}}
        grad_key = next((k for k in keys if k.startswith("grad::")), None)
        if grad_key is not None:
            gl = out[grad_key]
            total = float(sum(x * x for x in gl)) ** 0.5
            rec["grad_total_l2"] = total
            rec["grad_phase"] = grad_key.split("::", 1)[1]
            # this trainer does not clip; the ratio is reported as exactly 1.0 rather
            # than invented. if clipping is ever added, record a "post_clip" phase too.
            rec["clip_ratio"] = 1.0
        for i, g in enumerate(self.group_names):
            entry = {}
            if grad_key is not None:
                entry["grad_l2"] = out[grad_key][i]
                entry["grad_share"] = (out[grad_key][i] / total) if total > 0 else 0.0
            # every other staged row is "<family>::<metric>" over the same group order,
            # so the optional families need no per-family code here and a family that is
            # switched off contributes no key at all.
            for k in keys:
                if k is grad_key or k.startswith("grad::"):
                    continue
                entry[k.split("::", 1)[1]] = out[k][i]
            rec["groups"][g] = entry
        rec["losses"] = extras
        if self.master:
            with open(self.out_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        return rec


def load_run(path):
    """(header, [step records], arrays) -- the JSONL plus the sidecar .npz if there is one.

    `arrays` is the npz mapping, or {} when the run was not fused. its shapes are
    documented in the header under "arrays":
        tensor_acc  (n_records, n_tensors, N_ACC)   columns = ACC_COLUMNS
        hist        (n_records, n_groups, 4, 64)    stats   = HIST_STATS, log2-spaced
        sketch      (n_records, n_groups, 3, 64)    stats   = SKETCH_STATS
    with `tensor_names` / `tensor_group` / `tensor_numel` naming the tensor axis and
    `group_order` the group axis."""
    header, steps = load_jsonl(path)
    npz = os.path.splitext(path)[0] + "_arrays.npz"
    if not os.path.exists(npz):
        return header, steps, {}
    import numpy as np
    with np.load(npz, allow_pickle=False) as z:
        return header, steps, {k: z[k] for k in z.files}


def load_jsonl(path):
    """(header, [step records]) from an emitted file."""
    header, steps = None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("record") == "header":
                header = rec
            else:
                steps.append(rec)
    return header, steps
