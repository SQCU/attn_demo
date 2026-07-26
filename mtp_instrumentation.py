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
#   * per-TENSOR ROW reductions, norm(dim=-1) of grad / update / exp_avg / exp_avg_sq /
#     drift. `row_acc` is (n_records, n_tensors, 5, 6) with columns ROW_ACC_COLUMNS and
#     `row_hist` is (n_records, n_tensors, 5, 64) log2 counts of the row norm DIVIDED BY
#     the tensor's rms row norm. this is the only family here that is not elementwise, and
#     therefore the only one that can see a starved-NEURON population -- see the block
#     above ROW_STATS for the measurement that made it necessary.
#   * per-TENSOR gradient NOISE SCALE inputs, `noise` (n_records, n_tensors, 2): the sum
#     over gradient-accumulation micro-steps of |g_i|^2, and |g_bar|^2 of the accumulated
#     gradient. B_simple = tr(Sigma)/|G|^2 per group is rolled up into the jsonl from
#     these two numbers.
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
#     gradient the parameters end up with is the same one, tested. SINGLE-PROCESS ONLY;
#     the trainer disables it under ddp (no config in this repo enables ddp).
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
#   * rows=True       -- the per-tensor row reduction described above. it rides in the
#     fused optimizer's own kernel (one extra reduction per quantity, over data already in
#     registers, plus a handful of ops on the resulting n_rows-element vector), and it also
#     works on the EAGER path -- which matters because an Aurora or Muon run never builds a
#     FusedInstrumentedAdam at all, and those are precisely the runs whose neurons the
#     literature says die. `drift` rows need drift=True; without it that slot is zeroed and
#     n_rows reads 0.
#   * noise_scale=True -- the gradient noise scale / critical batch size of McCandlish et
#     al. 2018 (arXiv:1812.06162), eq A.2, estimated from the gradient-accumulation
#     micro-steps the trainer already computes: B_small is the device batch, B_big the
#     accumulated one. it needs the trainer to call observe_microbatch() after each
#     micro-step's backward, it needs k >= 2 micro-steps (it REFUSES to start otherwise
#     rather than fabricating a second batch size), and it costs one fp32 gradient snapshot
#     (4 bytes/param) plus three passes over the gradient per micro-step ON RECORDED STEPS.
#     WHAT IT IS BIASED BY, stated once here and repeated at the estimator:
#       - the derivation assumes the two gradient estimates come from INDEPENDENT draws,
#         and whether this trainer's micro-steps are depends on WHICH LOADER is running:
#           * paired_loader (the image/pairs runs, and the mtp study): a fresh permutation
#             per epoch, consecutive disjoint slices of it. that is sampling WITHOUT
#             replacement from N=200k, which is the paper's own footnote-6 case: the
#             variance carries a (1/B - 1/N) rather than a 1/B, i.e. a correction of order
#             B/N ~ 1e-4 here. negligible, and the estimate is honest on this path.
#           * the T5 curriculum path draws ONE bucket distribution per OPTIMIZER step and
#             shares it across the micro-steps, so the span-corruption difficulty is a
#             nuisance variable held FIXED within the step. its contribution to the true
#             per-example variance is therefore invisible to the estimator and tr(Sigma)
#             is understated by however much the curriculum mixture matters.
#           * the AR .bin loader (DistributedDataLoader) hands out CONSECUTIVE windows of
#             one token stream, so micro-steps within a step are adjacent text from the
#             same documents -- positively correlated, again understating tr(Sigma).
#         in all three the bias is one-signed: correlated micro-steps look more alike than
#         independent ones, so B_simple comes out LOW, never high.
#       - it is the noise scale of the TOTAL training gradient, z-loss and MTP term
#         included, at this learning rate. the paper notes the measurement is not
#         comparable across learning rates.
#       - bf16 autocast puts quantization noise in the gradient, which inflates tr(Sigma)
#         slightly; nothing here corrects for it.
#       - B_noise = tr(H Sigma) / (G^T H G) IS NOT COMPUTED, and cannot be from what this
#         trainer has: tr(H Sigma) needs a Hessian-vector product against EACH microbatch
#         gradient, i.e. k retained graphs and k double-backwards per recorded step, which
#         is a different trainer and not a cheap addition to this one. B_simple is what the
#         paper itself reports for the same reason, and it equals B_noise exactly when the
#         Hessian is a multiple of the identity ("differ only by a small constant
#         multiplicative factor" empirically). approximating it silently would be worse
#         than not having it.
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
import math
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
    # the srvq tokenizer, when there is one. it is its OWN group and not folded into
    # encoder/decoder because it is trained by a disjoint objective: no main-CE and no
    # MTP gradient reaches it at all (the decoder targets are an int64 argmax), so a
    # per-group gradient norm that mixed it with the trunk would report the sum of two
    # unrelated things and the alignment cosine against it is identically zero by
    # construction rather than by measurement.
    "srvq_codec",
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
    # BEFORE the encoder/decoder tests: the codec has an `encoder` and a `decoder` of its
    # own, and "srvq_codec.decoder.0..." must not be read as decoder block 0 of the trunk.
    if n.startswith("srvq_codec."):
        return "srvq_codec"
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

# ---- the per-ROW reduction -------------------------------------------------------
# WHY IT EXISTS. everything above is ELEMENTWISE -- per-group L2s and log2 histograms --
# and every elementwise statistic is invariant to permuting the elements. structure in the
# ROW index is therefore invisible to it in principle, not by tuning. that is not
# hypothetical: evidence/aurora-neuron-death/RESULTS.md records a three-arm run where the
# per-row drift spread max/min over 4096 rows differed 15-25x between Muon and Aurora while
# the only column in this file that moved at all was exp_avg_abs_p99/p50, at 2.0-2.5x and
# only after step 125. so: one reduction along the row axis, per tensor, per quantity.
#
# THE ROW AXIS IS dim=-1, ALWAYS, AND NOTHING IS TRANSPOSED. a parameter of shape
# [out, in] therefore has one row per OUTPUT NEURON, which is the axis the neuron-death
# claim lives on (a Muon polar factor is orthonormal in its COLUMNS for a tall matrix and
# says nothing about its rows; row i is neuron i). every 2-D parameter in this repo is
# stored [out, in] -- they are nn.Linear weights -- and this module does NOT try to guess
# otherwise: it records each tensor's shape in the header, so a consumer looking at a
# hypothetical [in, out] tensor can see that its "rows" are input features. guessing an
# orientation from the shape (e.g. "tall means [out, in]") would silently relabel every
# square weight, and there are many.
#   * ndim >= 3 (the srvq codebook, [rounds, slots, codebook_size, code_dimension]) is
#     reshaped to (-1, shape[-1]) in C order, so a "row" is one CODE VECTOR and the row
#     index runs rounds-major. that is the right axis there too: a dead row of the
#     codebook is a dead code, which is the collapse mode srvq.py already fights.
#   * ndim == 1 (norms, gates, biases) has NO row axis: norm(dim=-1) of a vector is its
#     own L2, which ACC_COLUMNS already carries. those tensors emit n_rows = 0 and all-zero
#     row columns rather than a duplicate of a number that is already there.
ROW_STATS = ("grad", "update", "exp_avg", "exp_avg_sq", "drift")
ROW_MAX, ROW_MIN, ROW_SUM, ROW_SUMSQ, ROW_STARVED, ROW_N = 0, 1, 2, 3, 4, 5
N_ROW_ACC = 6
ROW_ACC_COLUMNS = ("row_max", "row_min", "row_sum", "row_sumsq", "rows_below_frac_rms",
                   "n_rows")
# the row-norm distribution is histogrammed RELATIVE TO THE TENSOR'S RMS ROW NORM, i.e.
# the bins hold log2(r_i / sqrt(mean_i r_i^2)). three reasons, and the choice is between
# this and a fixed set of quantiles:
#   * SCALE-FREE. row norms grow by orders of magnitude over a run and differ by orders of
#     magnitude between layers and between optimizers (a Muon update has unit RMS by
#     construction, an Adam update does not). an absolute-log2 histogram would spend most
#     of its bins empty and would not be comparable across tensors or arms; the relative
#     one is directly comparable, which is the entire point of a compute-matched study.
#   * THE NORMALIZER IS ALREADY THERE. sum(r^2) is the tensor's ||.||_F^2, the same number
#     ACC_COLUMNS keeps, so the normalization costs one reduction over a vector of n_rows
#     elements -- not a second pass over the parameter.
#   * A DISTRIBUTION ANSWERS QUESTIONS THAT WERE NOT ASKED YET. fixed quantiles fix the
#     threshold at emit time; from counts, ANY quantile and any relative-threshold starved
#     fraction is recoverable host-side (that is how the "below 0.2x the tensor median"
#     column is produced, at a threshold that was chosen by the evidence file rather than
#     by this module).
# the exact max, min and a below-0.2*RMS count are kept BESIDE the histogram because they
# are exact and fusible, and max/min is the number the evidence table reports.
ROW_HIST_BINS = 64
ROW_HIST_LO, ROW_HIST_HI = -20.0, 4.0     # log2(r / rms_row_norm); 0.375 log2/bin = 1.30x
ROW_STARVED_FRACTION = 0.2
# what "starved" means, and why 0.2: evidence/aurora-neuron-death/analyze2.py defines the
# starved population as rows drifting less than 20% of the LAYER MEDIAN, and that is the
# number RESULTS.md tabulates (adam 3.3%, muon 0.07%, aurora 0.0000 on the worst layer).
# this module reproduces that definition host-side off the histogram, and additionally
# emits an EXACT count against 0.2 * the RMS row norm -- the same threshold against a
# fusible normalizer, so that one column needs no interpolation at all. they are different
# statistics (rms >= median when the population is right-skewed, so the rms column counts
# at least as many rows) and both are labelled.
ROW_SPREAD_UNBOUNDED = 1e30
# a tensor with an EXACTLY zero row has an unbounded max/min. json has no infinity that
# round-trips through other readers, so the rollup reports this sentinel and says so in
# the header; the raw max and min are in the npz either way, so nothing is lost.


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


def _row_pack(quantities, device):
    """[tensor or None] -> ((S, N_ROW_ACC), (S, ROW_HIST_BINS)) for S = len(quantities).

    THE ONLY PASS OVER THE PARAMETER-SIZED DATA IS `(A*A).sum(-1)`, one per quantity: the
    row sum of squares is the same arithmetic as the total sum of squares with the
    reduction stopped one axis early, on values the update kernel has already loaded. that
    is what makes this fuse into the pass ACC_COLUMNS already makes.

    EVERYTHING AFTER THAT IS BATCHED ACROSS THE QUANTITIES, and that is not tidiness. all
    the quantities of one tensor -- gradient, update, both moments, drift -- have the
    SAME SHAPE, so their row-norm vectors stack into one (S, n_rows) matrix and the max,
    min, sums, threshold count and histogram are one batched reduction each instead of S.
    the first version took them per quantity and measured 1.16x a step on the H200,
    because ~30 tiny kernels per tensor times 198 tensors is a launch-bound program no
    matter how little arithmetic is in it; see the numbers in the readme.

    a quantity that does not exist for this tensor -- drift when the drift family is off,
    anything at all for a 1-D parameter -- is a python None here, i.e. resolved at trace
    time, and is masked to ZEROS with n_rows == 0. that zero is not a measurement of zero
    and the n_rows column is what says so, which is why n_rows is stored per
    (tensor, stat) rather than once per tensor.

    zeros are handled without a branch: an all-zero row gives r = 0, log2(0) = -inf, and
    the clamp puts it in bin 0 -- the underflow bin, documented as a bound. an all-zero
    TENSOR gives rms = 0 and r/(rms+EPS) = 0, i.e. every row in bin 0, and no nan."""
    S = len(quantities)
    rsqs, present = [], []
    n, ref = 0, None
    for x in quantities:
        ok = x is not None and x.dim() >= 2
        present.append(1.0 if ok else 0.0)
        if ok:
            A = x.reshape(-1, x.shape[-1])
            rsq = (A * A).sum(-1)
            assert n == 0 or rsq.numel() == n, (
                "the quantities of one parameter must share its shape; got "
                f"{rsq.numel()} rows against {n}")
            n, ref = rsq.numel(), rsq
            rsqs.append(rsq)
        else:
            rsqs.append(None)
    if ref is None:
        return (torch.zeros(S, N_ROW_ACC, device=device, dtype=torch.float32),
                torch.zeros(S, ROW_HIST_BINS, device=device, dtype=torch.float32))
    z = torch.zeros_like(ref)
    RSQ = torch.stack([z if q is None else q for q in rsqs])          # (S, n)
    R = RSQ.sqrt()
    tot = RSQ.sum(1)                                                  # (S,)
    rms = (tot / n).sqrt()
    scale = ROW_HIST_BINS / (ROW_HIST_HI - ROW_HIST_LO)
    idx = (((R / (rms[:, None] + EPS)).log2() - ROW_HIST_LO) * scale) \
        .clamp_(0, ROW_HIST_BINS - 1).to(torch.int64)
    mask = torch.tensor(present, device=device, dtype=torch.float32)[:, None]
    hist = torch.zeros(S, ROW_HIST_BINS, device=device, dtype=torch.float32) \
        .scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float32)) * mask
    acc = torch.stack([R.max(1).values, R.min(1).values, R.sum(1), tot,
                       (R < ROW_STARVED_FRACTION * rms[:, None]).to(torch.float32).sum(1),
                       torch.full((S,), float(n), device=device, dtype=torch.float32)],
                      dim=1) * mask
    return acc, hist


def _row_reduce(x):
    """the row reduction of ONE tensor: ((N_ROW_ACC,), (ROW_HIST_BINS,)).

    the same code path as the batched one, deliberately: a second implementation for the
    one-tensor case is a second thing to keep in agreement with the first, and the
    checkpoint verification in evidence/aurora-neuron-death/verify_row_instrument.py calls
    THIS while the trainer calls _row_pack."""
    a, h = _row_pack([x], x.device)
    return a[0], h[0]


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
                     collect, want_drift, want_eff, want_hist, want_sketch, want_rank,
                     want_rows=False):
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
    rowacc, rowhist = [], []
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
        if want_rows:
            # ROW_STATS order. every one of these is already in registers -- gf/uf/mf/vf
            # were loaded for the update itself and d for the drift column -- so the row
            # reduction adds arithmetic, not traffic. a 1-D p contributes zeros (see
            # _row_pack) and costs one branch that dynamo resolves at trace time.
            ra, rh = _row_pack([gf, uf, mf, vf, d], lr.device)
            rowacc.append(ra)
            rowhist.append(rh)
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
        return None, None, None, None, None
    zb = torch.zeros(HIST_BINS, device=lr.device, dtype=fp)
    zs = torch.zeros(SKETCH_DIM, device=lr.device, dtype=fp)
    return (torch.stack(rows),
            torch.stack([torch.stack([zb if c is None else c for c in r]) for r in hist])
            if want_hist else None,
            torch.stack([torch.stack([zs if c is None else c for c in r]) for r in sk])
            if want_sketch else None,
            torch.stack(rowacc) if want_rows else None,
            torch.stack(rowhist) if want_rows else None)


class MetricSink:
    """the device-side accumulators the fused optimizer writes into.

    one per GroupInstrumenter, shared by every optimizer in the ensemble, because the
    METRIC partition (embedding / encoder / decoder_borrowed / ...) and the OPTIMIZER
    partition (embedding / unembed / matrices / scalars) are different partitions of the
    same parameters, and a metric group can straddle two optimizers."""

    def __init__(self, tensors, n_groups, device, theta0=None, drift=False,
                 effective_step=False, hist=False, sketch=False, rank=False, rows=False):
        # tensors: [(name, param, group_index)] in the emitted row order
        self.tensor_names = [n for n, _, _ in tensors]
        self.group_index = [k for _, _, k in tensors]
        self.n_groups = int(n_groups)
        self.row_of = {id(p): i for i, (_, p, _) in enumerate(tensors)}
        self.numels = [p.numel() for _, p, _ in tensors]
        self.shapes = [tuple(p.shape) for _, p, _ in tensors]
        self.drift, self.effective_step = bool(drift), bool(effective_step)
        self.hist, self.sketch, self.rank = bool(hist), bool(sketch), bool(rank)
        self.rows = bool(rows)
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
        # PER TENSOR, not per group: a group's tensors have different row counts and
        # different row semantics (an attention projection's rows are heads x head_dim,
        # an MLP up-projection's rows are neurons), so summing them would be summing two
        # different populations. group summaries are formed host-side, after the transfer.
        self.row_acc = torch.zeros(t, len(ROW_STATS), N_ROW_ACC,
                                   device=device) if rows else None
        self.row_hist = torch.zeros(t, len(ROW_STATS), ROW_HIST_BINS,
                                    device=device) if rows else None
        self.armed = False
        self.want = dict(drift=self.drift, eff=self.effective_step, hist=self.hist,
                         sketch=self.sketch, rank=self.rank, rows=self.rows)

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
        if self.row_acc is not None:
            # ZEROED LIKE acc, and for the same reason: a parameter that had no gradient
            # this step is not in any optimizer's plan, so its row is never written, and
            # without this it would carry the PREVIOUS recorded step's numbers forward
            # under this step's label. n_rows == 0 then correctly reads as "not measured".
            self.row_acc.zero_()
            self.row_hist.zero_()
        self.want = dict(drift=self.drift, eff=self.effective_step, hist=self.hist,
                         sketch=self.sketch, rank=self.rank, rows=self.rows)
        self.want.update(overrides)
        self.armed = True

    def add(self, row_ids, acc, h, s, ra=None, rh=None):
        self.acc.index_copy_(0, row_ids, acc)
        if h is not None:
            self.hist_acc += h
        if s is not None:
            self.sketch_acc += s
        if ra is not None:
            self.row_acc.index_copy_(0, row_ids, ra)
            self.row_hist.index_copy_(0, row_ids, rh)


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
            acc, h, s, ra, rh = self._body(
                plan["params"], [p.grad for p in plan["params"]], plan["ms"], plan["vs"],
                plan["theta0"], plan["signs"], plan["pvec_u"], plan["pvec_d"],
                plan["gidx"], sink.n_groups if sink is not None else 1,
                plan["lr_t"], plan["step_t"], beta1, beta2, pg["eps"],
                pg["weight_decay"], collect,
                collect and w.get("drift", False), collect and w.get("eff", False),
                collect and w.get("hist", False), collect and w.get("sketch", False),
                collect and w.get("rank", False), collect and w.get("rows", False))
            if collect:
                sink.add(plan["row_ids"], acc, h, s, ra, rh)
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


def _hist_frac_below(counts, lo, hi, value):
    """the fraction of a log2 histogram's mass strictly below `value`, host-side.

    the inverse of _hist_quantiles and interpolated the same way -- linearly in log2
    inside the crossing bin -- so the two agree: _hist_frac_below(counts, lo, hi,
    _hist_quantiles(counts, lo, hi, (q,))[0]) is q up to the interpolation. RESOLUTION IS
    THE BIN WIDTH: at ROW_HIST's 0.375 log2/bin a threshold lands within 1.30x of where it
    would land with the exact values, and the count returned is exact for every bin that
    does not straddle the threshold. that is the price of not sorting, it is stated here,
    and tests/test_instrumentation.py measures it against an exact recomputation."""
    n = float(sum(counts))
    if n <= 0 or value <= 0:
        return 0.0
    w = (hi - lo) / len(counts)
    pos = (math.log2(value) - lo) / w
    if pos <= 0:
        return 0.0
    if pos >= len(counts):
        return 1.0
    b = int(pos)
    return (sum(counts[:b]) + counts[b] * (pos - b)) / n


GRAD_METRICS = ("grad_l2",)
STATE_METRICS = ("exp_avg_l2", "exp_avg_sq_l2", "update_l2", "snr_mean")

# the opt-in families. each is switchable ON ITS OWN because they do not cost the same
# thing: drift costs memory for a theta_0 snapshot, alignment costs a SECOND BACKWARD on
# recorded steps, the sketch costs one int8 per parameter, stable rank costs two matvecs
# per 2D weight. everything except alignment is folded into the fused optimizer step.
DRIFT_METRICS = ("drift_l2", "drift_rel")
RANK_METRICS = ("stable_rank_update", "stable_rank_drift")
ALIGN_METRICS = ("grad_main_l2", "grad_mtp_l2", "grad_cos_main_mtp", "grad_ratio_mtp_main")
# the row family's GROUP-level summary. the per-tensor numbers are the primary record and
# live in the npz; these three summaries per quantity are what the jsonl carries:
#   row_spread_<q>      -- the WORST tensor's max/min row norm in the group. worst-case,
#                          not mean: a dead-neuron population is a property of the layer
#                          that has it, and averaging it against nine healthy layers is
#                          how a 40x spread becomes a 5x one and stops being visible.
#   row_starved_<q>     -- rows below ROW_STARVED_FRACTION x THEIR OWN TENSOR'S MEDIAN,
#                          as a fraction of all the group's rows. a population fraction,
#                          so it is row-count weighted rather than tensor-averaged, and it
#                          is the statistic evidence/aurora-neuron-death tabulates.
#   row_starved_rms_<q> -- the same threshold against the rms row norm instead of the
#                          median: exact (no histogram interpolation), always >= the
#                          median version for a right-skewed population.
ROW_METRICS = (tuple(f"row_spread_{s}" for s in ROW_STATS)
               + tuple(f"row_starved_{s}" for s in ROW_STATS)
               + tuple(f"row_starved_rms_{s}" for s in ROW_STATS))
# the noise-scale family. |G|^2 and tr(Sigma) are the UNBIASED per-step estimates of
# eq A.2 and either can come out NEGATIVE on a single step -- that is not a bug, it is
# what an unbiased difference of two noisy squared norms does, and the paper's own
# prescription is to average numerator and denominator separately over many steps and
# take the ratio of the averages. b_simple below is the raw per-step ratio, kept because
# it is cheap and occasionally informative, and it is a BIASED estimator of the noise
# scale (E[x/y] >= E[x]/E[y]); analyze_grad_groups.py forms the ratio-of-means instead.
NOISE_METRICS = ("noise_grad_sq_micro", "noise_grad_sq_full", "noise_g2",
                 "noise_tr_sigma", "noise_b_simple")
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
                 align_every=1, sketch=False, stable_rank=False, sketch_every=1, rank_every=1,
                 rows=False, row_every=1, noise_scale=False, noise_every=1,
                 micro_batch_size=0):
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
        self.rows = bool(rows)
        self.row_every = max(1, int(row_every))
        self.noise_scale = bool(noise_scale)
        self.noise_every = max(1, int(noise_every))
        # the SMALL batch of the two-batch-size estimator, in the unit the trainer counts
        # examples in (sequences). it is the DEVICE batch, i.e. what one micro-step sees.
        # 0 means the trainer did not say, and the noise family then refuses to start
        # rather than reporting a critical batch size in unknown units.
        self.micro_batch_size = int(micro_batch_size)
        if self.noise_scale:
            assert int(grad_accum_steps) >= 2, (
                "the gradient noise scale needs gradients at TWO batch sizes and this "
                f"trainer runs {grad_accum_steps} micro-step(s) per optimizer step, i.e. "
                "one. there is no second batch size to compare against -- raise "
                "batch_size above device_batch_size, or switch instrument_noise_scale "
                "off. (an estimate from one microbatch would be tr(Sigma)/|G|^2 with "
                "both terms taken from the same draw, which is not an estimate.)")
            assert self.micro_batch_size > 0, (
                "instrument_noise_scale needs micro_batch_size (the device batch) to put "
                "B_simple in units of sequences; the trainer did not pass it")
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
        # the tensor axis of every sidecar array, described ONCE and owned by the
        # instrumenter rather than by the sink: the row and noise families work on
        # p.grad and on the parameter itself, so they exist on the EAGER path too (an
        # Aurora or Muon run never builds a FusedInstrumentedAdam and would otherwise
        # have no per-tensor record at all -- which is exactly the run the row reduction
        # was built for).
        self.tensor_names = [n for n, _, _ in self._tensors]
        self.tensor_group = [k for _, _, k in self._tensors]
        self.tensor_numels = [p.numel() for _, p, _ in self._tensors]
        self.tensor_shapes = [tuple(p.shape) for _, p, _ in self._tensors]
        covered = all(id(p) in self._param_to_opt for _, p, _ in self._tensors)
        if covered and self.optimizers and \
                all(isinstance(o, FusedInstrumentedAdam) for o in self.optimizers):
            self._sink = MetricSink(
                self._tensors, len(self.group_names), self._ref_device(),
                theta0=self._theta0_by_id, drift=self.drift,
                effective_step=self.effective_step, hist=self.quantiles,
                sketch=self.sketch, rank=self.stable_rank, rows=self.rows)
            for o in self.optimizers:
                o.attach_sink(self._sink)
        else:
            assert not (self.sketch or self.stable_rank), (
                "sketch and stable_rank exist only in the fused optimizer path; build the "
                "run with FusedInstrumentedAdam (loader: grad_instrument_every > 0) or "
                "switch them off")
        # -- THE GRADIENT NOISE SCALE (McCandlish et al. 2018, arXiv:1812.06162 A.1) -----
        # two accumulators per tensor, both on device, both filled from p.grad and
        # therefore independent of which optimizer this run uses:
        #   col 0: sum over micro-steps of |g_i|^2, g_i the i-th MICROBATCH gradient
        #   col 1: |g_bar|^2, the accumulated-and-averaged gradient the optimizer steps on
        # the microbatch gradients are not separately materialized by this trainer (every
        # backward ADDS into p.grad), so col 0 is taken by differencing p.grad against a
        # snapshot of itself from the previous micro-step. that snapshot is the family's
        # whole cost: 4 bytes per parameter of device memory, allocated once and reused,
        # plus three passes over the gradient per micro-step ON RECORDED STEPS ONLY.
        self._noise_acc = None
        self._micro_prev = None
        self._micro_count = 0
        self._noise_k = 0
        if self.noise_scale:
            self._noise_acc = torch.zeros(len(self._tensors), 2,
                                          device=self._ref_device(), dtype=torch.float32)

        # the sidecar arrays, accumulated host-side and flushed to .npz
        self._npz_path = os.path.splitext(out_path)[0] + "_arrays.npz"
        self._arrays = {k: [] for k in ("step", "tensor_acc", "hist", "sketch",
                                        "row_acc", "row_hist", "noise")}
        # k (the number of micro-steps) per RECORD, not once: a run whose last step has a
        # short accumulation loop would otherwise have its noise estimate rescaled by a k
        # it never used.
        self._arrays_noise_k = []
        self._array_steps = {k: [] for k in ("tensor_acc", "hist", "sketch", "row_acc",
                                             "row_hist", "noise")}
        self._eager_rows = False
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
                      "rows": list(ROW_METRICS) if self.rows else [],
                      "noise_scale": list(NOISE_METRICS) if self.noise_scale else [],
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
        if self._sink is not None or self.rows or self.noise_scale:
            # THE LAYOUT OF THE SIDECAR, written down so the consumer never has to guess.
            # every array is float32 unless said otherwise, and its FIRST axis is the
            # record axis, aligned element-for-element with the int64 `step` array.
            header["arrays"] = {
                "path": os.path.basename(self._npz_path),
                "tensor_names": self.tensor_names,
                "tensor_group": self.tensor_group,
                "tensor_numel": self.tensor_numels,
                "tensor_shape": [list(s) for s in self.tensor_shapes],
                # EVERY array X in the npz is accompanied by an int64 X_step of the same
                # length, holding the trainer step each of its records was taken at. the
                # families have their own intervals, so the record axes are not all the
                # same length and position is not an index -- align on X_step.
                "record_index": "<array>_step, int64, one per record of <array>",
            }
            if self._sink is not None:
                header["arrays"].update({
                    "tensor_acc_columns": list(ACC_COLUMNS),
                    "tensor_acc_shape": ["n_records", len(self.tensor_names), N_ACC],
                    "hist_stats": list(HIST_STATS),
                    "hist_bins": HIST_BINS,
                    "hist_log2_lo": list(HIST_LO),
                    "hist_log2_hi": list(HIST_HI),
                    "hist_shape": ["n_records", len(self.group_names), len(HIST_STATS),
                                   HIST_BINS],
                    "sketch_stats": list(SKETCH_STATS),
                    "sketch_dim": SKETCH_DIM,
                    "sketch_shape": ["n_records", len(self.group_names),
                                     len(SKETCH_STATS), SKETCH_DIM],
                    "sketch_seed": "crc32(parameter name); hash h(i)=i mod k, signs +-1",
                    "sketch_every": self.sketch_every,
                    "rank_every": self.rank_every,
                })
            if self.rows:
                header["arrays"].update({
                    "row_stats": list(ROW_STATS),
                    "row_acc_columns": list(ROW_ACC_COLUMNS),
                    "row_acc_shape": ["n_records", len(self.tensor_names),
                                      len(ROW_STATS), N_ROW_ACC],
                    "row_hist_shape": ["n_records", len(self.tensor_names),
                                       len(ROW_STATS), ROW_HIST_BINS],
                    "row_hist_bins": ROW_HIST_BINS,
                    # the bins are log2 of the row norm DIVIDED BY the tensor's rms row
                    # norm, so bin centres are scale-free and comparable across tensors,
                    # layers, arms and steps. bin 0 is the underflow bin and holds every
                    # exactly-zero row.
                    "row_hist_log2_lo": ROW_HIST_LO,
                    "row_hist_log2_hi": ROW_HIST_HI,
                    "row_hist_relative_to": "rms_row_norm",
                    "row_axis": "dim=-1; a tensor of shape [a,b,...,z] has "
                                "prod(a..y) rows of length z, C order. ndim==1 has no "
                                "row axis and reports n_rows=0 with zeroed columns.",
                    "row_starved_fraction": ROW_STARVED_FRACTION,
                    "row_spread_unbounded": ROW_SPREAD_UNBOUNDED,
                    "row_every": self.row_every,
                })
            if self.noise_scale:
                header["arrays"].update({
                    "noise_columns": ["grad_sq_micro_sum", "grad_sq_full"],
                    "noise_shape": ["n_records", len(self.tensor_names), 2],
                    "noise_micro_batch_size": self.micro_batch_size,
                    "noise_microbatches": int(self.grad_accum_steps),
                    "noise_big_batch_size": int(self.micro_batch_size
                                                * self.grad_accum_steps),
                    "noise_every": self.noise_every,
                    "noise_estimator": "McCandlish et al. 2018 (arXiv:1812.06162) eq A.2, "
                                       "B_small=device batch, B_big=accumulated batch; "
                                       "grad_sq_micro_sum is sum_i |g_i|^2 over the k "
                                       "micro-steps and grad_sq_full is |mean_i g_i|^2",
                })
        with open(self.out_path, "w") as fh:
            fh.write(json.dumps(header) + "\n")

    def should_record(self, step):
        return (step % self.every) == 0

    def should_align(self, step):
        """alignment's own interval, counted in RECORDED steps."""
        return self.alignment and self.should_record(step) and \
            ((step // self.every) % self.align_every) == 0

    def should_noise(self, step):
        """the noise scale's own interval, counted in RECORDED steps. it is the one family
        besides alignment whose cost lands INSIDE the micro-step loop, so the trainer must
        be able to ask before the loop starts."""
        return self.noise_scale and self.should_record(step) and \
            ((step // self.every) % self.noise_every) == 0

    def should_row(self, step):
        return self.rows and self.should_record(step) and self._on(step, self.row_every)

    # -- the gradient noise scale ----------------------------------------------------

    @torch.no_grad()
    def observe_microbatch(self, micro_step):
        """called after each micro-step's backward, on noise-recorded steps only.

        WHAT IT TAKES: |g_i|^2 per tensor, where g_i is the gradient of the i-th
        MICROBATCH alone. this trainer never materializes that -- every backward adds into
        p.grad -- so g_i is recovered as (p.grad now) - (p.grad after the previous
        micro-step), which is exact, and the snapshot is the cost. micro_step 1 needs no
        subtraction because the trainer zeroes with set_to_none=True, so the running sum
        is the microbatch itself; parameters whose grad is still None at micro_step i
        contribute nothing, which is correct (they received no gradient from that batch).

        NO SYNCS: three _foreach passes and one index_add, all on device, no branch on a
        tensor value. the python branch is on micro_step, which is a python int."""
        if self._noise_acc is None:
            return
        # _tensors defines the npz's tensor axis, so iterating it IS the row order and no
        # index tensor is needed anywhere in this family.
        params = [p for _, p, _ in self._tensors]
        if micro_step == 1:
            self._noise_acc.zero_()
            self._micro_count = 0
            if self._micro_prev is None:
                self._micro_prev = [torch.zeros_like(p, dtype=torch.float32)
                                    for p in params]
            else:
                torch._foreach_zero_(self._micro_prev)
        cur = [p.grad.to(torch.float32) if p.grad is not None
               else torch.zeros_like(self._micro_prev[i])
               for i, p in enumerate(params)]
        # THE DIFFERENCE IS TAKEN IN THE SNAPSHOT ITSELF, not into a new buffer: prev <-
        # -prev, prev <- prev + cur leaves g_i in prev, and prev is then overwritten with
        # cur for the next micro-step. same number of passes as the obvious
        # `_foreach_sub(cur, prev)` and one fewer full-gradient-sized allocation, which at
        # 172M parameters is 688 MB of transient device memory not asked for.
        torch._foreach_neg_(self._micro_prev)
        torch._foreach_add_(self._micro_prev, cur)
        n = torch.stack(torch._foreach_norm(self._micro_prev)).to(torch.float32)
        self._noise_acc[:, 0] += n * n
        torch._foreach_copy_(self._micro_prev, cur)
        self._micro_count += 1

    @torch.no_grad()
    def _stage_noise(self):
        """the large-batch half: |g_bar|^2 per tensor, off the SAME p.grad the optimizer is
        about to step on (so the estimator describes the gradient this run actually used,
        including its z-loss and MTP terms). called from record_gradients, i.e. after the
        trainer's p.grad /= train_accumulation_steps, which is exactly the mean of the
        micro-step gradients."""
        if self._noise_acc is None or not self._micro_count:
            return
        g = [p.grad.to(torch.float32) if p.grad is not None
             else torch.zeros((), device=self._noise_acc.device)
             for _, p, _ in self._tensors]
        n = torch.stack(torch._foreach_norm(g)).to(torch.float32)
        self._noise_acc[:, 1] = n * n
        self._pending["vec::noise"] = self._noise_acc.clone()
        self._noise_k = self._micro_count
        self._micro_count = 0

    # -- gradients -----------------------------------------------------------------

    def record_gradients(self, step, phase="pre_clip"):
        """per-group grad L2, and the point at which the fused optimizer is ARMED.

        called immediately before opt.step(). on the fused path the gradient norm is taken
        inside the optimizer's own kernel from the same p.grad this would have read, so
        there is nothing to do here but arm the sink; on the eager path it is one
        torch._foreach_norm per group. no sync either way."""
        self._grad_phase = phase
        self._stage_noise()
        if self._sink is not None:
            self._sink.arm(sketch=self.sketch and self._on(step, self.sketch_every),
                           rank=self.stable_rank and self._on(step, self.rank_every),
                           rows=self.rows and self._on(step, self.row_every))
            self._stage_alignment()
            return
        self._eager_rows = self.rows and self._on(step, self.row_every)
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
        so under ddp this path would skip the gradient all-reduce. the trainer refuses to
        enable alignment when world_size > 1 (loader.py) rather than silently desyncing
        the ranks. that refusal is deliberately the whole of the ddp story here: `ddp_run`
        is false in all twelve shipped configs and every experiment in this project is one
        H200, so a reconciled multi-rank cosine would be carefully tested machinery over a
        path nothing runs.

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
            if a is None and b is None:
                continue
            contrib = a if b is None else (b if a is None else a + b)
            if p.grad is None:
                p.grad = contrib.detach().clone()
            else:
                p.grad.add_(contrib.detach())
        return True

    def _stage_alignment(self):
        """per-group cos(grad_main, grad_mtp) and ||grad_mtp||/||grad_main||, from the
        gradients that are actually applied. called from record_gradients, i.e. AFTER the
        trainer's `p.grad /= train_accumulation_steps`, so the stored mtp component is
        divided by the same factor and main = p.grad - mtp holds exactly."""
        if not self._align:
            self._align = None
            return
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
        # the row family on the EAGER path. it is a second pass over m/v/u/drift, unlike
        # the fused path where it rides along in the update kernel -- that is what the
        # eager path already does for every other column, and it is the path an Aurora or
        # Muon run takes, so the alternative is not a cheaper measurement, it is none.
        row_pending = [] if getattr(self, "_eager_rows", False) else None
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
                d = None
                if self.drift:
                    d = (p.detach().to(theta0[i].dtype) - theta0[i]).to(torch.float32)
                    d_sq = d_sq + d.pow(2).sum()
                if self.effective_step:
                    t_sq = t_sq + p.detach().to(torch.float32).pow(2).sum()
                opt = self._param_to_opt.get(id(p))
                st = opt.state.get(p, None) if opt is not None else None
                if not st:
                    # NO OPTIMIZER STATE (a parameter no optimizer owns, or one that has
                    # not stepped yet). the moment columns cannot be computed, but the
                    # gradient and drift rows can, and on this path -- the one an Aurora
                    # or Muon run takes -- they are the columns the row family exists for.
                    if row_pending is not None:
                        row_pending.append(_row_pack(
                            [p.grad.to(torch.float32) if p.grad is not None else None,
                             None, None, None, d], dev))
                    continue
                m = dequantize_optimizer_moment(st, 1).to(torch.float32)
                # SECOND-MOMENT-FREE OPTIMIZERS. Adam's step direction is m/sqrt(v), so
                # that is what "update" means for the three Adam variants this trainer
                # builds. a Muon-family optimizer (aurora.Aurora) has no v at all: its
                # direction is the orthogonalized polar factor of m, which is not a
                # function of anything else in `st`, so it CACHES it under "update"
                # (Aurora(track_update=True), which loader.build_optimizers sets whenever
                # instrumentation is on). reading it here rather than fabricating a v
                # keeps update_l2 and snr_mean meaning the same thing across optimizers;
                # exp_avg_sq_l2 is reported as 0 for such a group, which is the honest
                # answer -- the quantity does not exist -- and NOT a measurement of zero.
                cached = st.get("update", None)
                if cached is None:
                    v = dequantize_optimizer_moment(st, 2).to(torch.float32)
                    u = m / (v.clamp(min=0).sqrt() + EPS)
                else:
                    u = cached.to(torch.float32)
                    v = torch.zeros_like(m)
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
                if row_pending is not None:
                    # `v` is a zero tensor under a Muon-family optimizer (there is no
                    # second moment); _row_pack sees a real tensor and reports real rows
                    # of zeros. the exp_avg_sq_l2 column beside it is 0 for the same
                    # reason and is documented there as "the quantity does not exist".
                    row_pending.append(_row_pack(
                        [p.grad.to(torch.float32) if p.grad is not None else None,
                         u, m, v, d], dev))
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
        if row_pending:
            assert len(row_pending) == len(self._tensors), (
                f"row stats cover {len(row_pending)} tensors but the npz tensor axis has "
                f"{len(self._tensors)}: the eager loop and _tensors disagree on order")
            self._pending["vec::row_acc"] = torch.stack([a for a, _ in row_pending])
            self._pending["vec::row_hist"] = torch.stack([h for _, h in row_pending])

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
        if s.row_acc is not None and s.want.get("rows", False):
            self._pending["vec::row_acc"] = s.row_acc
            self._pending["vec::row_hist"] = s.row_hist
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

    def _rollup_rows(self, R, H):
        """per-group row summaries from the per-tensor row arrays, host-side, after the
        single transfer. R is (n_tensors, N_ROW_STATS, N_ROW_ACC), H the matching
        (n_tensors, N_ROW_STATS, ROW_HIST_BINS) counts.

        the group summary of a max/min SPREAD is the worst tensor's, not the mean: see
        ROW_METRICS. the group summary of a starved FRACTION is the row-count-weighted
        pool, i.e. the true fraction of the group's rows, which is what a population
        statistic means."""
        G = len(self.group_names)
        out = {}
        for j, stat in enumerate(ROW_STATS):
            spread = [0.0] * G
            starved = [0.0] * G
            starved_rms = [0.0] * G
            nrows = [0.0] * G
            starved_n = [0.0] * G
            starved_rms_n = [0.0] * G
            for t, k in enumerate(self.tensor_group):
                n = float(R[t, j, ROW_N])
                if n <= 0:
                    continue
                mx, mn = float(R[t, j, ROW_MAX]), float(R[t, j, ROW_MIN])
                r = ROW_SPREAD_UNBOUNDED if mn <= 0 else min(mx / mn,
                                                             ROW_SPREAD_UNBOUNDED)
                spread[k] = max(spread[k], r)
                nrows[k] += n
                starved_rms_n[k] += float(R[t, j, ROW_STARVED])
                counts = H[t, j].tolist()
                med = _hist_quantiles(counts, ROW_HIST_LO, ROW_HIST_HI, (0.5,))[0]
                starved_n[k] += n * _hist_frac_below(counts, ROW_HIST_LO, ROW_HIST_HI,
                                                     ROW_STARVED_FRACTION * med)
            for k in range(G):
                d = max(nrows[k], 1.0)
                starved[k] = starved_n[k] / d
                starved_rms[k] = starved_rms_n[k] / d
            out[f"rows::row_spread_{stat}"] = spread
            out[f"rows::row_starved_{stat}"] = starved
            out[f"rows::row_starved_rms_{stat}"] = starved_rms
        return out

    def _rollup_noise(self, Nz):
        """per-group |G|^2, tr(Sigma) and B_simple from the two accumulated squared norms.

        McCandlish et al. 2018 (arXiv:1812.06162) eq A.2, with B_small the device batch and
        B_big = k * B_small the accumulated batch:

            |G|^2_est = (B_big |G_Bbig|^2 - B_small |G_Bsmall|^2) / (B_big - B_small)
            S_est     = (|G_Bsmall|^2 - |G_Bbig|^2) / (1/B_small - 1/B_big)

        |G_Bsmall|^2 is estimated as the MEAN of the k micro-step squared norms rather than
        one of them -- same expectation, k times less variance, and it is the average the
        accumulated gradient is built from anyway.

        both are per-GROUP because |G|^2 and tr(Sigma) are both additive over a partition
        of the parameters: the whole-model numbers are the sums of these columns, and
        B_simple for the whole model is sum(S) / sum(|G|^2), NOT any average of the
        per-group ratios."""
        k = float(self._noise_k)
        if k < 2 or self.micro_batch_size <= 0:
            return {}
        Bs = float(self.micro_batch_size)
        G = len(self.group_names)
        small = [0.0] * G
        big = [0.0] * G
        for t, kk in enumerate(self.tensor_group):
            small[kk] += float(Nz[t, 0])
            big[kk] += float(Nz[t, 1])
        g2, trs, bsimple = [], [], []
        for i in range(G):
            gs, gb = small[i] / k, big[i]
            g2.append((k * gb - gs) / (k - 1.0))
            trs.append((gs - gb) * k * Bs / (k - 1.0))
            bsimple.append(trs[-1] / g2[-1] if g2[-1] != 0.0 else 0.0)
        return {"noise::noise_grad_sq_micro": [small[i] / k for i in range(G)],
                "noise::noise_grad_sq_full": big,
                "noise::noise_g2": g2,
                "noise::noise_tr_sigma": trs,
                "noise::noise_b_simple": bsimple}

    def flush_arrays(self):
        """rewrite the sidecar .npz. called every 50 records and at close(); the file is
        small enough (a few MB for a 2000-step run) that a whole rewrite is cheaper than
        any appending format worth the dependency."""
        if not self._npz_dirty:
            return
        import numpy as np
        payload = {"step": np.asarray(self._arrays["step"], dtype=np.int64)}
        for k in ("tensor_acc", "hist", "sketch", "row_acc", "row_hist", "noise"):
            if self._arrays[k]:
                payload[k] = np.stack(self._arrays[k])
                # the record axis of THIS array, in trainer steps. `step` is the union;
                # a family with its own interval (row_every, noise_every) is a subset of
                # it, and the consumer aligns on this rather than on position.
                payload[k + "_step"] = np.asarray(self._array_steps[k], dtype=np.int64)
        payload["tensor_names"] = np.asarray(self.tensor_names)
        payload["tensor_group"] = np.asarray(self.tensor_group, dtype=np.int64)
        payload["tensor_numel"] = np.asarray(self.tensor_numels, dtype=np.int64)
        payload["group_order"] = np.asarray(self.group_names)
        payload["acc_columns"] = np.asarray(list(ACC_COLUMNS))
        payload["hist_stats"] = np.asarray(list(HIST_STATS))
        payload["hist_log2_lo"] = np.asarray(HIST_LO, dtype=np.float64)
        payload["hist_log2_hi"] = np.asarray(HIST_HI, dtype=np.float64)
        payload["sketch_stats"] = np.asarray(list(SKETCH_STATS))
        if self.rows:
            payload["row_stats"] = np.asarray(list(ROW_STATS))
            payload["row_acc_columns"] = np.asarray(list(ROW_ACC_COLUMNS))
            payload["row_hist_log2_lo"] = np.asarray(ROW_HIST_LO, dtype=np.float64)
            payload["row_hist_log2_hi"] = np.asarray(ROW_HIST_HI, dtype=np.float64)
        if self.noise_scale:
            payload["noise_columns"] = np.asarray(["grad_sq_micro_sum", "grad_sq_full"])
            payload["noise_micro_batch_size"] = np.asarray(self.micro_batch_size,
                                                           dtype=np.int64)
            payload["noise_microbatches"] = np.asarray(self._arrays_noise_k,
                                                       dtype=np.int64)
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
        if vecs:
            # the vectors go to the sidecar; the per-group scalars the JSONL has always
            # carried are rolled up from the same numbers, so the two files agree by
            # construction rather than by a second measurement.
            #
            # A RECORD IS A ROW OF EVERY ARRAY THE RUN EMITS. the families have different
            # intervals (row_every, sketch_every), so a step that records the cheap
            # columns but not the row reduction would leave a hole -- and a hole in a
            # stacked array is indistinguishable from a measurement of zero. so an array
            # is only appended on the steps where it is actually taken, and each array's
            # own `<name>_step` index says which records those were.
            self._arrays["step"].append(int(step))
            for key, arr in (("acc", "tensor_acc"), ("hist", "hist"),
                             ("sketch", "sketch"), ("row_acc", "row_acc"),
                             ("row_hist", "row_hist"), ("noise", "noise")):
                if key in vecs:
                    self._arrays[arr].append(vecs[key].numpy())
                    self._array_steps[arr].append(int(step))
            if "noise" in vecs:
                self._arrays_noise_k.append(int(self._noise_k))
            self._npz_dirty = True
            if len(self._arrays["step"]) % 50 == 0:
                self.flush_arrays()
            if "acc" in vecs:
                out.update(self._rollup(vecs["acc"], vecs.get("hist")))
            if "row_acc" in vecs:
                out.update(self._rollup_rows(vecs["row_acc"], vecs["row_hist"]))
            if "noise" in vecs:
                out.update(self._rollup_noise(vecs["noise"]))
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
        row_acc     (n_records, n_tensors, 5, 6)    stats   = ROW_STATS,
                                                    columns = ROW_ACC_COLUMNS
        row_hist    (n_records, n_tensors, 5, 64)   log2(row norm / rms row norm),
                                                    [ROW_HIST_LO, ROW_HIST_HI)
        noise       (n_records, n_tensors, 2)       sum_i |g_i|^2 over micro-steps,
                                                    and |g_bar|^2
    with `tensor_names` / `tensor_group` / `tensor_numel` naming the tensor axis and
    `group_order` the group axis. EVERY array X carries an int64 `X_step` of the same
    length giving the trainer step of each of its records: the families have their own
    intervals, so the arrays do NOT all share one record axis and position is not an
    index. `step` is the union of them."""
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


# ---------------------------------------------------------------------------------
# TAU: the per-slot loss RESOLVED ALONG A LABEL AXIS
# ---------------------------------------------------------------------------------
#
# WHAT THIS EXISTS TO TEST. the MTP head predicts targets t+1..t+K from anchor t, and
# tau IS the lookahead offset k. the DeepSeek-v3/v4 joint-MTP pretraining claim, stated
# so it can be falsified:
#
#     later anchors in a rollout have BETTER tau than earlier anchors, because a later
#     anchor's residual stream has accumulated more self-coordination through the
#     attention projections, and that accumulated coordination is what lets it predict
#     further ahead.
#
# mtp_head.forward already computes per-(batch, anchor, slot) cross-entropy and then
# sums it over (batch, anchor) -- the position axis, i.e. the ONLY axis the hypothesis is
# about, is reduced away and thrown out one line before it could be read. this probe
# keeps it.
#
# WHAT IS EMITTED. per recorded interval, a [n_bins, K] field of
#   (sum of CE, sum of top-1 hits, count of valid cells)
# per labeling, per anchor POPULATION (see below). CE and top-1 accuracy are BOTH kept
# because they can move in opposite directions -- CE is sensitive to the whole predicted
# distribution and a model can sharpen its wrong answers while getting more of them
# right, or vice versa -- and "prediction quality" for a categorical target is more
# directly the accuracy.
#
# THE LABEL AXIS IS NOT HARD-CODED TO POSITION. the bin index for a cell comes from a
# caller-supplied [B, T] int64 label tensor, gathered either at the ANCHOR position t or
# at the TARGET position t+k. position bins are the DEFAULT labeling and are synthesized
# internally (bin = pos * n_bins // seq_len, fixed width), so the default reproduces
# exactly the position-resolved field the hypothesis above is about. everything else --
# modality of the anchor, modality of the target, segment id, same-segment vs
# cross-segment, distance since the last modality switch -- is the same reduction against
# a different [B, T] tensor, which is what the cross-modal form of the hypothesis needs:
#
#     interleaved image/text pretraining: segment A's image tokens should improve
#     segment B's tau and vice versa, REGARDLESS of the within-turn order of the two
#     modalities.
#
# MULTI-LABEL COST. several labelings are reduced in ONE scatter_add over one flat
# buffer, not one pass each: each labeling contributes its own [B, A, K] cell-index block
# and the blocks are concatenated, with a per-labeling offset into the shared bin axis.
# so N labelings cost N index computations (a gather + an integer multiply-add each,
# O(B*A*K) = tens of thousands of elements) and exactly ONE scatter kernel, and they all
# ride in the SAME pinned transfer. the only per-labeling storage is 3 * 2 * n_bins * K
# floats, which is noise.
#
# THE TWO ANCHOR POPULATIONS, AND WHY THE BOUNDARY MATTERS. an anchor at t has target
# t+k, and for large k that target can fall past the end of the real sequence. mtp_head
# CLAMPS the gather index (so the kernel is static) and then kills the cell in `valid`,
# so a clamped cell contributes nothing to either the numerator or the denominator -- no
# fabricated target is ever scored. that is enough to keep any single slot honest. it is
# NOT enough to compare slots: within the last bin, slot k=4's surviving anchors are only
# those with t <= T_real-4, i.e. a subsample biased toward the START of the bin, while
# slot k=1 keeps almost all of them. a slope read across tau off that would be reading
# the boundary, not the mechanism. so both populations are emitted:
#   "slotwise" -- every cell that is valid for ITS OWN slot. more data, tail-biased.
#   "common"   -- only anchors all K of whose targets are valid. every slot then sees the
#                 IDENTICAL anchor set in every bin, which is the population a
#                 cross-tau slope comparison requires. this is the one to read.
# they cost one extra scatter block each, not an extra pass.
#
# THE CONTROL. `observe_main` bins the TRUNK's own per-token CE against the same label
# axis. it is the control the position slope needs: later positions have more context for
# ANY prediction, so if the main CE falls with position at the same relative rate as the
# MTP CE, the MTP slope is not evidence of anything MTP-specific. it takes the same
# labelings, it runs on the BASE arm too (which has no head at all), and it rides in the
# same transfer.
#
# COST. disabled means `mtp_head.tau_probe is None` and every call site is a python
# identity test -- zero tensors allocated, zero kernels, zero transfers. enabled, per
# observed batch: one argmax over the head's already-materialized [B, A*K, V] logits, a
# handful of O(B*A*K) integer ops, and one scatter_add. per RECORDED interval: one
# pinned transfer of the whole accumulator. nothing here reads a tensor value on the
# host, branches on one, or synchronizes; the accumulation is on device and the drain is
# event-deferred exactly like loader.DeferredArrayLog (which it uses).
#
# WHERE IT RUNS. the shipped measurement (measure_tau.py) is an EVAL pass, not a training
# hook, and deliberately: the control needs the trunk's [B, T, V] logits and its decoder
# targets, and under the SRVQ tokenizer the decoder targets are built inside forward_t5
# from the codec's own argmax and never returned to the trainer -- so a training-loop
# control would have to widen pgptlformer's return arity. an eval pass reconstructs the
# codec stream itself, measures both arms on identical batches at identical model states,
# and costs the training loop exactly zero rather than nearly zero. the probe is not
# torch.compile-safe (a scatter into a buffer held by a plain python object is a side
# effect dynamo will break the graph on); the eval pass does not compile.

TAU_QUANTITIES = ("ce_sum", "hit_sum", "count")
TAU_POPULATIONS = ("slotwise", "common")
TAU_WHERE = ("anchor", "target")
# the ONE reserved labeling name. it is synthesized from the position index rather than
# supplied, so the default measurement needs no caller and cannot be given a wrong tensor.
TAU_POSITION = "position"
TAU_DEFAULT_BINS = 16


class TauLabeling:
    """one binning axis: a name, a bin count, and where the label is read.

    `where`:
      "anchor" -- the label is gathered at the anchor position t. use for "what kind of
                  context does this prediction start from" (position, anchor modality,
                  segment id of the anchor).
      "target" -- gathered at the target position t+k, clamped exactly as the head clamps
                  it. use for "what kind of token is being predicted" (target modality),
                  and note that for a target-side labeling the bin of a cell depends on k
                  as well as on t, which is the point.

    `labels` is a [B, T] int64 tensor already reduced to bin ids in [0, n_bins), supplied
    per batch by set_labels(). the one exception is "position", which the probe
    synthesizes (fixed-width bins, bin = pos * n_bins // seq_len) so that the default
    needs no caller at all.

    A LABEL OUTSIDE [0, n_bins) IS NOT CLAMPED. it goes to a dedicated overflow bin,
    n_slots-1, which the analysis reports separately and never mixes into a slope. the
    interleaved-format labels spell "tail / padding / not applicable" as -1, and clamping
    that to 0 would silently pour every tail token into the FIRST bin -- the bin a
    position slope is measured from. an extra cell per labeling is free; a silent merge
    into bin 0 is not."""

    OOB = "out_of_range"

    def __init__(self, name, n_bins, where="anchor"):
        assert where in TAU_WHERE, f"where={where!r} not in {TAU_WHERE}"
        assert int(n_bins) > 0
        self.name = str(name)
        self.n_bins = int(n_bins)
        self.n_slots = self.n_bins + 1        # + the overflow bin
        self.where = where

    def __repr__(self):
        return f"TauLabeling({self.name!r}, {self.n_bins}, {self.where!r})"


def default_tau_labelings(n_bins=TAU_DEFAULT_BINS):
    """the position labeling, and nothing else. this is what the position-resolved tau
    measurement is: fixed-width anchor-position bins over [0, seq_len)."""
    return [TauLabeling(TAU_POSITION, n_bins, "anchor")]


class TauProbe:
    """label-binned per-slot MTP telemetry, plus the main-CE control on the same axis.

    device-resident accumulators, one scatter per observed batch, one pinned transfer per
    recorded interval, an npz at the end. see the block comment above for the semantics;
    everything below is bookkeeping.

    usage:
        probe = TauProbe(depth=K, seq_len=T, device=dev, out_path="tau.npz", every=1)
        model.mtp_head.tau_probe = probe          # None on the base arm; there is no head
        ...per batch...
        probe.set_labels({"anchor_modality": mod})   # only for non-default labelings
        logits, losses, _ = model(...)               # the head observes itself
        probe.observe_main(logits, targets)          # the control, both arms
        probe.record(batch_index)                    # gated on `every`
        probe.close()
    """

    def __init__(self, depth, seq_len, device, out_path, labelings=None, every=1,
                 pad_token_id=None):
        self.depth = int(depth)
        self.seq_len = int(seq_len)
        self.every = max(1, int(every))
        self.pad_token_id = pad_token_id
        self.labelings = list(labelings) if labelings is not None else default_tau_labelings()
        assert self.labelings, "a TauProbe with no labeling has no bin axis"
        names = [l.name for l in self.labelings]
        assert len(set(names)) == len(names), f"duplicate labeling names: {names}"
        self.label_offsets = []
        off = 0
        for l in self.labelings:
            self.label_offsets.append(off)
            off += l.n_slots                  # n_bins reported + 1 overflow
        self.total_bins = off
        self.device = torch.device(device)

        K, P, Q = self.depth, len(TAU_POPULATIONS), len(TAU_QUANTITIES)
        # [Q, P, total_bins, K] for the head, [Q, total_bins] for the trunk control.
        # flat, because the reduction is a scatter_add and a scatter wants one axis.
        self._mtp = torch.zeros(Q * P * self.total_bins * K, dtype=torch.float32,
                                device=self.device)
        self._main = torch.zeros(Q * self.total_bins, dtype=torch.float32,
                                 device=self.device)
        self._mtp_shape = (Q, P, self.total_bins, K)
        self._main_shape = (Q, self.total_bins)
        self._labels = {}
        self._pos_cache = {}
        self._n_mtp_batches = 0
        self._n_main_batches = 0
        self._records = 0

        self._log = _tau_array_log(
            {"mtp_acc": self._mtp_shape, "main_acc": self._main_shape},
            self.device, out_path=out_path, probe=self)

    # ---- labels ------------------------------------------------------------------

    def set_labels(self, labels):
        """{name: [B, T] int64 bin ids} for this batch. names must be labelings of this
        probe; "position" is synthesized and must NOT be supplied."""
        for name, t in labels.items():
            assert name in {l.name for l in self.labelings}, \
                f"no labeling named {name!r}; this probe has {[l.name for l in self.labelings]}"
            assert name != TAU_POSITION, \
                f"the {TAU_POSITION!r} labeling is synthesized, not supplied"
            self._labels[name] = t
        return self

    def _position_labels(self, n_bins, seq_len, device):
        key = (n_bins, seq_len, str(device))
        if key not in self._pos_cache:
            pos = torch.arange(seq_len, device=device, dtype=torch.int64)
            self._pos_cache[key] = (pos * n_bins) // seq_len
        return self._pos_cache[key]

    def _bins_at(self, labeling, idx, seq_len):
        """bin ids for the flat index tensor `idx` (any shape, values in [0, seq_len))."""
        if labeling.name == TAU_POSITION:
            return self._position_labels(labeling.n_bins, seq_len, idx.device)[idx]
        lab = self._labels.get(labeling.name)
        assert lab is not None, (
            f"labeling {labeling.name!r} has no [B, T] tensor for this batch; call "
            f"set_labels() before the forward")
        # lab is [B, T]; idx is [B, ...] over positions. one gather per labeling.
        flat = lab.gather(1, idx.reshape(lab.size(0), -1)).reshape(idx.shape)
        # out of range -> the overflow bin. NOT clamped: see TauLabeling's docstring.
        return torch.where((flat >= 0) & (flat < labeling.n_bins), flat,
                           torch.full_like(flat, labeling.n_bins))

    # ---- the head's reduction ------------------------------------------------------

    def observe_mtp(self, *, ce, valid, logits, targets, anchors, target_pos, seq_len):
        """called from mtp_head.forward with the quantities it has already computed.

        ce         [B, A, K]  per-cell cross-entropy, detached
        valid      [B, A, K]  bool: kept anchor, target in range, target not padding
        logits     [B, A*K, V] the head's logits (fp32, already materialized for the CE)
        targets    [B, A*K]  the gathered hard labels
        anchors    [B, A]    anchor positions t
        target_pos [B, A*K]  t+k, UNCLAMPED (values >= seq_len are already invalid)
        """
        B, A, K = ce.shape
        assert K == self.depth, f"probe built for depth {self.depth}, head gave {K}"
        with torch.no_grad():
            hit = (logits.argmax(dim=-1) == targets).view(B, A, K)
            w_slot = valid.to(torch.float32)
            # the common population: an anchor counts only if ALL K of its targets are
            # valid, so every slot sees the identical anchor set in every bin.
            w_common = w_slot * valid.all(dim=2, keepdim=True).to(torch.float32)
            ce_ = ce.to(torch.float32)
            hit_ = hit.to(torch.float32)

            # cell index per labeling: (label_offset + bin) * K + k, [n_lab, B, A, K]
            tgt_idx = target_pos.clamp(max=seq_len - 1).view(B, A, K)
            k_ax = torch.arange(K, device=ce.device, dtype=torch.int64)
            cells = []
            for lab, off in zip(self.labelings, self.label_offsets):
                if lab.where == "anchor":
                    b = self._bins_at(lab, anchors, seq_len)[:, :, None].expand(B, A, K)
                else:
                    b = self._bins_at(lab, tgt_idx, seq_len)
                cells.append((off + b) * K + k_ax)
            cell = torch.stack(cells, dim=0).reshape(-1)          # [n_lab*B*A*K]
            n_lab = len(self.labelings)

            stride_p = self.total_bins * K
            stride_q = len(TAU_POPULATIONS) * stride_p
            idx, val = [], []
            for qi, (num_slot, num_common) in enumerate((
                    (ce_ * w_slot, ce_ * w_common),
                    (hit_ * w_slot, hit_ * w_common),
                    (w_slot, w_common))):
                for pi, num in enumerate((num_slot, num_common)):
                    idx.append(cell + (qi * stride_q + pi * stride_p))
                    val.append(num.reshape(-1).repeat(n_lab))
            self._mtp.scatter_add_(0, torch.cat(idx), torch.cat(val))
            self._n_mtp_batches += 1

    # ---- the control ---------------------------------------------------------------

    def observe_main(self, logits, targets, pad_token_id=None):
        """the trunk's OWN per-token CE, binned on the same axis. [B, T, V] and [B, T].

        this is the control for the position slope and it runs on both arms. a
        target-side labeling and an anchor-side labeling coincide here: the trunk
        predicts targets[t] at position t, so there is one position per cell."""
        pad = self.pad_token_id if pad_token_id is None else pad_token_id
        assert pad is not None, "observe_main needs a pad_token_id to mask padding"
        with torch.no_grad():
            B, T, V = logits.shape
            lg = logits.reshape(-1, V).float()
            tg = targets.reshape(-1)
            ce = torch.nn.functional.cross_entropy(lg, tg, reduction="none").view(B, T)
            hit = (lg.argmax(dim=-1) == tg).view(B, T).to(torch.float32)
            w = (targets != pad).to(torch.float32)
            pos = torch.arange(T, device=logits.device, dtype=torch.int64)[None, :].expand(B, T)
            cells = [(off + self._bins_at(lab, pos, T))
                     for lab, off in zip(self.labelings, self.label_offsets)]
            cell = torch.stack(cells, dim=0).reshape(-1)
            n_lab = len(self.labelings)
            idx, val = [], []
            for qi, num in enumerate((ce * w, hit * w, w)):
                idx.append(cell + qi * self.total_bins)
                val.append(num.reshape(-1).repeat(n_lab))
            self._main.scatter_add_(0, torch.cat(idx), torch.cat(val))
            self._n_main_batches += 1

    # ---- drain ---------------------------------------------------------------------

    def should_record(self, i):
        return (i % self.every) == 0

    def record(self, i, meta=None):
        """stage the accumulators into the ONE pinned transfer and zero them. the copy is
        async and the zeroing is enqueued behind it on the same stream, so the transfer
        cannot race the reset; the HOST side is read one record late, event-synchronized,
        exactly as loader.DeferredArrayLog documents."""
        if not self.should_record(i):
            return False
        # push FIRST, then describe: push() retires the PREVIOUS record, and the meta
        # ride-along has to be the previous record's when it does.
        self._log.push(i, {"mtp_acc": self._mtp.view(self._mtp_shape),
                           "main_acc": self._main.view(self._main_shape)})
        self._log.push_meta(int(self._n_mtp_batches), int(self._n_main_batches), meta)
        self._mtp.zero_()
        self._main.zero_()
        self._n_mtp_batches = 0
        self._n_main_batches = 0
        self._records += 1
        return True

    def close(self):
        self._log.close()

    @property
    def out_path(self):
        return self._log.out_path


_TAU_LOG_CLS = None


def _tau_array_log(spec, device, out_path, probe):
    """loader.DeferredArrayLog's transfer discipline, with the label-axis metadata the
    field is meaningless without written into the same npz.

    the subclass is built on first use rather than at import: DeferredArrayLog lives in
    loader.py, loader.py imports torch and numpy at module scope, and this module is
    imported BY loader.py -- resolving the base eagerly would make the import order of
    the two files load-bearing. loader.py is importable without a gpu, so the lazy import
    costs a test nothing (see the DeferredScalarLog note above)."""
    global _TAU_LOG_CLS
    if _TAU_LOG_CLS is None:
        import numpy as np
        from loader import DeferredArrayLog

        class _TauArrayLog(DeferredArrayLog):
            def __init__(self, spec, device, out_path, probe):
                # flush_every is effectively infinite: a tau file is one small array per
                # record and the whole point of the run is the file at the end, so it is
                # written once at close() instead of rewritten every ten records.
                super().__init__(spec, device, out_path=out_path, every=1,
                                 flush_every=10**9)
                self.probe = probe
                self._meta = []
                self._pending_meta = None

            def push_meta(self, n_mtp, n_main, meta):
                self._pending_meta = {"n_mtp_batches": n_mtp, "n_main_batches": n_main,
                                      **(meta or {})}

            def _retire(self):
                had = self.pending_step is not None
                super()._retire()
                if had and self._pending_meta is not None:
                    self._meta.append(self._pending_meta)
                    self._pending_meta = None

            def flush(self):
                if not self._dirty:
                    return
                p = self.probe
                payload = {"step": np.asarray(self.steps, dtype=np.int64)}
                for k in self.keys:
                    payload[k] = np.stack(self.rows[k])
                payload["quantities"] = np.asarray(list(TAU_QUANTITIES))
                payload["populations"] = np.asarray(list(TAU_POPULATIONS))
                payload["label_names"] = np.asarray([l.name for l in p.labelings])
                payload["label_nbins"] = np.asarray([l.n_bins for l in p.labelings],
                                                    dtype=np.int64)
                payload["label_nslots"] = np.asarray([l.n_slots for l in p.labelings],
                                                     dtype=np.int64)
                payload["label_where"] = np.asarray([l.where for l in p.labelings])
                payload["label_offsets"] = np.asarray(p.label_offsets, dtype=np.int64)
                payload["depth"] = np.asarray(p.depth, dtype=np.int64)
                payload["seq_len"] = np.asarray(p.seq_len, dtype=np.int64)
                payload["n_mtp_batches"] = np.asarray(
                    [m["n_mtp_batches"] for m in self._meta], dtype=np.int64)
                payload["n_main_batches"] = np.asarray(
                    [m["n_main_batches"] for m in self._meta], dtype=np.int64)
                for extra in sorted({k for m in self._meta for k in m}
                                    - {"n_mtp_batches", "n_main_batches"}):
                    payload["meta_" + extra] = np.asarray([m.get(extra) for m in self._meta])
                np.savez_compressed(self.out_path, **payload)
                self._dirty = False

        _TAU_LOG_CLS = _TauArrayLog
    return _TAU_LOG_CLS(spec, device, out_path=out_path, probe=probe)


def load_tau(path):
    """the tau npz as a dict of arrays, plus derived per-cell MEANS with empty cells as
    NaN rather than zero.

    returns {"raw": {...}, "labels": {name: {...}}}, where each label entry carries

        mtp_ce   [n_records, n_pop, n_bins, K]   sum_ce / count, NaN where count == 0
        mtp_acc  [n_records, n_pop, n_bins, K]   sum_hit / count, likewise
        mtp_n    [n_records, n_pop, n_bins, K]   the counts themselves
        main_ce  [n_records, n_bins]             the trunk control on the same axis
        main_acc [n_records, n_bins]
        main_n   [n_records, n_bins]
        oob_mtp_n / oob_main_n                   how many cells carried a label OUTSIDE
                                                 [0, n_bins). these are kept apart and
                                                 never enter a bin, a mean or a slope --
                                                 a -1 "not applicable" label clamped into
                                                 bin 0 would corrupt the very bin a
                                                 position slope is measured from.

    A BIN WITH NO ANCHORS IS NOT A ZERO. every consumer here divides by the count of the
    cell it is in and gets NaN when that count is 0, and every statistic downstream is a
    nan-aware reduction. an empty bin averaged as a zero would read as a perfect
    prediction and would manufacture exactly the downward-with-position slope this
    measurement exists to test for."""
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    names = [str(x) for x in raw["label_names"]]
    offs = raw["label_offsets"]
    nbins = raw["label_nbins"]
    qi = {q: i for i, q in enumerate(str(x) for x in raw["quantities"])}
    out = {}
    for name, off, nb in zip(names, offs, nbins):
        sl = slice(int(off), int(off) + int(nb))
        oob = int(off) + int(nb)
        ce_s = raw["mtp_acc"][:, qi["ce_sum"], :, sl, :]
        hit_s = raw["mtp_acc"][:, qi["hit_sum"], :, sl, :]
        n = raw["mtp_acc"][:, qi["count"], :, sl, :]
        mn = raw["main_acc"][:, qi["count"], sl]
        with np.errstate(invalid="ignore", divide="ignore"):
            mtp_ce = np.where(n > 0, ce_s / np.maximum(n, 1e-30), np.nan)
            mtp_ac = np.where(n > 0, hit_s / np.maximum(n, 1e-30), np.nan)
            main_ce = np.where(mn > 0, raw["main_acc"][:, qi["ce_sum"], sl]
                               / np.maximum(mn, 1e-30), np.nan)
            main_ac = np.where(mn > 0, raw["main_acc"][:, qi["hit_sum"], sl]
                               / np.maximum(mn, 1e-30), np.nan)
        out[name] = {"mtp_ce": mtp_ce, "mtp_acc": mtp_ac, "mtp_n": n,
                     "main_ce": main_ce, "main_acc": main_ac, "main_n": mn,
                     "oob_mtp_n": raw["mtp_acc"][:, qi["count"], :, oob, :],
                     "oob_main_n": raw["main_acc"][:, qi["count"], oob],
                     "n_bins": int(nb),
                     "where": str(raw["label_where"][names.index(name)])}
    return {"raw": raw, "labels": out}
