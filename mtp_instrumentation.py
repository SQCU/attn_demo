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
#   * enabled: on the 1-in-N recorded steps only, one torch._foreach_norm per group
#     over that group's grads (device-side, no sync) plus, for the optimizer state, one
#     pass over exp_avg/exp_avg_sq. all results stay ON DEVICE in a stacked tensor and
#     leave in a SINGLE .cpu() transfer at emit() time. there is no per-group .item(),
#     no python loop over scalars, and no torch.cuda.synchronize().
#   * measured overhead is a function of parameter count and N; the recorded step is
#     slower and the other N-1 steps are untouched. run the comparison at the same N on
#     both arms or the step_avg columns are not comparable.
#
# THE FOUR OPTIONAL FAMILIES (each switchable on its own; all default OFF, and OFF means
# the flag is False, no tensor is allocated and no key reaches the jsonl):
#   * drift=True      -- ||theta_t - theta_0|| and its relative form. costs 4 BYTES PER
#     PARAMETER of permanent device memory for the fp32 theta_0 snapshot (bf16 is
#     available and is a bad idea: early drift is small against ||theta_0|| and bf16's
#     8 mantissa bits are the ones being subtracted). per recorded step: one subtract
#     and one square-sum per parameter.
#   * alignment=True  -- cos(grad_main, grad_mtp) per group, and ||grad_mtp||/||grad_main||.
#     costs A SECOND BACKWARD on recorded steps (~2x the backward of that step, ~0 on the
#     other N-1). requires the trainer to call backward_with_alignment() instead of
#     losses.total().backward() on those steps; the gradient the parameters end up with is
#     the same one, tested. NOT ddp-safe -- see backward_with_alignment's docstring.
#   * quantiles=True  -- p50/p90/p99 of |exp_avg| and exp_avg_sq per group. costs one
#     concat + one sort per group per recorded step, over min(group numel, 2**23) values.
#   * effective_step=True -- lr*||update||/||theta||, with the lr read per param_group.
#     costs one extra square-sum per parameter on the pass that was already happening.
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

GRAD_METRICS = ("grad_l2",)
STATE_METRICS = ("exp_avg_l2", "exp_avg_sq_l2", "update_l2", "snr_mean")

# the four opt-in families. each is switchable ON ITS OWN (drift without alignment,
# quantiles without either) because they do not cost the same thing: drift costs memory
# for a theta_0 snapshot, alignment costs a SECOND BACKWARD on recorded steps, quantiles
# cost a sort, effective step costs almost nothing on top of the state pass.
DRIFT_METRICS = ("drift_l2", "drift_rel")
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
                 mtp_aux_key="mtp", grad_accum_steps=1, borrow_layers=None):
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
        self.mtp_aux_key = mtp_aux_key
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
        if self.drift:
            self._theta0 = {g: [p.detach().to(drift_dtype).clone()
                                for _, p in self.groups[g]] for g in self.group_names}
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
                  },
                  **self.meta}
        if self.drift:
            header["theta0_l2"] = self._theta0_l2
            header["drift_dtype"] = str(drift_dtype).replace("torch.", "")
        if self.quantiles:
            header["quantile_q"] = list(QUANTILE_Q)
            header["quantile_stride"] = dict(self._q_stride)
        if self.alignment:
            header["alignment_mtp_key"] = mtp_aux_key
        with open(self.out_path, "w") as fh:
            fh.write(json.dumps(header) + "\n")

    def should_record(self, step):
        return (step % self.every) == 0

    # -- gradients -----------------------------------------------------------------

    def record_gradients(self, step, phase="pre_clip"):
        """per-group grad L2, computed with torch._foreach_norm (one fused multi-tensor
        launch per group) and kept on device. no sync."""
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
        so under ddp this path would skip the gradient all-reduce. the trainer therefore
        refuses to enable alignment when world_size > 1 (loader.py) rather than silently
        desyncing the ranks.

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
        spans, off = [], 0
        for g in self.group_names:
            n = sum(1 for _, p in self.groups[g] if p.requires_grad)
            spans.append((g, off, off + n))
            off += n

        g_main = torch.autograd.grad(main_side, params, retain_graph=True, allow_unused=True)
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
        flat = [self._pending[k].reshape(-1).to(torch.float32) for k in keys]
        extra_keys = sorted(extra)
        for k in extra_keys:
            flat.append(torch.as_tensor(extra[k]).detach().to(torch.float32).reshape(1))
        host = torch.cat(flat).cpu()             # <-- the single transfer
        self._pending = {}

        out, off = {}, 0
        for k, w in zip(keys, widths):
            out[k] = host[off:off + w].tolist()
            off += w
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
