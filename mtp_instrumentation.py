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

    def __init__(self, model, optimizers, out_path, every=50, run_name="", meta=None):
        assert every > 0, "construct GroupInstrumenter only when it is enabled"
        self.groups = build_param_groups(model)
        self.group_names = list(self.groups.keys())
        self.optimizers = list(optimizers)
        self.every = int(every)
        self.out_path = out_path
        self.run_name = run_name
        self.meta = dict(meta or {})
        self.meta.setdefault("groups", {g: sum(p.numel() for _, p in v)
                                        for g, v in self.groups.items()})
        self._param_to_opt = {}
        for opt in self.optimizers:
            for pg in opt.param_groups:
                for p in pg["params"]:
                    self._param_to_opt[id(p)] = opt
        # device-side staging: rows accumulated per recorded step, transferred once.
        self._pending = {}
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        with open(self.out_path, "w") as fh:
            fh.write(json.dumps({"record": "header", "run": run_name,
                                 "group_order": self.group_names,
                                 "grad_metrics": list(GRAD_METRICS),
                                 "state_metrics": list(STATE_METRICS),
                                 **self.meta}) + "\n")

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

    def _ref_device(self):
        for g in self.group_names:
            if self.groups[g]:
                return self.groups[g][0][1].device
        return torch.device("cpu")

    # -- optimizer state -----------------------------------------------------------

    def record_optimizer_state(self, step):
        """per-group ||exp_avg||, ||exp_avg_sq||, ||m/(sqrt(v)+eps)|| (the effective
        update direction magnitude), and mean elementwise |m|/(sqrt(v)+eps) -- the
        signal-to-noise ratio Adam actually steps on. all on device."""
        dev = self._ref_device()
        rows = {m: [] for m in STATE_METRICS}
        for g in self.group_names:
            m_sq = torch.zeros((), device=dev, dtype=torch.float32)
            v_sq = torch.zeros((), device=dev, dtype=torch.float32)
            u_sq = torch.zeros((), device=dev, dtype=torch.float32)
            snr_sum = torch.zeros((), device=dev, dtype=torch.float32)
            count = 0
            for _, p in self.groups[g]:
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
            denom = max(count, 1)
            rows["exp_avg_l2"].append(m_sq.sqrt())
            rows["exp_avg_sq_l2"].append(v_sq.sqrt())
            rows["update_l2"].append(u_sq.sqrt())
            rows["snr_mean"].append(snr_sum / denom)
        for m in STATE_METRICS:
            self._pending[f"state::{m}"] = torch.stack(rows[m])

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
            for m in STATE_METRICS:
                k = f"state::{m}"
                if k in out:
                    entry[m] = out[k][i]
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
