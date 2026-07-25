#!/usr/bin/env python
# bench_instrumentation.py -- what a recorded instrumented step actually costs, on a GPU,
# per family, with the fusion on and off.
#
# the claim this script exists to test is a PERFORMANCE claim, so cpu numbers are not
# evidence: the whole design (reductions folded into the optimizer's own kernel so that
# extra flops replace extra bandwidth) only means anything where bandwidth is the binding
# constraint and where torch.compile actually emits fused triton. run it on the H200:
#
#     python bench_instrumentation.py --preset h200 --json bench_instr.json
#
# it reports, per arm:
#   * median step ms (fwd + bwd + optimizer + instrumentation), cuda-event timed
#   * the ratio against an UNINSTRUMENTED step, which is the trainer's real baseline
#     (bnb Adam8bit on matrices/scalars, torch.optim.Adam on embedding/unembed)
#   * whether the fused optimizer step actually fused: the number of triton kernels
#     inductor generated for the optimizer body, and whether it fell back to aten
#   * a HARD proof of zero host-device syncs in the enabled path, via
#     torch.cuda.set_sync_debug_mode("error") around the step

import argparse
import contextlib
import json
import re
import time

import torch

import pgptlformer
from bench_mtp_arms import PRESETS, build_config, make_batch
from mtp_instrumentation import FusedInstrumentedAdam, GroupInstrumenter

FAMILIES = {
    "core": {},
    "drift": dict(drift=True),
    "effective_step": dict(effective_step=True),
    "histograms": dict(quantiles=True),
    "sketch": dict(sketch=True),
    "stable_rank": dict(stable_rank=True),
    "alignment": dict(alignment=True),
    # the row reduction, alone and on top of drift. ALONE it has no drift rows to take
    # (the drift snapshot does not exist), so the pair is what separates "the row
    # reduction costs X" from "the drift snapshot costs Y".
    "rows": dict(rows=True),
    "rows_drift": dict(rows=True, drift=True),
    "cheap_all": dict(drift=True, effective_step=True, quantiles=True, sketch=True),
    "cheap_all_rows": dict(drift=True, effective_step=True, quantiles=True, sketch=True,
                           rows=True),
    "everything": dict(drift=True, effective_step=True, quantiles=True, sketch=True,
                       stable_rank=True, alignment=True, rows=True),
}


def build(preset, device, fused, compile_opt=True):
    p = PRESETS[preset]
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(build_config(p, "dense")).to(device)
    trunk = list(model.encoder.parameters()) + list(model.decoder.parameters())
    if getattr(model, "mtp_head", None) is not None:
        trunk += list(model.mtp_head.parameters())
    mats = [q for q in trunk if q.ndim == 2]
    scal = [q for q in trunk if q.ndim < 2]
    if fused:
        F = lambda ps, lr: FusedInstrumentedAdam(ps, lr=lr, betas=(0.9, 0.95),
                                                 compile=compile_opt)
        opts = [F([model.what_the_embedder_doin.weight], 0.3),
                F([model.tokenpicker_head.weight], 0.002), F(mats, 0.02), F(scal, 0.02)]
    else:
        try:
            import bitsandbytes as bnb
            m_opt = bnb.optim.Adam8bit(mats, lr=0.02, betas=(0.9, 0.95))
            s_opt = bnb.optim.Adam8bit(scal, lr=0.02, betas=(0.9, 0.95))
        except Exception:
            m_opt = torch.optim.Adam(mats, lr=0.02, betas=(0.9, 0.95))
            s_opt = torch.optim.Adam(scal, lr=0.02, betas=(0.9, 0.95))
        opts = [torch.optim.Adam([model.what_the_embedder_doin.weight], lr=0.3,
                                 betas=(0.9, 0.95)),
                torch.optim.Adam([model.tokenpicker_head.weight], lr=0.002,
                                 betas=(0.9, 0.95)), m_opt, s_opt]
    return p, model, opts


class Timer:
    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"

    @contextlib.contextmanager
    def measure(self, out):
        if self.cuda:
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            yield
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b))
        else:
            t = time.perf_counter()
            yield
            out.append(1000 * (time.perf_counter() - t))


def run_arm(preset, device, iters, warmup, family=None, fused=True, compile_opt=True,
            out_path="/tmp/bench_instr.jsonl", sync_check=False, amp=True):
    p, model, opts = build(preset, device, fused, compile_opt)
    batch = make_batch(p, device)
    dev = torch.device(device)
    ctx = (torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16)
           if amp and dev.type == "cuda" else contextlib.nullcontext())
    inst = None
    if family is not None:
        inst = GroupInstrumenter(model, opts, out_path=out_path, every=1,
                                 run_name=f"bench-{family}", **FAMILIES[family])
    timer = Timer(device)
    times = []

    def one(record):
        model.zero_grad(set_to_none=True)
        with ctx:
            _, losses, _ = model(**batch, return_logits=False, return_zloss=True)
        if record and inst is not None and inst.alignment:
            inst.backward_with_alignment(losses)
        else:
            losses.total().backward()
        if record and inst is not None:
            inst.record_gradients(0)
        for o in opts:
            o.step()
        if record and inst is not None:
            inst.record_optimizer_state(0)
        return losses

    for _ in range(warmup):
        one(inst is not None)
    if sync_check and dev.type == "cuda":
        # THE PROOF, not the assertion: any implicit device->host synchronization inside
        # the recorded region raises here. emit() is deliberately outside it -- emit is
        # the ONE transfer, and it is a transfer by design.
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            one(inst is not None)
            res_sync = "clean"
        finally:
            torch.cuda.set_sync_debug_mode("default")
        # and a POSITIVE control, so "clean" is evidence rather than the absence of a
        # check: the same guard must actually fire on a deliberate .item().
        torch.cuda.set_sync_debug_mode("error")
        try:
            float(torch.zeros((), device="cuda").item())
            res_sync = "GUARD IS NOT WORKING: .item() did not raise"
        except RuntimeError:
            pass
        finally:
            torch.cuda.set_sync_debug_mode("default")
        print(f"sync check [{family}]: {res_sync}")
    for _ in range(iters):
        with timer.measure(times):
            one(inst is not None)
    if inst is not None:
        inst.emit(0)
        inst.close()
    times.sort()
    res = dict(family=family or "uninstrumented", fused=fused, compiled=compile_opt,
               sync=("clean" if sync_check and dev.type == "cuda" else "not checked"),
               step_ms_median=times[len(times) // 2], step_ms_min=times[0],
               iters=iters)
    if dev.type == "cuda":
        res["peak_mem_mib"] = torch.cuda.max_memory_allocated() // 1024 // 1024
    res["params"] = sum(q.numel() for q in model.parameters())
    res["tensors"] = sum(1 for _ in model.parameters())
    del model, opts, inst
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return res


def kernel_report(preset, device, family="cheap_all"):
    """DID IT ACTUALLY FUSE. an unfused 'fused' optimizer is the failure mode this whole
    change can silently have, so the generated code is counted rather than assumed."""
    from torch._inductor.utils import run_and_get_code
    p, model, opts = build(preset, device, fused=True, compile_opt=True)
    batch = make_batch(p, device)
    ctx = (torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
           if torch.device(device).type == "cuda" else contextlib.nullcontext())
    inst = GroupInstrumenter(model, opts, out_path="/tmp/bench_kern.jsonl", every=1,
                             **FAMILIES[family])
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        with ctx:
            _, losses, _ = model(**batch, return_logits=False, return_zloss=True)
        losses.total().backward()
        inst.record_gradients(0)
        for o in opts:
            o.step()
        inst.record_optimizer_state(0)
        inst.emit(0)
    model.zero_grad(set_to_none=True)
    with ctx:
        _, losses, _ = model(**batch, return_logits=False, return_zloss=True)
    losses.total().backward()
    inst.record_gradients(0)
    out = {}
    for i, o in enumerate(opts):
        n_params = sum(len(pg["params"]) for pg in o.param_groups)
        try:
            _, codes = run_and_get_code(o.step)
        except Exception as e:                      # already-compiled cache hit etc.
            out[f"opt{i}"] = dict(error=repr(e)[:200], n_params=n_params)
            continue
        code = "\n".join(codes)
        # DISTINCT KERNEL DEFINITIONS, not name occurrences: every kernel name appears
        # again at each call site, so counting the name over-reports by the number of
        # calls. `async_compile.triton(` is emitted exactly once per generated kernel.
        names = set(re.findall(r"(triton_(?:poi|red|per|for)_fused[\w]*)\s*=\s*"
                               r"async_compile\.triton", code))
        out[f"opt{i}"] = dict(
            n_params=n_params,
            triton_kernels=code.count("async_compile.triton("),
            triton_pointwise=len([n for n in names if n.startswith("triton_poi")]),
            triton_reduction=len([n for n in names if n.startswith("triton_red")
                                  or n.startswith("triton_per")]),
            foreach_kernels=len([n for n in names if n.startswith("triton_for")]),
            extern_kernel_calls=code.count("extern_kernels."),
            aten_fallback_calls=len(re.findall(r"=\s*torch\.ops\.aten\.", code)),
            code_chars=len(code))
    inst.close()
    return out


def noise_probe(preset, device, k=4, iters=20, warmup=5):
    """what the gradient noise scale costs, which the family table above cannot measure.

    every other family's cost lands in the optimizer step, so an arm is one timed step.
    this one lands INSIDE the gradient-accumulation loop -- one observe_microbatch per
    micro-step -- so the thing to time is a whole k-micro-step optimizer step with and
    without it, and nothing else about the step may change. that is what this does.

    it also runs the sync check around the observation, because a family that reads
    p.grad per micro-step is exactly where a stray .item() would hide."""
    p, model, opts = build(preset, device, fused=True, compile_opt=True)
    batch = make_batch(p, device)
    dev = torch.device(device)
    ctx = (torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16)
           if dev.type == "cuda" else contextlib.nullcontext())
    inst = GroupInstrumenter(model, opts, out_path="/tmp/bench_noise.jsonl", every=1,
                             run_name="bench-noise", noise_scale=True, grad_accum_steps=k,
                             micro_batch_size=p["B"])
    timer = Timer(device)

    def one(observe):
        model.zero_grad(set_to_none=True)
        for micro in range(1, k + 1):
            with ctx:
                _, losses, _ = model(**batch, return_logits=False, return_zloss=True)
            losses.total().backward()
            if observe:
                inst.observe_microbatch(micro)
        for q in model.parameters():
            if q.grad is not None:
                q.grad /= k
        if observe:
            inst.record_gradients(0)
        for o in opts:
            o.step()

    out = {}
    for observe in (False, True):
        for _ in range(warmup):
            one(observe)
        times = []
        for _ in range(iters):
            with timer.measure(times):
                one(observe)
        times.sort()
        out["with" if observe else "without"] = times[len(times) // 2]
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            one(True)
            out["sync"] = "clean"
        except RuntimeError as e:
            out["sync"] = f"SYNC: {e!r}"[:200]
        finally:
            torch.cuda.set_sync_debug_mode("default")
    out["k"] = k
    out["ratio"] = out["with"] / out["without"]
    out["params"] = sum(q.numel() for q in model.parameters())
    inst.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None, choices=list(PRESETS))
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--json", default="")
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--skip-kernels", action="store_true")
    ap.add_argument("--kernel-families", nargs="*", default=["cheap_all"],
                    help="which families to count inductor kernels for; pass two to see "
                         "what one family adds to the generated code")
    ap.add_argument("--noise-probe", action="store_true",
                    help="time the gradient-noise-scale family, whose cost is inside the "
                         "accumulation loop rather than in the optimizer step")
    ap.add_argument("--modes", nargs="*", default=["compiled", "eager"],
                    choices=["compiled", "eager"])
    # ARMS RUN IN FRESH SUBPROCESSES BY DEFAULT. running them in one process made the
    # drift arm measure 1.96x when the optimizer step it was blamed on is 20.3ms against
    # core's 21.2ms -- i.e. the cost was allocator/compile state carried over from the
    # previous arm, not the family. one process per arm, or the numbers are about the
    # order the arms were run in.
    ap.add_argument("--in-process", action="store_true")
    ap.add_argument("--single", default="")     # internal: run one arm, print json
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preset = args.preset or ("h200" if device == "cuda" else "tiny")
    if args.single:
        fam, mode = args.single.split(":")
        r = run_arm(preset, device, args.iters, args.warmup,
                    family=(None if fam == "-" else fam),
                    fused=(mode != "base"), compile_opt=(mode == "compiled"),
                    sync_check=(mode == "compiled" and fam != "-"))
        print("__JSON__" + json.dumps(r))
        return
    print(f"device={device} preset={preset} torch={torch.__version__}")

    import subprocess, sys as _sys

    def arm(fam, mode):
        if args.in_process:
            return run_arm(preset, device, args.iters, args.warmup,
                           family=(None if fam == "-" else fam),
                           fused=(mode != "base"), compile_opt=(mode == "compiled"),
                           sync_check=(mode == "compiled" and fam != "-"))
        cmd = [_sys.executable, "-u", __file__, "--preset", preset, "--iters",
               str(args.iters), "--warmup", str(args.warmup), f"--single={fam}:{mode}"]
        out = subprocess.run(cmd, capture_output=True, text=True)
        for line in out.stdout.splitlines():
            if line.startswith("sync check"):
                print("  " + line)
            if line.startswith("__JSON__"):
                return json.loads(line[8:])
        raise RuntimeError((out.stdout[-800:] + out.stderr[-1500:]) or "no output")

    rows = []
    base = arm("-", "base")
    rows.append(base)
    b = base["step_ms_median"]
    print(f"\nmodel: {base['params']:,} parameters in {base['tensors']} tensors")
    print(f"{'arm':<34}{'ms':>10}{'vs base':>10}{'peak MiB':>10}")
    print(f"{'uninstrumented (bnb Adam8bit)':<34}{b:>10.2f}{1.0:>10.2f}"
          f"{base.get('peak_mem_mib', 0):>10}")

    unarmed = arm("-", "compiled")
    unarmed["family"] = "fused optimizer, no instrument"
    rows.append(unarmed)
    print(f"{'fused fp32 Adam, sink unarmed':<34}{unarmed['step_ms_median']:>10.2f}"
          f"{unarmed['step_ms_median'] / b:>10.2f}{unarmed.get('peak_mem_mib', 0):>10}")

    for fam in args.families:
        for compiled in [m == "compiled" for m in args.modes]:
            try:
                r = arm(fam, "compiled" if compiled else "eager")
            except Exception as e:
                print(f"{fam} compiled={compiled}: FAILED {e!r}")
                rows.append(dict(family=fam, compiled=compiled, error=repr(e)[:300]))
                continue
            rows.append(r)
            tag = f"{fam} {'(compiled)' if compiled else '(eager)'}"
            print(f"{tag:<34}{r['step_ms_median']:>10.2f}"
                  f"{r['step_ms_median'] / b:>10.2f}{r.get('peak_mem_mib', 0):>10}")

    noise = {}
    if args.noise_probe:
        noise = noise_probe(preset, device, iters=args.iters, warmup=args.warmup)
        print(f"\ngradient noise scale, k={noise['k']} micro-steps per optimizer step:"
              f"\n  without observation {noise['without']:.2f} ms"
              f"\n  with observation    {noise['with']:.2f} ms  ({noise['ratio']:.3f}x)"
              f"\n  sync check          {noise.get('sync', 'not checked')}")

    kern = {}
    if not args.skip_kernels and device == "cuda":
        for fam in args.kernel_families:
            try:
                kern[fam] = kernel_report(preset, device, family=fam)
                print(f"\ninductor kernels for the fused optimizer body ({fam}):")
                for k, v in kern[fam].items():
                    print(f"  {k}: {v}")
            except Exception as e:
                print(f"kernel report failed for {fam}: {e!r}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(dict(device=device, preset=preset, rows=rows, kernels=kern,
                           noise=noise), fh, indent=1)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
