#!/usr/bin/env python
# bench_mtp_arms.py -- the benchmark behind the readme's arm table, which previously
# existed only as prose.
#
# every number in commits f014826 and 5b383ad (0.17ms, 0.42ms, 13.8ms, 503M elements,
# 234.9/61.8/55.2ms, 11%, 29%/67% sparsity) was reported without a script that produces
# it. this is the script. it measures:
#   * step time for base trunk / trunk+MTP(dense) / trunk+MTP(flex), fwd+bwd
#   * peak memory per arm
#   * the mask-build cost separately from the attention kernels, because that is the
#     specific thing that decided the flex-vs-dense result
#   * block sparsity actually achieved (fraction of 128x128 tiles skipped)
#
# DTYPE PARITY IS ENFORCED, not assumed: every arm runs under the same autocast dtype.
# the deleted decomposed arm did not, which is why "233.6ms dense vs 416.4ms decomposed"
# was substantially a bf16-vs-fp32 measurement.
#
# TIMING DISCIPLINE: cuda events around the measured region, a full synchronize before
# the first event and after the last, warmup iterations discarded, and nothing in the
# measured region that touches the host.
#
# ON THIS MACHINE (no GPU) it runs at tiny shapes in fp32 on cpu, with wall-clock
# timing, and proves the harness works. THE NUMBERS FROM A CPU RUN MEAN NOTHING about
# the arms -- flex_attention and SDPA have completely different cpu fallbacks. real
# numbers require the H200:
#   uv run python bench_mtp_arms.py --preset h200
#
# usage:
#   uv run python bench_mtp_arms.py                     # auto: h200 preset on cuda, tiny on cpu
#   uv run python bench_mtp_arms.py --preset tiny --iters 3
#   uv run python bench_mtp_arms.py --arms base dense flex --json bench.json

import argparse
import contextlib
import json
import time

import torch

import flex_masks as fm
import pgptlformer
from mtp_head import FLEX_BLOCK

PRESETS = {
    # the configs/tinystories-img-* shapes the readme's table was measured at
    "h200": dict(B=32, T=512, dim=768, num_layers=6, heads=12, dim_head=64,
                 num_anchors=160, depth=4, own_window=64, borrow_layers=[2, 5],
                 vocab=2048, pad=1024),
    # cpu-sized: same structure, ~1/500th the work. proves the harness, not the hardware.
    "tiny": dict(B=2, T=256, dim=32, num_layers=4, heads=4, dim_head=8,
                 num_anchors=64, depth=4, own_window=16, borrow_layers=[1, 3],
                 vocab=64, pad=60),
}


def build_config(p, attn_impl):
    cfg = {
        "vocab_size": p["vocab"], "pad_token_id": p["pad"], "eos_token_id": p["pad"] - 1,
        "mask_token_start_id": p["pad"] - 2,
        "dim": p["dim"], "num_layers": p["num_layers"], "headcount": p["heads"],
        "dim_head": p["dim_head"], "ff_mult": 4, "lambda": True,
        "layerwisenorm": "rmsnorm", "qknorm": "dynamic_shape_rmsnorm",
        "is_t5": True, "attention_deux": True, "training_seqlen": p["T"],
        # match loader.py's Hyperparameters.z_loss_coefficient. this used to be a bare
        # 5e-5 passed to total() here while the trainer used 1e-4 -- the bench was
        # timing a different objective than the one being trained.
        "z_loss_coefficient": 1e-4,
    }
    if attn_impl is not None:
        cfg["mtp"] = dict(depth=p["depth"], alpha=0.2, slot_decay_gamma=2.0,
                          own_window=p["own_window"], borrow_layers=p["borrow_layers"],
                          num_anchors=p["num_anchors"], attn_impl=attn_impl)
    return cfg


def make_batch(p, device):
    g = torch.Generator(device="cpu").manual_seed(0)
    B, T = p["B"], p["T"]
    # token ranges track the preset's vocab: the h200 preset mirrors the real task
    # (ascii 0..255 encoder, image patches 256..511 decoder), tiny just scales it down.
    enc_hi = min(256, p["pad"])
    dec_lo, dec_hi = (256, 512) if p["pad"] >= 512 else (0, p["pad"])
    enc = torch.randint(0, enc_hi, (B, 96), generator=g).to(device)
    targets = torch.full((B, T), p["pad"], dtype=torch.long)
    real = min(T - 31, 481)
    targets[:, :real] = torch.randint(dec_lo, dec_hi, (B, real), generator=g)
    targets = targets.to(device)
    dec_in = torch.roll(targets, 1, dims=1)
    dec_in[:, 0] = p["pad"]
    return dict(input_ids=enc, decoder_input_ids=dec_in, targets=targets,
                encoder_padding_mask=(enc != p["pad"]),
                decoder_padding_mask=(dec_in != p["pad"]))


class Timer:
    """cuda events where available, wall clock otherwise. the synchronize is OUTSIDE the
    measured region on both ends."""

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


def bench_arm(p, attn_impl, device, iters, warmup, compile_model, amp_dtype):
    torch.manual_seed(0)
    cfg = build_config(p, attn_impl)
    model = pgptlformer.PGPT_Lformer(cfg).to(device)
    if compile_model:
        model = torch.compile(model)
    batch = make_batch(p, device)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)   # zero lr: weights stay fixed
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ctx = (torch.amp.autocast(device_type=dev.type, dtype=amp_dtype)
           if amp_dtype is not None else contextlib.nullcontext())
    timer = Timer(device)
    times = []

    def one():
        model.zero_grad(set_to_none=True)
        with ctx:
            _, losses, _ = model(**batch, return_logits=False, return_zloss=True)
            total = losses.total()
        total.backward()
        opt.step()

    for _ in range(warmup):
        one()
    for _ in range(iters):
        with timer.measure(times):
            one()
    times.sort()
    res = {
        "arm": attn_impl or "base",
        "step_ms_median": times[len(times) // 2],
        "step_ms_min": times[0],
        "step_ms_max": times[-1],
        "iters": iters,
        "amp_dtype": str(amp_dtype),
    }
    if dev.type == "cuda":
        res["peak_mem_mib"] = torch.cuda.max_memory_allocated() // 1024 // 1024
    return res


def bench_mask_build(p, device, iters, warmup):
    """the mask build in isolation. it is what decided the flex-vs-dense result, and it
    was previously attributed ~7ms with no measurement in the repo.

    also reports the traffic arithmetic: the dense [B,H,Q,KV] mask this path refuses to
    build, against the block tensors it does build. that is pure arithmetic and
    allocates nothing, so it is honest on any machine."""
    from mtp_head import MTPBlockHead
    torch.manual_seed(0)
    cfg = build_config(p, "flex")
    head = MTPBlockHead(cfg).to(device)
    B, T = p["B"], p["T"]
    A, K = min(p["num_anchors"], T), p["depth"]
    batch = make_batch(p, device)
    anchors, _ = head._select_anchors(batch["targets"].clone(), T, A)
    apq = anchors[:, :, None].expand(B, A, K).reshape(B, A * K)
    dec_pad = batch["decoder_padding_mask"]
    timer = Timer(device)

    blk_t = []
    for i in range(warmup + iters):
        rec = blk_t if i >= warmup else []
        with timer.measure(rec):
            head.block_masks(anchors, apq, dec_pad, T, A, K)
    blk_t.sort()

    borrow_bm, own_bm = head.block_masks(anchors, apq, dec_pad, T, A, K)

    def occupancy(bm, n_kvb):
        listed = bm.to_dense()[:, 0].bool()
        live = listed.float().mean().item()
        full_n = bm.full_kv_num_blocks.sum().item()
        total = listed.numel()
        return {"blocks_live": live, "blocks_skipped": 1.0 - live,
                "blocks_full": full_n / total, "n_kv_blocks": n_kvb}

    heads = p["heads"]
    return {
        "block_mask_ms_median": blk_t[len(blk_t) // 2],
        "borrow": occupancy(borrow_bm, T // FLEX_BLOCK),
        "own": occupancy(own_bm, (T + A * K) // FLEX_BLOCK),
        "traffic_borrow": fm.mask_traffic_report(B, A * K, T, FLEX_BLOCK, heads),
        "traffic_own": fm.mask_traffic_report(B, A * K, T + A * K, FLEX_BLOCK, heads),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default=None)
    ap.add_argument("--arms", nargs="*", default=["base", "dense", "flex"])
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    on_cuda = torch.device(device).type == "cuda"
    preset = a.preset or ("h200" if on_cuda else "tiny")
    p = PRESETS[preset]
    iters = a.iters if a.iters is not None else (20 if on_cuda else 3)
    warmup = a.warmup if a.warmup is not None else (5 if on_cuda else 1)
    compile_model = on_cuda and not a.no_compile
    # DTYPE PARITY: one autocast dtype for every arm. bf16 on cuda (16bpa, matching the
    # trainer); on cpu, fp32 with no autocast, because bf16 cpu kernels are emulated and
    # would make the comparison meaningless in a different direction.
    amp_dtype = torch.bfloat16 if on_cuda else None

    print(f"device={device} preset={preset} iters={iters} warmup={warmup} "
          f"compile={compile_model} autocast={amp_dtype}")
    print(f"shapes: B={p['B']} T={p['T']} dim={p['dim']} layers={p['num_layers']} "
          f"A={p['num_anchors']} K={p['depth']} W={p['own_window']}")
    if not on_cuda:
        print("\n!! CPU RUN: this proves the harness runs and the arms produce numbers.\n"
              "!! it says NOTHING about relative arm speed -- flex_attention and SDPA have\n"
              "!! unrelated cpu fallbacks. real numbers require the H200 (--preset h200).\n")

    results = {"device": device, "preset": preset, "shapes": p, "torch": torch.__version__,
               "compile": compile_model, "arms": []}
    for arm in a.arms:
        impl = None if arm == "base" else arm
        r = bench_arm(p, impl, device, iters, warmup, compile_model, amp_dtype)
        results["arms"].append(r)
        mem = f" peak {r['peak_mem_mib']} MiB" if "peak_mem_mib" in r else ""
        print(f"  {arm:<8} {r['step_ms_median']:8.2f} ms/step (median of {iters};"
              f" min {r['step_ms_min']:.2f} max {r['step_ms_max']:.2f}){mem}")

    base = next((r for r in results["arms"] if r["arm"] == "base"), None)
    if base:
        for r in results["arms"]:
            if r["arm"] != "base":
                r["vs_base"] = r["step_ms_median"] / base["step_ms_median"]
                print(f"  {r['arm']:<8} = {r['vs_base']:.3f}x base")

    if "flex" in a.arms:
        mb = bench_mask_build(p, device, iters, warmup)
        results["mask_build"] = mb
        print(f"\nmask build (both BlockMasks, once per step -- the two borrow layers "
              f"share one): {mb['block_mask_ms_median']:.3f} ms")
        for k in ("borrow", "own"):
            s = mb[k]
            t = mb["traffic_" + k]
            print(f"  {k:<7} {FLEX_BLOCK}x{FLEX_BLOCK} tiles: "
                  f"{s['blocks_skipped']:.1%} skipped, {s['blocks_full']:.1%} full "
                  f"(no mask_mod), {s['blocks_live'] - s['blocks_full']:.1%} partial")
            print(f"          traffic: dense [B,H,Q,KV] would be "
                  f"{t['dense_mask_bytes']/1e6:.1f} MB; block tensors are "
                  f"{t['block_total_bytes']/1e3:.1f} KB ({t['ratio_dense_over_block']:.0f}x)")

    if a.json:
        with open(a.json, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
