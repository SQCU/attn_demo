"""Train matched causal decoders and score the actual recovered live streams."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from live_stream_data import ROOT, Corpus, settings
from src.dnn.modules.stream_engram import StreamGPT, HEADS, allocate
from src.artifact_publication import write_json_atomic, file_sha256
from src.data.header import LIVE_VOCABULARY, LIVE_FIELDS


def grid(config):
    g, cfg = config["grid"], config["model"]
    for name in g["reference"]:
        yield allocate(cfg, name, 0)
    for x in g["percent"]:
        for name in g["neighborhoods"]:
            yield allocate(cfg, name, x)


def build_optimizer(cfg, steps, memory):
    warm = max(1, round(cfg["warm_fraction"]*steps))
    tail = cfg["tail_factor"]
    def adam(peak):
        def schedule(step):
            t = (step+1).astype(mx.float32)
            f = mx.maximum(t-warm, 0)/max(1, steps-warm)
            anneal = tail + (1-tail)*0.5*(1+mx.cos(math.pi*f))
            return peak*mx.minimum(t/warm, 1.)*anneal
        return optim.AdamW(schedule, betas=cfg["betas"], weight_decay=cfg["weight_decay"],
                           bias_correction=True)
    base = adam(cfg["lr"])
    if not memory:
        return base
    return optim.MultiOptimizer([adam(cfg["memory_lr"]), base],
                                [lambda path, w: path.endswith(".rows")])


def loss(model, x, stops, position, rows, biases, y):
    logits, loads, gates = model(x, stops, position, rows, biases)
    return nn.losses.cross_entropy(logits, y, reduction="mean"), loads, gates


def group_norms(grad):
    """Data gradients before clipping, regularization, or the parameter update."""
    sums = {}
    for path, tensor in tree_flatten(grad):
        if path.endswith(".rows"):
            key = "lookup"
        elif ".memory." in path:
            key = "gate_and_projection"
        elif ".router." in path:
            key = "routing"
        elif path.endswith((".first", ".second")):
            key = "experts"
        elif ".ff." in path:
            key = "shared_swiglu"
        elif path.startswith(("head.", "token.")):
            key = path.split(".")[0]
        else:
            key = "attention_and_norm"
        sums[key] = sums.get(key, 0.)+mx.sum(mx.square(tensor))
    norms = {k:mx.sqrt(v) for k,v in sums.items()}
    mx.eval(norms)
    return {k:float(v) for k,v in norms.items()}


def train(model, arm, corpus, cfg, seed, folder):
    rng = np.random.default_rng(seed)
    samples = corpus.select(["train"])
    epochs = [list(corpus.batches(rng.permutation(samples), cfg["target_ids"]))
              for _ in range(cfg["epochs"])]
    nstep = sum(map(len, epochs))
    optimizer = build_optimizer(cfg, nstep, arm.slots > 0)
    value_grad = nn.value_and_grad(model, loss)
    biases = [mx.zeros((e,)) for e in arm.experts]
    mx.eval(model.parameters(), biases)
    start = time.perf_counter()
    history = []
    n = step = 0
    total_cost = last_cost = 0.
    last_n = 0
    with (folder/"learning.jsonl").open("x") as log:
        for epoch, batches in enumerate(epochs, 1):
            for names in batches:
                x, stops, pos, rows, y, _ = corpus.pack(names)
                (cost, loads, gates), grad = value_grad(model, x, stops, pos, rows, biases, y)
                groups = group_norms(grad) if step in (0, nstep-1) or names is batches[-1] else {}
                grad, norm = optim.clip_grad_norm(grad, cfg["clip_norm"])
                optimizer.update(model, grad)
                if loads:
                    biases = [b + cfg["router_bias_rate"]*mx.sign(count.mean()-count)
                              for b, count in zip(biases, loads, strict=True)]
                step += 1
                n += y.size
                total_cost = total_cost + cost*y.size
                mx.async_eval(model.parameters(), optimizer.state, biases, total_cost, norm, gates, loads)
                if step in (1, 10, nstep) or step % cfg["report_updates"] == 0 or names is batches[-1]:
                    now = float(total_cost)
                    elapsed = time.perf_counter()-start
                    row = dict(epoch=epoch, step=step, ids=n, seconds=elapsed, ids_s=n/elapsed,
                               bits_id=(now-last_cost)/((n-last_n)*math.log(2)), grad_norm=float(norm),
                               gradient_groups=groups, gate=[float(x) for x in gates],
                               load_cv=[float(mx.std(x)/x.mean()) for x in loads])
                    history.append(row)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    print(f"  {epoch} {step:5}/{nstep}  {row['bits_id']:.4f} b/ID "
                          f"{n/elapsed:,.0f} ID/s  {elapsed:.1f}s", flush=True)
                    last_cost, last_n = now, n
    model.save_weights(str(folder/"model.safetensors"))
    write_json_atomic(folder/"routing.json", [b.tolist() for b in biases])
    return biases, history


# The legal interval and the alternative labels are scoring operands only.
COLUMNS = ("digits", "raw_bits", "legal_bits", "invalid_mass", "support_bits", "value_bits")
PHASES = ("setup_and_length", "coarse", "detail")


def cost_columns(logits, y, binding, scoring):
    start, count = mx.array(binding[:, 2:].astype(np.int32)).T
    alt = mx.array(scoring[:, 1].astype(np.int32))
    j = mx.arange(256)
    # This bounded interval is at most one bank per token. Never a dense
    # position-by-site causal relation.
    indices = mx.minimum(start[:, None]+j, logits.shape[-1]-1)
    legal = mx.take_along_axis(logits, indices, axis=-1)
    selected = mx.take_along_axis(logits, y[:, None], axis=-1)[:, 0]
    rival = mx.take_along_axis(logits, mx.maximum(alt, 0)[:, None], axis=-1)[:, 0]
    constrained = mx.logsumexp(mx.where(j < count[:, None], legal, -mx.inf), axis=-1)
    denom = mx.logsumexp(logits, axis=-1)
    raw = (denom-selected)/math.log(2)
    conditioned = (constrained-selected)/math.log(2)
    invalid = -mx.expm1(constrained-denom)
    paired = mx.where(alt >= 0, mx.logaddexp(rival, selected)-selected, 0.)/math.log(2)
    value = mx.where(alt == -4, conditioned, paired)
    return mx.stack([mx.ones_like(raw), raw, conditioned, invalid, conditioned-value, value], axis=1)


def evaluate(model, biases, corpus, config, folder):
    cfg = config["evaluation"]
    start = time.perf_counter()
    model.eval()
    names = corpus.select(cfg["splits"])
    values = np.zeros((len(corpus.docs), len(PHASES), len(COLUMNS)), np.float64)
    fields = np.zeros((len(corpus.docs), len(LIVE_FIELDS), len(COLUMNS)), np.float64)
    unresolved = 0
    for docs in corpus.batches(names, cfg["target_ids"]):
        x, stops, pos, rows, y, ix = corpus.pack(docs)
        scores = corpus.scoring[ix]
        unresolved += int(np.isin(scores[:, 1], (-2, -3)).sum())
        logits, _, _ = model(x, stops, pos, rows, biases)
        result = np.asarray(cost_columns(logits, y, corpus.binding[ix], scores))
        owner = np.repeat(docs, corpus.lengths[docs])
        phase = np.maximum(corpus.binding[ix, 2].astype(np.int32)//256-1, 0)
        np.add.at(values, (owner, phase), result)
        np.add.at(fields, (owner, scores[:, 0]), result)
    np.savez_compressed(folder/"score.npz", doc=names.astype(np.int32), phase=values[names],
                        field=fields[names], phases=PHASES, fields=LIVE_FIELDS, columns=COLUMNS)
    result = {}
    for split in cfg["splits"]:
        idx = corpus.select([split])
        ticks = sum(corpus.episodes[corpus.docs[i]["episode"]]["ticks"] for i in idx)
        complete = values[idx].sum(axis=(0, 1))
        n, raw, legal, invalid, site, sign = values[idx, 1:].sum(axis=(0, 1))
        result[split] = dict(documents=len(idx), ticks=ticks, all_bits_id=complete[1]/complete[0],
                             all_bits_tick=complete[1]/ticks, body_ids=int(n),
                             raw_bits_tick=raw/ticks, legal_bits_tick=legal/ticks,
                             invalid_mass=invalid/n, support_bits_tick=site/ticks, value_bits_tick=sign/ticks)
    return dict(scores=result, cross_digit_alternatives=unresolved, evaluation_seconds=time.perf_counter()-start)


def run(config, corpus, destination, arm, seed, code):
    name = f"{arm.kind}-{arm.percent:g}-{seed}"
    folder = destination/name
    folder.mkdir()
    t0 = time.perf_counter()
    cfg = config["model"]
    corpus.plan_rows(arm, cfg["engram_layers"])
    address_seconds = time.perf_counter()-t0
    mx.reset_peak_memory()
    model = StreamGPT(cfg, arm, LIVE_VOCABULARY, seed)
    inventory = model.inventory(arm)
    spec = dict(name=name, data=corpus.digest, config=config, seed=seed, revision=code,
                allocation=arm._asdict(), parameters=inventory,
                addresses=HEADS[arm.kind] if arm.slots else [], address_seconds=address_seconds)
    write_json_atomic(folder/"model.json", spec)
    print(name, inventory, flush=True)
    biases, history = train(model, arm, corpus, config["training"], seed, folder)
    peak = mx.get_peak_memory()
    result = evaluate(model, biases, corpus, config, folder)
    report = dict(**spec, **result, training=history[-1], train_peak_bytes=peak,
                  peak_bytes=mx.get_peak_memory(), wall=time.perf_counter()-t0,
                  files={p.name: file_sha256(p) for p in sorted(folder.iterdir()) if p.is_file()})
    write_json_atomic(folder/"report.json", report)
    print(name, result["scores"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("descriptor", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", type=str, nargs="+", help="named arm(s) of the configured grid")
    parser.add_argument("--seed", type=int, nargs="+")
    parser.add_argument("--first", nargs="+", default=(), help="prioritize these configured arms for playback")
    args = parser.parse_args()
    config = settings(args.configuration)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    code = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    corpus = Corpus(args.descriptor, config["discovery"])
    print(mx.default_device(), mx.device_info(), corpus.digest, corpus.metrics, flush=True)
    order = {name:i for i,name in enumerate(args.first)}
    arms = sorted(grid(config), key=lambda a: order.get(f"{a.kind}-{a.percent:g}", len(order)))
    for arm in arms:
        if args.only and f"{arm.kind}-{arm.percent:g}" not in args.only:
            continue
        for seed in config["training"]["seeds"]:
            if args.seed and seed not in args.seed:
                continue
            run(config, corpus, output, arm, seed, code)


if __name__ == "__main__":
    main()
