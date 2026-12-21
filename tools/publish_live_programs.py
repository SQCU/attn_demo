"""Publish paired live streams, full recipes and replay measurements."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import cache
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
from random import Random
import subprocess
import sys
import time
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.live_guest import av_stage as av
from codec.sit_configuration_io import load_configuration
from src.artifact_publication import atomic_binary_publication, file_sha256, write_json_atomic
from src.data.dataset_service import DatasetBlobDescriptor, make_dataset_descriptor, publish_dataset_descriptor
from src.data.header import LIVE_FIELDS, LiveReader

host = cache(av.library)


class Source(NamedTuple):
    family: int
    history: int
    split: str
    recipe: av.Recipe
    words: bytes | None
    schedules: dict
    profile: str


def partitions(config, rng):
    left, right = config["ticks"]
    while True:
        low = [rng.randint(*config["low"]) for _ in range(rng.randint(2, 4))]
        n = sum(low)
        if left <= n <= right:
            break
    a, b = config["high"]
    high = []
    k = n
    while k:
        m = rng.choice([i for i in range(a, b+1) if k == i or k-i >= a])
        high.append(m)
        k -= m
    return dict(aot=[n], low=low, high=high)


def population(config):
    rng = Random(config["seed"])
    groups = [k for k, n in config["rules"].items() for _ in range(n)]
    sources, seen = [], set()
    duplicates = 0
    for shape in av.SHAPES:
        w, lag, _, depth = shape
        for group in groups:
            while True:
                rules = av.sample_rules(shape, rng)
                table = shape, tuple(layer.rows for layer in rules.layers)
                if table not in seen:
                    break
                duplicates += 1
            family = len(seen)
            seen.add(table)
            for h in range(config["histories"]):
                split = group
                if [lag, depth] == config["hold_lag_depth"]:
                    split = "shape"
                elif group == "train" and h == config["histories"]-1:
                    split = "seen"
                recipe = av.Recipe(rules, rng.randbytes(w*lag))
                lengths = partitions(config, rng)
                sources.append(Source(family, h, split, recipe, None, lengths, config["profile"]))
                if split == config["null_on"]:
                    words = rng.randbytes(4*lengths["aot"][0])
                    sources.append(Source(family, h, "iid", recipe, words, lengths, config["profile"]))
    return sources, duplicates


def independent_bits(changes):
    """Exact probability of the recovered body under independent words."""
    p, g, r, a, v = changes.T
    state = np.bitwise_xor.accumulate(g)
    cost = np.sum(-np.log2(np.where(changes[:, :2], 1/32, 31/32)))
    present = r != 0
    cost += np.sum(-np.log2(np.where(present, 1/16, 7/8)))
    for s, x in ((r, a), (a*(1-2*state), v)):
        rate = np.where(s, 7/8, 1/32)
        sign = np.where(s, np.where(x == s, 7/8, 1/8), 1/2)
        cost += np.sum(-np.log2(np.where(x, rate*sign, 1-rate)))
    return float(cost)


def spelling(profile, guest, values, lengths):
    sender = LiveReader(profile).start(guest)
    i = 0
    for n in lengths:
        sender.release(values[i:i+n])
        i += n
    return sender.finish()


def replay(reader):
    return np.concatenate([r.render() for r in reader.releases])


def publish_episode(source):
    family, history, split, recipe, words, schedules, profile = source
    rich = profile == "prism"
    guest = recipe.rules.guest
    n = schedules["aot"][0]
    lib = host()
    err, timings = Counter(), Counter()
    episode = dict(family=family, history=history, split=split, shape=recipe.rules.shape, ticks=n)
    if words is None or rich:
        recipe_writer = LiveReader("recipe").start(guest, recipe).release(n).finish()
        program = LiveReader("recipe").read(recipe_writer.wire)
        err["recipe_mismatch"] += program.recipe != recipe
        episode.update(recipe=recipe_writer.wire.hex(), recipe_ids=len(recipe_writer.tokens)-1)
    if rich:
        from src.data.live_guest import prism
        orchestra = prism.Conductor(lib, program.recipe, words)
        reference = prism.Recorder(guest).capture(orchestra.advance(n))
    elif words is None:
        reference = av.Controller(lib, program.recipe).advance(n)[0]
    else:
        reference = av.independent(lib, np.frombuffer(words, "<u4"))
    if words is not None:
        episode.update(words=words.hex(), guest=guest)
    episode["q0"] = None if rich else independent_bits(reference)
    episode["capture"] = hashlib.sha256(guest.load()+reference.tobytes()).hexdigest()
    episode["events"] = np.count_nonzero(reference, axis=0).tolist()
    products = []
    for schedule, lengths in schedules.items():
        writer = LiveReader(profile).start(guest)
        source_stage, receiver_stage = av.Stage(lib, guest), av.Stage(lib, guest)
        if rich:
            simulator = prism.Conductor(lib, recipe, words)
            recorder = prism.Recorder(guest)
        else:
            simulator = av.Controller(lib, recipe) if words is None else None
            recorder = av.Recorder(lib, guest)
        byte_reader = LiveReader(profile)
        pos, offset = 0, 0
        for m in lengths:
            # Capture and observe just this release. The next one does not
            # exist yet on the live path. The reference is a scoring operand.
            if rich:
                capture = simulator.advance(m)
            else:
                actual = simulator.advance(m)[0] if simulator else reference[pos:pos+m]
                capture = source_stage.play(actual)
            t0 = time.perf_counter()
            observed = recorder.capture(capture) if rich else recorder.observe(capture)
            writer.release(observed)
            t1 = time.perf_counter()
            for j in range(offset, len(writer.wire)):
                byte_reader.read(writer.wire[j:j+1])
                err["partial_bytes"] += bool(byte_reader.available)
            offset = len(writer.wire)
            recovered = byte_reader.releases[-1].render()
            restored = prism.perform_on(receiver_stage, recovered) if rich else receiver_stage.play(recovered)
            t2 = time.perf_counter()
            timings[schedule+"_encode"] += t1-t0
            timings[schedule+"_decode_and_play"] += t2-t1
            err["event_discrepancies"] += int(np.count_nonzero(recovered != reference[pos:pos+m]))
            for name, x, y in zip(capture._fields, capture, restored):
                if isinstance(x, tuple):
                    err[name+"_discrepancies"] += sorted(x) != sorted(y)
                else:
                    err[name+"_discrepancies"] += int(np.count_nonzero(x != y))
            pos += m
        writer.finish()
        byte_reader.read(writer.wire[offset:])
        reader = LiveReader(profile).consume(writer.tokens[1:])
        for rec in (byte_reader, reader):
            err["wire_mismatch"] += rec.wire != writer.wire
            err["id_mismatch"] += rec.tokens != writer.tokens
            err["frontier_mismatch"] += rec.cuts != writer.cuts
            err["binding_mismatch"] += rec.features != writer.features
            err["unfinished"] += rec.pending is not None
        canon = spelling(profile, reader.guest, replay(reader), lengths)
        err["retokenized_mismatch"] += canon.tokens != writer.tokens
        err["digits"] += len(reader.labels)
        err["bytes"] += len(reader.wire)
        err["escapes"] += reader.labels.count("escape")
        err["sibling_paths"] += sum(i in (-2, -3) for i in reader.peers)
        err["distinct_value_digits"] += reader.peers.count(-4)
        err["releases"] += len(lengths)
        costs = {}
        if rich:
            framing = 5+len(lengths)+sum(x>=255 for x in lengths)
            raw_bits = [sum(v.bit_length() for v in fields) for fields in
                        (prism.LEVELS[:prism.SPLIT], prism.LEVELS[prism.SPLIT:])]
            costs["dense_fields"] = (framing-3+sum((m*b+7)//8 for m in lengths for b in raw_bits),
                                     framing+n*prism.CHANNELS)
        for name in (() if rich else ("tuples", "block")):
            dense = spelling(name, guest, reference, lengths)
            costs[name] = (len(dense.wire), len(dense.tokens)-1)
            # Dense controls are replayed on the first history of each rule.
            if history == 0:
                parsed = LiveReader(name).read(dense.wire)
                err["dense_episodes"] += 1
                err["dense_discrepancies"] += int(np.count_nonzero(replay(parsed) != reference))
        cuts = [(x.ticks, x.ids, x.octets) for x in reader.cuts if x.kind in ("coarse", "detail")]
        info = dict(schedule=schedule, ids=len(reader.tokens), octets=len(reader.wire),
                    releases=len(lengths), peak=max(lengths), first=lengths[0], costs=costs)
        # Prefix-only annotations are derived independently from the IDs.
        # Retrospective labels and alternative paths live in a separate blob.
        bindings = np.asarray(reader.features, "<u2")
        scoring = np.asarray([(LIVE_FIELDS.index(y), p) for y, p in zip(reader.labels, reader.peers)], "<i2")
        products.append((info, {
            "ids.bin": np.asarray(reader.tokens, "<u2").tobytes(),
            "wire.bin": bytes(reader.wire), "binding.bin": bindings.tobytes(),
            "scoring.bin": scoring.tobytes(), "cuts.bin": np.asarray(cuts, "<u2").tobytes(),
        }))
    return episode, products, err, timings


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    conf = load_configuration(args.configuration).values
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    sources, duplicates = population(conf)
    print(f"capturing {len(sources)} performances", flush=True)
    files, catalog, episodes, seen = {}, [], [], {}
    counts, timings = Counter(), Counter()
    by_group = defaultdict(Counter)
    with ExitStack() as stack, mp.get_context("spawn").Pool(conf["workers"]) as pool:
        for i, (run, products, err, timing) in enumerate(pool.imap(publish_episode, sources, chunksize=4)):
            counts.update(err)
            timings.update(timing)
            key = run["capture"]
            if key in seen:
                counts["duplicate_captures_excluded"] += 1
                continue
            seen[key] = len(episodes)
            episodes.append(run)
            for doc, blobs in products:
                doc["episode"] = len(episodes)-1
                for name, payload in blobs.items():
                    if name not in files:
                        files[name] = stack.enter_context(atomic_binary_publication(root / name))
                    f = files[name]
                    f.write(payload)
                catalog.append(doc)
                for k in ("all", run["split"]):
                    acc = by_group[k+"_"+doc["schedule"]]
                    acc.update(dict(n=1, ticks=run["ticks"], ids=doc["ids"]-1, octets=doc["octets"],
                                    framing=6+doc["releases"]-1+int(doc["schedule"]=="aot" and run["ticks"]>=255),
                                    first=doc["first"], releases=doc["releases"]))
                    if run["q0"] is not None:
                        acc.update(q0=run["q0"])
                    for kind, (size, count) in doc["costs"].items():
                        acc.update({kind+"_octets": size, kind+"_ids": count})
            if (i+1) % 512 == 0:
                print(i+1, round(time.perf_counter()-t0, 2), flush=True)
    authority = dict(data=revision(ROOT), guest=revision(Path(av.__file__).parent), config=conf)
    write_json_atomic(root/"catalog.json", dict(documents=catalog, episodes=episodes, **authority))
    names = [*files, "catalog.json"]
    descriptor = make_dataset_descriptor(conf["identity"], [
        DatasetBlobDescriptor(name, file_sha256(root/name), (root/name).stat().st_size) for name in names
    ])
    publish_dataset_descriptor(root, descriptor)
    report = dict(**authority, digest=descriptor.digest, documents=len(catalog),
                  episodes=len(episodes), tables=len({e["family"] for e in episodes}),
                  resampled_tables=duplicates, observations=counts, groups=by_group, worker_seconds=timings,
                  splits=Counter(e["split"] for e in episodes), seconds=time.perf_counter()-t0,
                  shortest=min(e["ticks"] for e in episodes), longest=max(e["ticks"] for e in episodes),
                  max_ids=max(d["ids"] for d in catalog))
    write_json_atomic(root/"replay.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "groups"}, indent=2))


if __name__ == "__main__":
    main()
