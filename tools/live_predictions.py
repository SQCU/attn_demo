"""Inference on the same prefix grammar and address plan used in training."""
from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from src.data.live_guest import av_stage as av
from live_stream_data import Corpus
from src.dnn.modules.stream_engram import StreamGPT, addresses, allocate
from src.data.dataset_service import read_dataset_blob
from src.data.header import LIVE_VOCABULARY, LiveReader


def canonicalize(guest, stream, values):
    result = LiveReader(stream.profile).start(guest)
    pos = 0
    for r in stream.releases:
        result.release(values[pos:pos+r.length])
        pos += r.length
    if stream.pending is None:
        result.finish()
    return result


def public_values(stream):
    return np.concatenate([release.render() for release in stream.releases])


class Archive(Corpus):
    def __init__(self, descriptor, discovery):
        super().__init__(descriptor, discovery, include_wire=True)
        self.starts = np.cumsum([0]+[d["octets"] for d in self.docs])
        self.lib = av.library()
        self.profile = self.catalog["config"].get("profile", "sparse")

    def document(self, i):
        source = self.episodes[self.docs[i]["episode"]]
        wire = self.wire[self.starts[i]:self.starts[i+1]]
        reader = LiveReader(self.profile).read(wire)
        if self.profile == "prism":
            from src.data.live_guest import prism
            recipe = LiveReader("recipe").read(bytes.fromhex(source["recipe"])).recipe
            words = bytes.fromhex(source["words"]) if "words" in source else None
            stage = prism.Conductor(self.lib, recipe, words)
            capture = prism.Recorder(recipe.rules.guest).capture(stage.advance(source["ticks"]))
        elif "recipe" in source:
            recipe = LiveReader("recipe").read(bytes.fromhex(source["recipe"])).recipe
            capture = av.Controller(self.lib, recipe).advance(source["ticks"])[0]
        else:
            capture = av.independent(self.lib, np.frombuffer(bytes.fromhex(source["words"]), "<u4"))
        j = self.offsets[i]
        targets = self.targets[j:j+self.lengths[i]]
        return source, reader, capture, int(np.count_nonzero(targets != reader.tokens[1:]))


class Pull(NamedTuple):
    reader: LiveReader
    inherited: int
    supplied: list
    seed: int
    temperature: float
    prompt_bytes: int | None
    chosen_bits: dict
    sampled_mass: dict


class Decoder:
    """The next conditional sees complete IDs only. Evidence inside the next
    digit restricts its branches, without creating an artificial BOS or ID."""
    def __init__(self, folder):
        self.report = json.loads((folder/"report.json").read_bytes())
        spec = self.report
        cfg = spec["config"]["model"]
        self.layers = cfg["engram_layers"]
        self.arm = allocate(cfg, spec["allocation"]["kind"], spec["allocation"]["percent"])
        self.model = StreamGPT(cfg, self.arm, LIVE_VOCABULARY, spec["seed"])
        self.model.load_weights(str(folder/"model.safetensors"))
        self.model.eval()
        self.biases = [mx.array(b, mx.float32) for b in json.loads((folder/"routing.json").read_bytes())]
        mx.eval(self.model.parameters(), self.biases)

    def predict(self, reader, last=False, cache=None):
        n = len(reader.features)
        start = cache[0].get("position", 0) if cache else 0
        # Preserve both serial lags. Earlier inputs are already represented
        # by the attention cache and nine normalized convolution taps.
        first = max(start-2, 0)
        skip = start-first
        ids = np.asarray(reader.tokens[first:n], np.uint32)
        pos = np.arange(first,n,dtype=np.int32)
        keys = addresses(ids, pos, np.asarray(reader.features[first:n], np.uint32),
                         LIVE_VOCABULARY, self.arm, self.layers)
        rows = tuple(mx.array(k[skip:]) for k in keys)
        logits, _, _ = self.model(mx.array(ids[skip:]), [], mx.array(pos[skip:]), rows, self.biases, cache)
        if cache is not None:
            mx.eval(logits, cache)
        return np.asarray(logits[-1] if last else logits, dtype=np.float64)

    def draw(self, original, seed, *, cut, temperature=1., lengths=True,
             ceiling=1024, max_ids=4096):
        """Generate to the observed schedule, or let the model choose tags.

        A free run stops at a real boundary if it exceeds its display limit.
        An unobserved end remains missing, never fabricated.
        """
        if not 1 <= cut <= len(original.wire) or not 0 <= temperature <= 3:
            raise ValueError("invalid cut or temperature")
        reader = LiveReader(original.profile).read(original.wire[:cut])
        inherited = len(reader.tokens)-1
        schedule = [token for token in original.tokens[1:] if token < 256]
        t = sum(token < 256 for token in reader.tokens[1:])
        rng = np.random.default_rng(seed)
        supplied, chosen, mass = [], {}, {}
        cache = [{} for _ in self.model.blocks]
        while reader.pending is not None:
            if not lengths and reader.pending.role == 12 and (
                    reader.ticks >= ceiling or len(reader.tokens)-1 >= max_ids):
                break
            if lengths and reader.pending.bank == 0:
                supplied.append(len(reader.tokens)-1)
                token = schedule[t]
                t += 1
            else:
                domain = reader.legal()
                pred = self.predict(reader, last=True, cache=cache)
                scores = pred[domain.start:domain.stop]
                if temperature == 0:
                    token = domain.start+int(np.argmax(scores))
                    probability = 1.
                else:
                    w = np.exp((scores-scores.max())/temperature)
                    w /= w.sum()
                    token = domain.start+int(rng.choice(len(w), p=w))
                    probability = float(w[token-domain.start])
                chosen[len(reader.tokens)-1] = (np.logaddexp.reduce(pred)-pred[token])/math.log(2)
                mass[len(reader.tokens)-1] = probability
            reader.push(token)
        return Pull(reader, inherited, supplied, seed, temperature, cut, chosen, mass)


def score_trace(logits, stream, top=5):
    """Raw, interval-normalized and top conditional probabilities per ID."""
    rows = []
    for x, target, (_, _, lo, q) in zip(logits, stream.tokens[1:], stream.features, strict=True):
        m = x.max()
        denom = m+math.log(np.exp(x-m).sum())
        a = x[lo:lo+q]
        norm = a.max()+math.log(np.exp(a-a.max()).sum())
        best = np.argsort(-a)[:top]
        rows.append([round((denom-x[target])/math.log(2), 6),
                     round((norm-x[target])/math.log(2), 6),
                     round(-math.expm1(norm-denom), 7),
                     [[lo+int(i), round(math.exp(a[i]-norm), 7)] for i in best]])
    return rows


def digit_trace(stream):
    # The sole interpreter determines all bit spans, roles and pass boundaries.
    cursor = LiveReader(stream.profile)
    occurrences = iter((offset+t, f, v) for offset, r in offsets(stream)
                       for group in (r.coarse, r.detail or ()) for t, f, v in group)
    rows = []
    for token in stream.tokens[1:]:
        bit = 8*len(cursor.wire)+cursor.fill
        width = cursor.width
        before = cursor.ticks
        p, role, bank, choices = cursor.features[-1]
        rank = cursor.base + token-bank
        cursor.push(token)
        tag = cursor.labels[-1]
        i, v = before, None
        if tag == "site":
            from src.data.live_guest import prism
            selected = next(occurrences)
            i, f, _ = selected
            v = prism.FIELDS[f]
        elif bank % 256 == 224:
            i, _, v = selected
        elif tag in ("patch", "presentation", "write", "audio", "video"):
            i, _, v = next(occurrences)
        elif tag in ("close", "escape"):
            i = before-1 if tag == "close" else None
        elif tag == "framing":
            tag = ("end" if cursor.pending is None else
                   "extend" if cursor.pending.role == 13 else "release")
            v = cursor.ticks-before if cursor.ticks > before else None
        elif tag == "setup":
            v = token-bank
            tag = ("seed", "opcode", "add", "constant")[role]
        rows.append([token, bit, width, tag, i, v, p, role, bank, choices, rank])
    return rows


def offsets(stream):
    offset = 0
    for r in stream.releases:
        yield offset, r
        offset += r.length


def byte_trace(stream):
    prefix = LiveReader(stream.profile)
    result = [[0, 0, 0, 0, 0, 0]]
    coarse = fine = 0
    for i in range(len(stream.wire)):
        first = len(prefix.cuts)
        prefix.read(stream.wire[i:i+1])
        for cut in prefix.cuts[first:]:
            if cut.kind == "coarse":
                coarse = cut.ticks
            if cut.kind == "detail":
                fine = cut.ticks
        result.append([len(prefix.tokens)-1, coarse, fine, prefix.ticks,
                       prefix.available, prefix.incoming])
    return result


def samples(lib, stream, changes=None):
    if changes is None:
        changes = public_values(stream)
    return av.Stage(lib, stream.guest).play(changes)


def proof(lib, stream, source=None):
    values = public_values(stream)
    rich = stream.profile == "prism"
    if rich:
        from src.data.live_guest import prism
        performance = prism.performed(lib, stream.guest, values)
        recorded = prism.Recorder(stream.guest).capture(performance)
        with prism.Player(stream.guest) as player:
            capture = player.play(recorded, performance.guest)
    else:
        capture = samples(lib, stream, values)
        recorded = av.Recorder(lib, stream.guest).observe(capture)
    encoded = canonicalize(stream.guest, stream, recorded)
    decoded = LiveReader(stream.profile).read(encoded.wire)
    evidence = dict(
        byte_exact=encoded.wire == stream.wire,
        id_exact=decoded.tokens == stream.tokens,
        binding_exact=decoded.features == stream.features,
        observation_exact=np.array_equal(recorded, values),
        sha256=hashlib.sha256(stream.wire).hexdigest(),
    )
    if source is not None:
        if rich:
            with prism.Player(stream.guest) as player:
                ref = player.play(source, prism.dispatch(lib, stream.guest, source))
        else:
            ref = samples(lib, stream, source)
        evidence["differences"] = {k:int(np.count_nonzero(x != y))
                                   for k, x, y in zip(capture._fields, capture, ref)}
    if rich:
        evidence["pcm_sha256"] = hashlib.sha256(capture.pcm).hexdigest()
    return evidence, capture


def payload(lib, stream, source=None):
    evidence, full = proof(lib, stream, source)
    fields = public_values(stream)
    if stream.profile == "prism":
        from src.data.live_guest import prism
        return dict(proof=evidence, wire=stream.wire.hex(), digits=digit_trace(stream),
                    bytes=byte_trace(stream), cuts=stream.cuts, code=stream.guest.load().hex(),
                    events=fields.tolist(), trace=prism.dispatch(lib, stream.guest, fields).tolist(),
                    lengths=[r.length for r in stream.releases])
    coarse = fields.copy()
    coarse[:, 3:] = 0
    base = samples(lib, stream, coarse)
    def binary(a):
        return base64.b64encode(a).decode()
    # Transport for the self-contained inspector only. Exact integer
    # differencing keeps the embedded reference frames and PCM small.
    level = base.pcm.reshape(-1)
    slope = np.diff(level, prepend=np.int16(0))
    gradient = np.diff(slope, prepend=np.int16(0))
    raster = np.diff(base.image, axis=2, prepend=np.uint8(0))
    corners = np.diff(raster, axis=1, prepend=np.uint8(0))
    return dict(
        proof=evidence, wire=stream.wire.hex(), digits=digit_trace(stream),
        bytes=byte_trace(stream), cuts=stream.cuts, code=stream.guest.load().hex(),
        events=fields.tolist(), trace=full.trace.tolist(),
        pcm=[binary(gradient), binary(full.pcm-base.pcm)],
        pixels=[binary(corners), binary(full.image-base.image)],
    )


def recording(archive, doc, models):
    source, stream, changes, mismatches = archive.document(doc)
    info = payload(archive.lib, stream, changes)
    info["proof"]["archived_id_mismatch"] = mismatches
    info["scores"] = {key: score_trace(net.predict(stream), stream) for key, net in models.items()}
    return info, stream


def continuation(lib, model, original, cut, seed, temperature):
    draw = model.draw(original, seed, cut=cut, temperature=temperature)
    stream = draw.reader
    result = payload(lib, stream)
    result["proof"]["prefix_exact"] = stream.wire[:cut] == original.wire[:cut]
    rows = score_trace(model.predict(stream), stream)
    err = [abs(bits-rows[i][0]) for i,bits in draw.chosen_bits.items()]
    result["proof"]["mean_incremental_bit_error"] = sum(err)/max(len(err),1)
    result["proof"]["max_incremental_bit_error"] = max(err, default=0.)
    result.update(inherited=draw.inherited, supplied=draw.supplied, seed=seed, cut=cut,
                  temperature=temperature, sampled=draw.sampled_mass,
                  scores={model.report["name"]: rows})
    return result
