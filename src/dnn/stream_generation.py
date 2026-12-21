"""Grammar-conditioned next-ID draws from bounded held-out PAL prefixes."""
from __future__ import annotations

import math
from random import Random

import mlx.core as mx

from src.artifact_publication import write_json_atomic
from src.data.enclosure_documents import Span
from src.data.header import VolumeReader


def released(runtime, document, boundary):
    """Transport may prefetch. Only the reader's committed prefix reaches MLX."""
    reader = VolumeReader()
    length = runtime.config["training"]["rows_per_partition"]
    for start in range(0,document.ids,length):
        batch = runtime.read([Span(document,start,min(length,document.ids-start))])
        for token in batch.target.tolist():
            reader.push(token)
            if reader.cuts and reader.cuts[-1].kind==boundary:
                return reader
    raise ValueError(f"{boundary} does not occur in the released stream")


class Conditional:
    """Cache attention, the last two serial IDs and nine Engram tap inputs."""
    def __init__(self, runtime, reader):
        self.runtime = runtime
        self.cache = {}
        self.start = max(0,len(reader.tokens)-runtime.config["model"]["window"])
        self.consumed = self.start

    def next(self, reader):
        i,j = self.consumed,len(reader.tokens)
        ids = mx.array(reader.tokens[i:j].tolist(),dtype=mx.uint32)
        binding = mx.array(reader.features[i:j],dtype=mx.uint32)[:,:2]
        pos = mx.arange(i-self.start,j-self.start,dtype=mx.int32)
        y,_,_ = self.runtime.model(ids,[],pos,binding,self.runtime.biases,
                                   cache=self.cache,last=True)
        self.consumed = j
        mx.eval(y,self.cache)
        return y[0]


def sample(runtime, document, section, boundary, length, seed):
    reader = released(runtime,document,boundary)
    predictor = Conditional(runtime,reader)
    rng = Random(seed)
    inherited = len(reader.tokens)-1
    sent = len(reader.wire)
    events = []
    for _ in range(length):
        if reader.pending is None:
            break
        scores = predictor.next(reader)
        domain = reader.legal()
        allowed = scores[domain.start:domain.stop]
        weights = mx.softmax(allowed,precise=True).tolist()
        token = rng.choices(domain,weights=weights,k=1)[0]
        raw = float(mx.logsumexp(scores)-scores[token])/math.log(2.)
        prob = weights[token-domain.start]
        parent,role,_,_ = reader.features[len(reader.tokens)-1]
        name = next(reversed(reader.fields))
        values = reader.fields[name]
        previous = len(values)
        start = 8*(len(reader.wire)-sent)+reader.fill
        event = dict(label=reader.pending.label,value=reader.pending.value,parent=parent,role=role,
                     token=token,legal_first=domain.start,choices=len(domain),
                     section=name,first_bit=start,end_bit=start+reader.width,
                     raw_bits=raw,conditional_bits=-math.log2(prob))
        reader.push(token)
        if len(values)>previous:
            key = next(reversed(values))
            event.update(coordinate=key,integer=values[key])
        events.append(event)
    # Bytes can end inside a digit. Supply the remaining committed IDs under
    # the outstanding bit constraint instead of padding to an invented seal.
    replay = VolumeReader().read(reader.wire[:sent])
    partial,fragments = 0,[]
    disagreements = 0
    for octet in reader.wire[sent:]:
        first = len(replay.tokens)
        replay.read((octet,))
        stop = len(replay.tokens)
        legal = replay.legal()
        disagreements += int(replay.tokens[first:stop]!=reader.tokens[first:stop])
        if replay.available:
            partial += 1
            disagreements += int(reader.tokens[stop] not in legal)
        fragments.append([stop-1-inherited,replay.available,legal.start,len(legal)])
    complete = len(replay.tokens)-1
    replay.consume(reader.tokens[len(replay.tokens):])
    return dict(episode=document.episode,section=section,boundary=boundary,seed=seed,
                inherited=inherited,context_start=predictor.start,complete_ids=complete,
                released_hex=reader.wire[sent:].hex(),tail_bits=reader.fill,tail=reader.bits,
                partial_cuts=partial,fragments=fragments,byte_prefix_disagreements=disagreements,
                equal_tokens=reader.tokens==replay.tokens,equal_bindings=reader.features==replay.features,
                equal_wire=(reader.wire,reader.bits,reader.fill)==(replay.wire,replay.bits,replay.fill),
                events=events)


def generate(runtime, output, checkpoint):
    grid = runtime.grid
    sphere = runtime.restore(checkpoint)
    request = runtime.config["evaluation"]["draw"]
    samples = []
    grid.barrier()
    for i,(section,boundary) in enumerate(request["after"].items()):
        if i%grid.sequences==grid.sequence:
            document = runtime.held[i%len(runtime.held)]
            case = sample(runtime,document,section,boundary,request["ids"],request["seed"]+i)
            print(section,"episode",document.episode,"generated",len(case["events"]),
                  "same IDs on replay",case["equal_tokens"],flush=True)
            samples.append(case)
    grid.barrier()
    write_json_atomic(output/f"draw-{grid.rank}.json",
        dict(**runtime.receipt(),checkpoint=checkpoint.name,sphere=sphere,samples=samples))
