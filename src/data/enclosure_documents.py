"""Bounded range acquisition and causal role alignment for finite enclosures."""
from __future__ import annotations

from array import array
from itertools import accumulate
from pathlib import Path
from random import Random
from struct import Struct
from typing import NamedTuple

import torch

from src.data.dataset_service import (
    DatasetByteRange, cpu_tensor_byte_view, dataset_descriptor_from_mapping, dataset_discovery_config_from_mapping,
    open_dataset_client, read_dataset_blob, read_dataset_ranges,
)
from src.data.header import VolumeReader
from src.data.volume_capture import SPLITS
from src.dnn.modules.packed_token_documents import PackedTokenDocuments
from src.literal_json import literal_json_loads

# id, target, parent, role | legal start, legal count, region, value-bearing
ROW = Struct("<8H")
REGIONS = ("layout","P","S","T","A","I","M","query_I","query_M","query_A")


class Document(NamedTuple):
    episode: int
    family: int
    history: int
    split: int
    variant: int
    rank: int
    ticks: int
    samples: int
    depth: int
    start: int
    packed: int
    ids: int
    query: int
    end_i: int
    end_m: int
    wire: int

    def request(self, start, count):
        return DatasetByteRange(f"events-{self.rank}.bin",self.start+start,count)


class Span(NamedTuple):
    document: Document
    start: int
    length: int

    def request(self):
        return self.document.request(self.start*ROW.size,self.length*ROW.size)


INDEX = Struct("<16I")


def segment_membership(reader):
    start = 0
    query = False
    for cut in reader.cuts:
        stop = cut.ids-1
        if cut.kind == "query":
            query = True
        if stop != start:
            name = cut.kind if cut.kind == "layout" else ("query_" if query else "")+cut.kind[0]
            yield start,stop,REGIONS.index(name)
        start = stop


def publish_document(stream, rank, source, variant, reader):
    # The cache is directly byte-range addressable at every ID. Keep the
    # original wire behind it, outside every numerical training read.
    position = stream.tell()
    rows = array("H")
    for start,stop,region in segment_membership(reader):
        for i in range(start,stop):
            rows.extend((reader.tokens[i],reader.tokens[i+1],*reader.features[i],region,reader.peers[i]==-4))
            if len(rows) == 8192*8:
                stream.write(rows)
                del rows[:]
    stream.write(rows)
    stream.write(reader.wire)
    size = stream.tell()-position
    depth = str(reader.shape.depth)
    q = reader.section("query").ids-1
    i = reader.section("I"+depth).ids-1
    m = reader.section("M"+depth).ids-1 if "M" in reader.view.target else i
    return Document(source.episode,source.family,source.history,SPLITS.index(source.split),variant,rank,
                    reader.shape.ticks,reader.shape.samples,reader.shape.depth,position,size,len(reader.labels),
                    q,i,m,len(reader.wire))


class Pack(NamedTuple):
    documents: PackedTokenDocuments
    values: torch.Tensor
    position: torch.Tensor


class Corpus:
    def __init__(self, descriptor: Path, config):
        desc = dataset_descriptor_from_mapping(literal_json_loads(descriptor.read_text()))
        self.client = open_dataset_client(desc,dataset_discovery_config_from_mapping(config["discovery"]))
        self.digest = desc.digest
        self.views = tuple(config["views"])
        index = read_dataset_blob(self.client,"index.bin")
        self.records = tuple(Document(*r) for r in INDEX.iter_unpack(index))

    def select(self, view, splits):
        variant = self.views.index(view)
        ids = {SPLITS.index(s) for s in splits}
        return [r for r in self.records if r.variant == variant and r.split in ids]

    def replay(self, doc):
        data = torch.empty(doc.wire,dtype=torch.uint8)
        read_dataset_ranges(self.client,[doc.request(doc.ids*ROW.size,doc.wire)],[data])
        return VolumeReader().read(cpu_tensor_byte_view(data).view)

    def prefix_boundaries(self, docs):
        """Find P/S/T/A/I starts from the source's region column.

        All subsequent levels are I, M or a query. Only comparisons with
        these five initial cuts are monotone. Batch one row per active cut.
        """
        cuts = {(d,i):(0,d.query) for d in docs for i in range(1,6)}
        while todo := [(k,(a+b)//2) for k,(a,b) in cuts.items() if a<b]:
            block = torch.empty((len(todo),8),dtype=torch.uint16)
            ranges = [Span(d,j,1).request() for (d,_),j in todo]
            read_dataset_ranges(self.client,ranges,list(block.unbind()))
            for (key,j),k in zip(todo,block[:,6].tolist()):
                a,b = cuts[key]
                cuts[key] = (j+1,b) if k < key[1] else (a,j)
        return {d:tuple(cuts[d,i][0] for i in range(1,6)) for d in docs}

    def pack(self, spans):
        ends = list(accumulate((s.length for s in spans), initial=0))
        data = torch.empty((ends[-1],8),dtype=torch.uint16)
        position = torch.empty(ends[-1],dtype=torch.int32)
        destinations = []
        for span,start in zip(spans,ends):
            destinations.append(data.narrow(0,start,span.length))
            torch.arange(span.length,out=position.narrow(0,start,span.length))
        read_dataset_ranges(self.client,[s.request() for s in spans],destinations)
        carrier = PackedTokenDocuments(data[:,0],torch.tensor(ends,dtype=torch.int64))
        return Pack(carrier,data,position)


class WindowSampler:
    """Independently choose a source for every ragged causal window."""
    def __init__(self, corpus, docs, mixture):
        self.docs = docs
        self.weights = tuple(mixture.values())
        self.anchors = tuple(mixture)
        self.starts = corpus.prefix_boundaries(docs)

    def sample(self, seed, count, rows):
        rng = Random(seed)
        cuts = [0,*sorted(rng.sample(range(1,rows),count-1)),rows]
        anchors = rng.choices(self.anchors,weights=self.weights,k=count)
        spans = []
        for a,b,key in zip(cuts,cuts[1:],anchors):
            d = rng.choice(self.docs)
            n = b-a
            match key:
                case "any":
                    left,right = 0,d.ids
                case "layout":
                    left,right = 0,self.starts[d][0]
                case "query_I":
                    left,right = d.query,d.end_i
                case "query_M":
                    left,right = d.end_i,d.end_m
                case "query_A":
                    left,right = d.end_m,d.ids
                case _:
                    i = REGIONS.index(key)-1
                    left,right = self.starts[d][i:i+2]
            # The anchor can be anywhere within the causal window. A span
            # crossing a section boundary retains its literal next targets.
            at = rng.randrange(left,max(left+1,right))-rng.randrange(n)
            spans.append(Span(d,min(max(0,at),d.ids-n),n))
        return spans
