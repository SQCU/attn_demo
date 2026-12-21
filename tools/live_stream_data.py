"""Open one attn_demo replica. All scoring-only columns stay out of the GPT."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import NamedTuple

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from src.dnn.modules.stream_engram import addresses
from codec.sit_configuration_io import merge_configuration
from src.literal_json import literal_json_loads
from src.data.dataset_service import (
    DatasetDiscoveryConfig, dataset_descriptor_from_mapping, open_dataset_client,
    read_dataset_blob, dataset_client_metrics,
)
from src.data.header import LIVE_VOCABULARY


def settings(path):
    raw = literal_json_loads(Path(path).read_text())
    defaults = {}
    for inc in raw.pop("imports", []):
        defaults = merge_configuration(defaults, settings(ROOT/inc["merge"]))
    return merge_configuration(defaults, raw)


class Pack(NamedTuple):
    ids: mx.array
    stops: list
    position: mx.array
    rows: tuple
    targets: mx.array
    index: np.ndarray


class Corpus:
    def __init__(self, descriptor, discovery, *, include_wire=False):
        desc = dataset_descriptor_from_mapping(literal_json_loads(Path(descriptor).read_text()))
        conf = DatasetDiscoveryConfig(**discovery)
        client = open_dataset_client(desc, conf._replace(seed_endpoints=tuple(conf.seed_endpoints)))
        self.digest = desc.digest
        if include_wire:
            self.wire = read_dataset_blob(client, "wire.bin")
        self.catalog = literal_json_loads(read_dataset_blob(client, "catalog.json").decode())
        self.docs = self.catalog["documents"]
        self.episodes = self.catalog["episodes"]
        ids = np.frombuffer(read_dataset_blob(client, "ids.bin"), "<u2")
        self.binding = np.frombuffer(read_dataset_blob(client, "binding.bin"), "<u2").reshape(-1, 4)
        self.scoring = np.frombuffer(read_dataset_blob(client, "scoring.bin"), "<i2").reshape(-1, 2)
        self.lengths = np.asarray([x["ids"]-1 for x in self.docs], np.int32)
        self.offsets = self.lengths.cumsum(dtype=np.int64)-self.lengths
        self.position = (np.arange(self.lengths.sum())-np.repeat(self.offsets, self.lengths)).astype(np.int32)
        starts = self.offsets+np.arange(len(self.docs))
        # The last ID of one document never predicts the next BOS.
        self.ids = np.delete(ids, starts+self.lengths).astype(np.uint32)
        self.targets = np.delete(ids, starts).astype(np.uint32)
        self.splits = np.asarray([self.episodes[x["episode"]]["split"] for x in self.docs])
        self.metrics = dict(dataset_client_metrics(client))
        self.plan = None
        self.rows = ()

    def select(self, splits):
        return np.flatnonzero(np.isin(self.splits, splits))

    def plan_rows(self, arm, layers):
        key = arm.kind, arm.slots, tuple(layers)
        if self.plan == key:
            return
        self.rows = ()
        self.rows = addresses(self.ids, self.position, self.binding, LIVE_VOCABULARY, arm, layers)
        self.plan = key

    def batches(self, names, budget):
        """A uniform permutation of whole ragged documents. No length buckets."""
        begin, total = 0, 0
        for i, doc in enumerate(names):
            total += self.lengths[doc]
            if total >= budget:
                yield names[begin:i+1]
                begin, total = i+1, 0
        if begin < len(names):
            yield names[begin:]

    def pack(self, docs):
        lengths = self.lengths[docs]
        stops = lengths.cumsum()
        index = np.arange(stops[-1]) + np.repeat(self.offsets[docs]-(stops-lengths), lengths)
        return Pack(mx.array(self.ids[index]), stops[:-1].tolist(), mx.array(self.position[index]),
                    tuple(mx.array(r[index]) for r in self.rows), mx.array(self.targets[index]), index)
