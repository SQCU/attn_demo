"""Lower paired causal presentations once, then publish an immutable replica."""
import argparse
from contextlib import ExitStack
from collections import Counter
import math
from pathlib import Path
import resource
import struct
import time

import torch

from codec.sit_configuration_io import load_configuration
from src.artifact_publication import atomic_binary_publication, file_sha256, write_json_atomic
from src.data.dataset_service import DatasetBlobDescriptor, make_dataset_descriptor, publish_dataset_descriptor
from src.data.enclosure_documents import INDEX, REGIONS, publish_document, segment_membership
from src.data.header import View, VolumeReader
from src.data.volume_capture import measurements
from src.literal_json import literal_json_loads
from codec.repository_paths import repository_revision


def lower(config, rank, source, out):
    start = time.perf_counter()
    views = config["views"]
    costs = {v:Counter() for v in views}
    sums = Counter()
    with (atomic_binary_publication(out/f"events-{rank}.bin") as stream,
          atomic_binary_publication(out/f"directory-{rank}.bin") as index,
          (source/f"part-{rank}.bin").open("rb") as raw):
        for i,item in enumerate(measurements(raw)):
            original = VolumeReader().read(item.wire)
            for j,(v,spec) in enumerate(views.items()):
                view = View(*spec)
                reader = (original if view == original.view else
                          VolumeReader().write(original.shape,view,original.fields))
                record = publish_document(stream,rank,item,j,reader)
                index.write(INDEX.pack(*record))
                c = costs[v]
                c.update(ids=record.ids,wire=record.wire,docs=1,query_I=record.end_i-record.query,
                         query_M=record.end_m-record.end_i,query_A=record.ids-record.end_m,
                         field_errors=sum(a!=original.fields[k] for k,a in reader.fields.items()))
                c["longest"] = max(c["longest"],record.ids)
                c[item.split] += record.ids
                if j == 0:
                    for lo,hi,g in segment_membership(reader):
                        name = REGIONS[g]
                        for t in range(lo,hi):
                            bits = (reader.features[t][3]-1).bit_length()
                            role = "value" if reader.peers[t] == -4 else "support"
                            sums[f"{name}_{role}_bits"] += bits
                            sums[f"{name}_{role}_ids"] += 1
                del reader
            del original
            if i%128 == 0:
                print(i,record.ids,round(time.perf_counter()-start,2),flush=True)
    source_receipt = literal_json_loads((source/f"part-{rank}.json").read_text())
    write_json_atomic(out/f"lower-{rank}.json",dict(rank=rank,code=repository_revision(),
        capture=source_receipt["totals"],capture_revision=source_receipt["data"],source=source_receipt["sha256"],
        views=costs,bits=sums,seconds=time.perf_counter()-start,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def prestage(args):
    """Collect unique acquisition products, then use the regular dataset service."""
    from src.dnn.modules.tensor_fabric import Fabric

    fabric = Fabric(args.links,args.port,args.rank)
    start = time.perf_counter()
    strip = 512 << 10
    for name in ("lower-{}.json","directory-{}.bin","events-{}.bin"):
        files = [args.output/name.format(i) for i in range(fabric.size)]
        path = files[args.rank]
        lengths = [struct.unpack("<Q",p)[0] for p in fabric.distribute(struct.pack("<Q",path.stat().st_size),8)]
        with ExitStack() as scope:
            source = scope.enter_context(path.open("rb"))
            others = {i:scope.enter_context(atomic_binary_publication(p))
                      for i,p in enumerate(files) if i != args.rank}
            for offset in range(0,max(lengths),strip):
                for i,data in enumerate(fabric.distribute(source.read(strip),strip)):
                    if i != args.rank and offset < lengths[i]:
                        others[i].write(data[:lengths[i]-offset])
        print(name,round(time.perf_counter()-start,2),fabric.counters(),flush=True)


def publish(config, out):
    ranks = range(config["capture"]["workers"])
    views = {v:Counter() for v in config["views"]}
    capture,bits,maximum = Counter(),Counter(),Counter()
    with atomic_binary_publication(out/"index.bin") as index:
        records = []
        for rank in ranks:
            records.extend(INDEX.iter_unpack((out/f"directory-{rank}.bin").read_bytes()))
            data = literal_json_loads((out/f"lower-{rank}.json").read_text())
            for view,stats in data["views"].items():
                maximum[view] = max(maximum[view],stats.pop("longest"))
                views[view].update(stats)
            capture.update(data["capture"])
            bits.update(data["bits"])
        for r in sorted(records):
            index.write(INDEX.pack(*r))
    names = ["index.bin",*(f"events-{rank}.bin" for rank in ranks)]
    blobs = [DatasetBlobDescriptor(n,file_sha256(out/n),(out/n).stat().st_size) for n in names]
    desc = make_dataset_descriptor(config["dataset_identity"],blobs)
    publish_dataset_descriptor(out,desc)
    summary = dict(code=repository_revision(),digest=desc.digest,views=views,longest=maximum,counts=capture,
                   representation=bits,psnr=10*math.log10(3*capture["pixels"]*255**2/capture["rgb_sse"]),
                   snr=10*math.log10(capture["pcm_energy"]/capture["pcm_sse"]))
    write_json_atomic(out/"presentation.json",summary)
    print(desc.digest,summary["psnr"],summary["snr"],maximum,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--rank",type=int)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--links",type=Path)
    parser.add_argument("--port",type=int)
    args = parser.parse_args()
    config = load_configuration(args.config).values
    torch.set_num_threads(1)
    if args.links is not None:
        prestage(args)
        publish(config,args.output)
    elif args.rank is None:
        publish(config,args.output)
    else:
        lower(config,args.rank,args.source,args.output)


if __name__ == "__main__":
    main()
