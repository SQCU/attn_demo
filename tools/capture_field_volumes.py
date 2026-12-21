"""Partition source acquisition, keeping the episode order independent of its size."""
import argparse
from collections import Counter
from contextlib import nullcontext
import math
from pathlib import Path
import resource
import time

import torch

from codec.sit_configuration_io import load_configuration
from codec.repository_paths import repository_revision
from src.artifact_publication import atomic_binary_publication, file_sha256, write_json_atomic
from src.data.volume_capture import capture
from src.data.pal_capture import capture_pal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("rank", type=int)
    args = parser.parse_args()
    conf = load_configuration(args.config).values
    torch.set_num_threads(1)
    start = time.perf_counter()
    totals = Counter()
    c = conf["capture"]
    match conf["identity"]:
        case "afterimage-pal-native-v3":
            sources,duplicates = range(c["programs"]),0
            renderer = nullcontext()
        case "pc01-native-enclosures-v3":
            from src.data.live_guest import prism
            from publish_live_programs import host, population
            sources,duplicates = population(conf)
            renderer = prism.Artist(c["width"],c["height"])
    ranks = c["workers"]
    receipts = dict(data=repository_revision(), rank=args.rank, ranks=ranks, resampled=duplicates,
                    source=conf["identity"], config=conf)
    with renderer as artist, atomic_binary_publication(args.output) as out:
        receipts["renderer"] = artist.device if artist else "6510 / 6569 / 6581 PAL"
        for i in range(args.rank,len(sources),ranks):
            item, metrics = (capture(i,sources[i],conf,host(),artist) if artist else capture_pal(conf,i))
            item.emit(out)
            totals.update(metrics)
            n = totals["programs"]
            if n in (1,8) or n%64 == 0 or artist is None:
                print(n, round(time.perf_counter()-start,2), "seconds",
                      round(totals["prefix"]/n,1), "prefix", round(totals["ids"]/n,1), "IDs",
                      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "max RSS", flush=True)
    receipts.update(sha256=file_sha256(args.output), totals=totals,
                    peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    psnr=10*math.log10(3*totals["pixels"]*255**2/totals["rgb_sse"]),
                    snr=10*math.log10(totals["pcm_energy"]/totals["pcm_sse"]),
                    seconds=time.perf_counter()-start)
    write_json_atomic(args.output.with_suffix(".json"), receipts)
    print(receipts, flush=True)


if __name__ == "__main__":
    main()
