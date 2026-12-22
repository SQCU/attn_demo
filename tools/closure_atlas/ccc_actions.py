"""Follow recorded CL3 controls and dictionary actions without a leaf-offset tape."""
from argparse import ArgumentParser
from csv import writer
from pathlib import Path
from time import perf_counter_ns
import sys

from src.data.header import CCC, LeafTokenizer, analyze_file, file_reader
from .ccc_rates import sources
from .ccc_report import digest


def profile(codec, ids, full, overlap=False):
    # Expansion provides the literal controls. Only the real CL3 reader knows
    # how many to take. The decision cursor receives just the declaration,
    # the preceding support and the chosen IDs in order.
    raw = codec.expand(ids)
    reader = file_reader()
    i = leaves = values = forced = alternatives = peak = plans = periods = ns = 0
    bits = 0.
    compared = omitted = extra = 0
    while reader.question is not None:
        at = reader.position
        end = reader.take(raw,at,stop_before=0)
        i += end-at
        if reader.question is None:
            break
        t = perf_counter_ns()
        leaf = codec.actions(reader)
        n,f,a,p,b,*counts = leaf.profile(ids[i:],full,overlap)
        ns += perf_counter_ns()-t
        i += n
        values += n
        leaves += 1
        plans += leaf.plans
        periods += leaf.periods
        forced += f
        alternatives += a
        peak = max(peak,p)
        bits += b
        if overlap:
            compared += counts[0]
            omitted += counts[1]
            extra += counts[2]
        if not leaf.complete:
            raise EOFError("action capture stopped inside an occupied value section")
    return (leaves,values,i,ns,plans,periods,
            *((forced,alternatives,peak,bits) if full else ("",)*4),
            digest(reader.complete().render()),digest(codec.pack(reader)),
            *((compared,omitted,extra) if overlap else ()))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("atlas",type=Path)
    cli.add_argument("group")
    cli.add_argument("--overlap",action="store_true")
    cli.add_argument("--air",type=Path,help="use whole-ID transitions emitted with Mesh")
    args = cli.parse_args()
    with (args.atlas/"ccc/pathpiece.ccv").open("rb") as f:
        codec = CCC(LeafTokenizer.load(f))
    t = perf_counter_ns()
    states,uncached = codec.leaf.compile_actions()
    if args.air:
        codec.prepare_mesh(args.air.read_bytes())
    start = perf_counter_ns()-t
    out = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    out.writerow(("group source kind method query compile_ns states uncached "
                  "source_sha256 id_sha256 leaves value_ids total_ids cursor_ns "
                  "plans periods forced alternatives peak uniform_bits "
                  "inverse_sha256 replay_sha256").split()+
                 (["compared","omitted","extra"] if args.overlap else []))
    for src,kind,options in sources(args.atlas,args.group):
        raw = src.read_bytes()
        ids = codec.pack(analyze_file(raw,kind,**options).encode())
        for full in ((True,) if args.overlap else (False,True)):
            out.writerow((args.group,src.name,kind,codec.leaf.method,
                          "row" if full else "member",start,states,uncached,
                          digest(raw),digest(ids),*profile(codec,ids,full,args.overlap)))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
