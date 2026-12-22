"""Action cylinders on binary coefficient signs at sparse physical addresses."""
from argparse import ArgumentParser
from csv import writer
from itertools import product
from struct import pack
from time import perf_counter_ns
import sys

from src.data.header import CCC, LeafTokenizer, analyze_file, file_reader
from .ccc_report import digest


def live(mask):
    # Display just the branches of one decision.
    bits = int.from_bytes(mask,"little")
    while bits:
        yield (bits&-bits).bit_length()-1
        bits &= bits-1


def signs(n):
    # Sparse support is supplied before a single sign is available.
    extent = 1<<48
    points = (j*((extent-1)//max(1,n-1)) for j in range(n))
    rows = b"".join(pack("<Qq",j,1) for j in points)
    record = analyze_file(rows,"coefficients",sites=extent,positive=1,negative=1).encode()
    return record.wire[:record.support_end]


def disclose(out,model,n):
    codec = CCC(model)
    prefix = signs(n)
    root = codec.actions(file_reader().read(prefix))
    choices = tuple(live(root.bits()))
    for action in choices:
        rx = file_reader().read(prefix)
        field = codec.actions(rx)
        field.take(action)
        after = ",".join(map(str,live(field.bits())))
        # Complete all other signs with the positive rank in pairs.
        tail = model.encode(bytes(field.remaining))
        _,_,_,_,cost = field.profile(tail)
        ids = model.decode(tail)
        answer = model.pieces[action]+ids
        repacked = codec.pack(rx)
        events = repacked[len(prefix):]
        out.writerow(("CL3",n,len(prefix),len(choices),action,model.pieces[action].hex(),
                      after,1<<(n-len(model.pieces[action])),cost,field.periods,"",
                      int(answer==rx.wire[len(prefix):]),events[0],
                      int(events[1:]==tail),digest(rx.complete().render())))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.parse_args()
    atoms = LeafTokenizer().pieces
    pairs = tuple(map(bytes,product((0,1),repeat=2)))
    model = LeafTokenizer("pathpiece",atoms+pairs)
    model.compile_actions()
    out = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    out.writerow(("domain values header_and_support options chosen first_bytes next_ids "
                  "answers_under_choice uniform_tail_bits difficult_states first_query_ns "
                  "wire_suffix_equal replayed_first remaining_ids_equal relation_sha256").split())
    for n in (1,2,3,4,5,6,7,8,9,10,31,32):
        disclose(out,model,n)
    # The first row can be computed before any payload has arrived. Nothing
    # below constructs an object or a string of the requested length.
    for n in (127,128,(1<<32)-1,1<<32,(1<<48)-1,1<<48):
        t = perf_counter_ns()
        pending = model.actions(n,alphabet=(0,1))
        mask = pending.bits()
        ns = perf_counter_ns()-t
        choices = tuple(live(mask))
        out.writerow(("direct",n,"",len(choices),"","",",".join(map(str,choices)),
                      "","",pending.periods,ns,"","","","-"))


if __name__ == "__main__":
    main()
