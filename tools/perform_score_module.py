"""Publish the recovered program, LLVM module, canonical stream and decoded states."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from src.data.live_guest import llvmwrap
from src.data.live_guest.score import Score
from src.artifact_publication import write_bytes_atomic, write_json_atomic, file_sha256
from src.data.header import analyze_file, file_reader
from tools.live_source import publish, replay, revision, ROOT, split_at


def render_module(wire, destination, standalone=False):
    if standalone:
        reader = file_reader().read(wire)
        score = Score.parse(reader.complete().render())
        sizes = [score.duration]
    else:
        score,sizes = replay(wire=wire)
    _,journal = score.execute()
    raw = score.code()
    bc = llvmwrap.build_score(raw, destination)
    recovered, message = llvmwrap.recover(bc)
    parsed = Score.parse(recovered)
    trace, output = parsed.execute()
    # Only compile and execute the linked module built in this function.
    memory = llvmwrap.run(llvmwrap.llvm()/"lli", bc).stdout
    columns = np.frombuffer(memory, dtype=[("trace", "<i4", (6,)), ("commands", "i1", (16,))])
    write_bytes_atomic(destination/"score.states", memory)
    if standalone:
        data = Score.from_commands(parsed.guest,output).code()
        sender = analyze_file(data,"pc01").encode()
        canonical,ids = sender.wire,sender.tokens
        same = ids==reader.tokens
    else:
        canonical,ids,_ = publish(parsed.guest,split_at(output,sizes))
        same = replay(ids=ids)==(score,sizes)
    write_bytes_atomic(destination/"canonical.wire",canonical)
    report = dict(llvm=llvmwrap.version(), data=revision(ROOT), guest_revision=revision(llvmwrap.ROOT),
                  module=file_sha256(bc), binary=hashlib.sha256(raw).hexdigest(), carrier_bytes=bc.stat().st_size,
                  program_bytes=len(raw), operations=len(score.instructions), detection=message,
                  ticks=score.duration, guest=score.guest, releases=sizes,
                  stream_ids=len(ids)-1, stream_bytes=len(wire),
                  recovered=recovered == raw, reassembled=parsed.code() == raw,
                  reserialized=canonical==wire, retokenized=same,
                  discrepancy=dict(states=int(np.count_nonzero(columns["trace"] != trace)),
                                   outputs=int(np.count_nonzero(columns["commands"] != output)),
                                   inputs=int(np.count_nonzero(output != journal))))
    write_json_atomic(destination/"module.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--standalone",action="store_true",help="one file in place of a release stream")
    args = parser.parse_args()
    print(render_module(args.source.read_bytes(), args.output, args.standalone))
