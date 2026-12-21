"""Publish the recovered program, LLVM module, canonical stream and decoded states."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from src.data.live_guest import llvmwrap
from src.data.live_guest.score import Score
from src.artifact_publication import write_bytes_atomic, write_json_atomic, file_sha256
from src.data.header import LiveReader, VolumeReader, analyze_program
from publish_live_programs import replay, revision, ROOT


def render_module(wire, destination, profile):
    if profile == "prism":
        reader = LiveReader(profile).read(wire)
        guest, journal = reader.guest, replay(reader)
    else:
        reader = VolumeReader().read(wire)
        guest, journal = reader.program_inputs()
    score = Score.from_commands(guest, journal)
    raw = score.code()
    bc = llvmwrap.build_score(raw, destination)
    recovered, message = llvmwrap.recover(bc)
    parsed = Score.parse(recovered)
    trace, output = parsed.execute()
    # Only compile and execute the linked module built in this function.
    memory = llvmwrap.run(llvmwrap.llvm()/"lli", bc).stdout
    columns = np.frombuffer(memory, dtype=[("trace", "<i4", (6,)), ("commands", "i1", (16,))])
    write_bytes_atomic(destination/"score.states", memory)
    if profile == "prism":
        sender = LiveReader(profile).start(parsed.guest)
        i = 0
        for r in reader.releases:
            sender.release(output[i:i+r.length])
            i += r.length
        sender.finish()
    else:
        fields = dict(reader.fields)
        analyze_program(Score.from_commands(parsed.guest, output),fields)
        sender = VolumeReader().write(reader.shape, reader.view, fields)
    write_bytes_atomic(destination/"canonical.wire", sender.wire)
    report = dict(llvm=llvmwrap.version(), data=revision(ROOT), guest_revision=revision(llvmwrap.ROOT),
                  module=file_sha256(bc), binary=hashlib.sha256(raw).hexdigest(), carrier_bytes=bc.stat().st_size,
                  program_bytes=len(raw), operations=len(score.instructions), detection=message,
                  ticks=score.duration, guest=score.guest, profile=profile,
                  stream_ids=len(sender.tokens)-1, stream_bytes=len(wire),
                  recovered=recovered == raw, reassembled=parsed.code() == raw,
                  reserialized=sender.wire == wire, retokenized=sender.tokens == reader.tokens,
                  discrepancy=dict(states=int(np.count_nonzero(columns["trace"] != trace)),
                                   outputs=int(np.count_nonzero(columns["commands"] != output)),
                                   inputs=int(np.count_nonzero(output != journal))))
    write_json_atomic(destination/"module.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=["prism","volume"], default="prism")
    args = parser.parse_args()
    print(render_module(args.source.read_bytes(), args.output, args.profile))
