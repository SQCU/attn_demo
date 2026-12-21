"""Timed guest observations. Only the shared release grammar reads or writes digits."""
from array import array
from pathlib import Path
import subprocess

from src.data.header import ReleaseReader, ReleaseWriter, analyze_file
from src.data.live_guest.score import Score

ROOT = Path(__file__).resolve().parents[1]


def publish(guest,recordings):
    """A score is cut only where the recorder released a new journal."""
    writer = ReleaseWriter()
    wire = bytearray()
    ids = array("H")
    cuts = []
    for journal in recordings:
        code = Score.from_commands(guest,journal).code()
        p = writer.publish(analyze_file(code,"pc01"))
        wire.extend(p.wire)
        ids.extend(p.tokens)
        cuts.append((len(journal),len(ids),len(wire)))
    seal = writer.finish()
    wire.extend(seal.wire)
    ids.extend(seal.tokens)
    return bytes(wire),ids,cuts


def replay(*,wire=None,ids=None):
    """Assemble the decoded commands before executing the guest once.

    A release boundary changes which instructions were available. It never
    resets the register file of the running program.
    """
    reader = ReleaseReader()
    documents = reader.read(wire) if ids is None else reader.consume(ids)
    guest = None
    sizes,commands = [],[]
    ticks = 0
    for doc in documents:
        if doc.kind!="pc01":
            raise ValueError("expected a timed score")
        part = Score.parse(doc.render())
        if guest is not None and guest!=part.guest:
            raise ValueError("program changed inside the performance")
        guest = part.guest
        commands.extend((ticks+t,f,v) for t,f,v in part.instructions)
        ticks += part.duration
        sizes.append(part.duration)
    if not reader.closed or guest is None:
        raise EOFError("missing timed program or stream seal")
    return Score(guest,ticks,tuple(commands)),sizes


def split_at(journal,sizes):
    base = 0
    for n in sizes:
        yield journal[base:base+n]
        base += n


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
