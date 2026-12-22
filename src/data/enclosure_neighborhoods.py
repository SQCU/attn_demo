"""Observations of the canonical byte path. Nothing here selects a wire order."""
from typing import NamedTuple


class Neighborhood(NamedTuple):
    point: object
    serial: tuple
    enclosure: tuple
    mixed: tuple
    semantic: tuple


def engram_keys(reader,*,drain=False):
    """Prehash keys at value commitments. Drain per fragment for bounded space."""
    events = reader.take_events() if drain else reader.events
    if not events:
        return
    sections = reader.header.sections
    for event in events:
        if event.start==event.stop:
            continue
        section = sections[event.section]
        point = section.point(event.site)
        parent,role = section.context(event.site)
        suffix = event.serial
        yield event,Neighborhood(point,suffix,(parent,role,suffix[-1]),
                                 (parent,suffix[0],suffix[-1]),(parent,role,event.value))


def coefficient_events(doc,encoded):
    for event in encoded.events:
        p = doc.sections[event.section].point(event.site)
        label = " ".join(f"{k} {v}" for k,v in p.coordinates)
        yield event,f"{p.family} {p.instance} {label} channel {p.channel} {p.component}"


def coefficient_matches(left,right,a,b,*,shared_history):
    """Merge two sparse commitment traces by identical declared address."""
    if left.version!=right.version or left.header!=right.header or left.header_end!=right.header_end:
        raise ValueError("comparison needs the same declared chart and header")
    return left._io.coefficient_matches(a,b,left.header_end,shared_history)
