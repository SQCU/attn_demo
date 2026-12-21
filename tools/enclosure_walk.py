"""Display the bidirectional walks in docs/metadata-bidirectional-ocaml.md."""
from functools import partial
from struct import pack

from src.data.header import (
    EnclosureReader, analyze_file, decode_tokens, instructions, records, sibling_facts, siblings,
)
from src.data.live_guest.wire import Op, Step, Program
from tools.enclosure_observe import observe


def walk(title, grammar, facts):
    written = EnclosureReader(grammar()).write(facts)
    print(f"{title}    {written.wire.hex(' ')}")
    print(f"  {written.steps} choices, {written.implied} forced, {len(written.tokens)-1} digits")
    read = EnclosureReader(grammar())
    for b in written.wire:
        read.read(bytes((b,)))
        if read.pending:
            print(f"  after {b:02x} waiting at {read.question.path} "
                  f"with {read.available} bits of the next digit")
    generated = EnclosureReader(grammar()).consume(written.tokens[1:])
    print(f"  decoded {generated.complete()}")
    print(f"  byte and digit readings agree {read.complete() == generated.complete()}  "
          f"re-encoded digits agree {EnclosureReader(grammar()).write(read.complete()).tokens == written.tokens}")


def example():
    tree = {1:Step(Op.DIFF,0,3), 2:Step(Op.SUM,0,3), 3:Step(Op.ADD,1),
            4:Step(Op.ADD,3), 5:Step(Op.MUL,2)}
    return Program(-7,9,tree)


def main():
    facts = sibling_facts({(2,1,0):0xA3, (2,1,3):0xAD})
    walk("sibling pair", partial(siblings,10), facts)
    route = {k:facts[k] for k in ("first","second","pair")}
    walk("shared route", partial(siblings,10,route), facts)
    walk("metadata binds value range", partial(records,6),
         {1:dict(fields={},value=0),4:dict(fields={0:1},value=6)})
    guest = example()
    walk("ordered arithmetic program", partial(instructions,2,arithmetic=True),guest.rows)
    observe(guest.implicit(),"in01")
    observe(guest.explicit(),"ex01")
    data = b"".join(pack("<Qq",j,v) for j,v in ((0,3),(1,-1),(5,-2),(6,1)))
    doc = analyze_file(data,"coefficients",sites=10**9)
    encoded = doc.encode()
    body = encoded.tokens[encoded.cuts[0].ids:]
    print("one billion sites, joint body digits",list(body),
          "exact",decode_tokens(encoded.tokens).render()==data)
    observe(data,"coefficients",sites=10**9)


if __name__ == "__main__":
    main()
