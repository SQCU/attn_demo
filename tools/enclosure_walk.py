"""Show a declared billion-site domain and two physical guest layouts."""
from struct import pack
from src.data.header import analyze_file, decode_tokens, file_reader
from src.data.live_guest.wire import Op, Step, Program


def example():
    tree = {1:Step(Op.DIFF,0,3), 2:Step(Op.SUM,0,3), 3:Step(Op.ADD,1),
            4:Step(Op.ADD,3), 5:Step(Op.MUL,2)}
    return Program(-7,9,tree)


def main():
    from tools.enclosure_observe import observe
    guest = example()
    observe(guest.implicit(),"in01")
    observe(guest.explicit(),"ex01")
    data = b"".join(pack("<Qq",j,v) for j,v in ((0,3),(1,-1),(5,-2),(6,1)))
    doc = analyze_file(data,"coefficients",sites=10**9)
    encoded = doc.encode()
    data_only = encoded.wire
    receiver = file_reader().read(data_only[:encoded.support_end])
    print("one billion sites, support",receiver.runs(0),
          "support bytes",data_only[encoded.header_end:encoded.support_end].hex(" "),
          "values",data_only[encoded.support_end:].hex(" "),
          "exact",decode_tokens(data_only).render()==data)
    observe(data,"coefficients",sites=10**9)


if __name__ == "__main__":
    main()
