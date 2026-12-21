"""Capture both native dispatch orders after decoding the actual guest program."""
import ctypes as ct
from pathlib import Path
from struct import Struct
from subprocess import run
from tempfile import TemporaryDirectory

from src.data.header import ReleaseReader, ReleaseWriter, analyze_file
from src.data.live_guest.wire import Op, Program, Step
from tools.enclosure_observe import observe
from tools.enclosure_releases import groups, receive

SOURCE = Path(__file__).resolve().parents[1]/"src/data/live_guest/interpreter.c"
FRAME = Struct("<QIIiiiBB")  # path, PC, parent, input, two outlets, op, ready
STATE = Struct("<i")


def capture(kind, code, size):
    explicit = kind == "ex01"
    with TemporaryDirectory() as folder:
        path = Path(folder)/"interpreter.so"
        run(["cc","-std=c11","-O3","-fPIC","-shared","-DSTACK_HISTORY",
             f"-DEXPLICIT={int(explicit)}",str(SOURCE),"-o",str(path)],check=True)
        lib = ct.CDLL(str(path))
        dispatch = lib.interpret_explicit if explicit else lib.interpret_implicit
        dispatch.argtypes = ct.c_char_p,ct.c_uint64,ct.c_void_p,ct.c_size_t
        snapshots = ct.create_string_buffer(size)
        if dispatch(code,len(code),snapshots,size):
            raise ValueError("interpreter did not complete")
        return snapshots.raw


def record(program, kind, code):
    print(kind,"loaded program")
    observe(code,kind)
    tx,rx = ReleaseWriter(),ReleaseReader()
    source = tx.publish(analyze_file(code,kind))
    decoded, = receive(rx,source)
    stride = FRAME.size*len(program.rows)+STATE.size
    history = capture(kind,decoded.render(),program.ticks*stride)
    first, = STATE.unpack_from(history,stride-STATE.size)
    final, = STATE.unpack_from(history,len(history)-STATE.size)
    print(f"{kind} snapshots={program.ticks} stride={stride} first={first} final={final}")
    observe(history,"stack",stride=stride)

    start = count = digits = octets = 0
    restored = bytearray()
    for ticks in groups(program.ticks,42,"high"):
        stop = start+stride*ticks
        p = tx.publish(analyze_file(history[start:stop],"stack",stride=stride))
        doc, = receive(rx,p)
        restored.extend(doc.render())
        count += 1
        digits += len(p.tokens)
        octets += len(p.wire)
        start = stop
    list(rx.read(tx.finish().wire))
    print(f"stack releases={count} digits={digits} bytes={octets} "
          f"inverse={restored==history} stream_closed={rx.closed}")
    # Four strided byte lanes retain the register comparison at every tick.
    return tuple(restored[stride-i::stride] for i in range(STATE.size,0,-1))


def main():
    # (x + 3 + x) - (x + 1) advances by two, spanning negative and
    # positive registers, including several byte carries, without overflow.
    program = Program(-7,257,{1:Step(Op.DIFF,mask=3), 2:Step(Op.SUM,mask=3),
                              3:Step(Op.ADD,1), 4:Step(Op.ADD,3), 5:Step(Op.MUL,1)})
    implicit = record(program,"in01",program.implicit())
    explicit = record(program,"ex01",program.explicit())
    print("same returned register at every tick",implicit==explicit)


if __name__ == "__main__":
    main()
