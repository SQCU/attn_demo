"""The interpreter's actual byte layout and its invocation/return relation."""
import ctypes as ct
from pathlib import Path
from struct import Struct
from subprocess import run
from tempfile import TemporaryDirectory

from .wire import NONE

SOURCE = Path(__file__).with_name("interpreter.c")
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


def activation_spans(history,frames):
    """Parse the native STACK_HISTORY sink, one completed tick at a time.

    Separate entry, dispatch, outlets and final readiness. No entry is
    given its own future results. Sibling activations have no order edge.
    Physical order and the declared prerequisite order can differ.
    """
    from ..header import Span
    stride = FRAME.size*frames+STATE.size
    if frames<=0 or len(history)%stride:
        raise ValueError("expected whole stack snapshots")
    previous = ()
    ordinal = 0
    for start in range(0,len(history),stride):
        base = ordinal
        child_results = [[] for _ in range(frames)]
        parents = []
        for i in range(frames):
            a = start+i*FRAME.size
            parent = FRAME.unpack_from(history,a)[2]
            if parent==NONE and i==0:
                requires = previous
            elif i and parent<i:
                requires = (base+2*parent+1,)
            else:
                raise ValueError("expected earlier activation as caller")
            parents.append(parent)
            yield Span("entry",a,a+20,requires)
            yield Span("dispatch",a+28,a+29,(ordinal,))
            ordinal += 2
        for i in reversed(range(frames)):
            a = start+i*FRAME.size
            # Dispatch is earlier than every child's result. Child results
            # are appended in increasing order of publication.
            yield Span("outlets",a+20,a+28,(base+2*i+1,*child_results[i]))
            yield Span("ready",a+29,a+30,(ordinal,))
            if parents[i]!=NONE:
                child_results[parents[i]].append(ordinal+1)
            ordinal += 2
        end = start+stride
        yield Span("return",end-STATE.size,end,(ordinal-1,))
        previous = (ordinal,)
        ordinal += 1
