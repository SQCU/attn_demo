"""Local context at a CCC ID. The model never sees an interval length or end."""
from array import array
from functools import lru_cache
from typing import NamedTuple
from zlib import crc32

from .ccc import IndexedTape

# The two declaration phases and the staged support language are shared
# across every source. Values inherit a product already in the declaration.
_CONTROL = {"header_support":0, "header_values":1, "support":2, "close":3}


@lru_cache(maxsize=8192)
def _value_key(family,axes,components,encoding,depth,local):
    """Hash a declared value enclosure, independent of the other live sites."""
    tag = repr((family,axes,components,encoding,depth,local)).encode("utf-8")
    return 4+crc32(tag)%65532


def enclosure_runs(index: IndexedTape, sections):
    """Sparse context runs parallel to an existing ID tape. No serialized side data.

    The file kind, retained sibling rank, occurrence count, current
    payload and following element play no part. A value run can use its
    enclosure only after the decoder has seen the declaration and support.
    """
    for span in index.intervals:
        if span.section is None:
            key = _CONTROL[span.role]
        else:
            s = sections[span.section]
            p = s.product
            axes = tuple((a.name,a.law) for a in p.axes)
            key = _value_key(s.family,axes,p.components,p.encoding,s.depth,s.local)
        yield span.stop,key


class ContextTape(NamedTuple):
    ids: memoryview
    runs: tuple[tuple[int,int],...]

    @classmethod
    def from_index(cls,index,sections):
        return cls(index.ids,tuple(enclosure_runs(index,sections)))

    def window(self,start,targets):
        """A document-local shifted window. Expand only the queried keys."""
        end = start+targets
        if self.ids.itemsize!=2 or not 0<=start<end<len(self.ids):
            raise ValueError("need a complete shifted window of short IDs")
        tags = array("H")
        at = start
        for stop,key in self.runs:
            if stop>at:
                limit = min(stop,end)
                tags.extend(array("H",[key])*(limit-at))
                at = limit
                if at==end:
                    break
        return b"".join((self.ids[start:end+1],tags))

    @staticmethod
    def stride(targets):
        return 2*(2*targets+1)
