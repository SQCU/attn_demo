"""Physical source extents and residence. No field parsing or token decisions."""
from csv import DictReader
from pathlib import Path
from time import perf_counter_ns as now
from typing import NamedTuple

from src.data.header import read_spans


def annotations(folder,row):
    # The input is a parseable with a declared chart. Only the forward
    # half receives the chart. The inverse has just the token tape.
    options = {}
    if row.get("chart"):
        with (folder/row["chart"]).open() as f:
            options["spans"] = tuple(read_spans(f))
    if row.get("stride"):
        options["stride"] = int(row["stride"])
    if row.get("frames"):
        options.update((k,int(row[k])) for k in ("width","height","fps","rate","frames"))
        options.update(channels=2,bits=16)
    elif row.get("width") and row.get("height"):
        options.update(width=int(row["width"]),height=int(row["height"]))
    return options


class Item(NamedTuple):
    path: Path
    kind: str
    offset: int
    size: int
    options: dict
    source: str
    tokens: str
    count: int

    @property
    def file(self):
        return self.path.name


def members(folder,kind,tapes=None,*,charts=True):
    """The manifest supplies the release order and the address of each source.
    Omitted offsets mean the next physical byte. Omitted kinds inherit the
    bundle kind. Neither an offset nor a neighbor becomes part of a tape.
    """
    ref = {}
    if tapes:
        with tapes.open() as f:
            ref = {r["file"]:r for r in DictReader(f,delimiter="\t")}
    first = 0
    with (folder/"sources.tsv").open() as f:
        for row in DictReader(f,delimiter="\t"):
            path = folder/row["file"]
            first = int(row.get("physical_offset") or first)
            length = int(row["physical_bytes"])
            r = ref[path.name] if tapes else {}
            options = annotations(folder,row) if charts else {}
            yield Item(path,row.get("source_kind") or kind,first,length,options,
                       row["source_sha256"],r.get("id_sha256",""),int(r.get("ids",0)))
            first += length


def extents(items,target):
    """One request can contain several ragged documents. Never split a document."""
    first,start = 0,items[0].offset
    for j,item in enumerate(items):
        stop = item.offset+item.size
        if stop-start>=target or j+1==len(items) or items[j+1].offset!=stop:
            yield start,stop-start,first,j+1
            first = j+1
            if first<len(items):
                start = items[first].offset


def windows(items,budget):
    # This is a storage limit on the harness holding all outputs for an
    # independent inverse. No budget or reference enters a codec call.
    first = cost = 0
    for j,item in enumerate(items):
        n = 2*item.size+4*item.count
        if cost and cost+n>budget:
            yield first,j
            first,cost = j,0
        cost += n
    yield first,len(items)


def loads(file,regions,depth):
    for j,page,_ in file.read([(offset,n) for offset,n,_,_ in regions],depth):
        yield j,memoryview(page)


def arrivals(items,regions,pages,views,base=0):
    """Expose the same immutable byte slices for local IO and remote pages."""
    for j,buf in pages:
        offset,_,first,stop = regions[j]
        for k in range(first,stop):
            item = items[base+k]
            pos = item.offset-offset
            views[base+k] = buf[pos:pos+item.size]
            yield k,base+k


def receive(file,items,regions,depth):
    views = [None]*len(items)
    for _ in arrivals(items,regions,loads(file,regions,depth),views):
        pass
    return views


class Stream:
    """A single file handle and pooled allocations persist across passes."""
    def __init__(self,path,extent,depth,capacity):
        from src.data.header import FileInput, same_bytes
        self.file = FileInput(str(path),capacity)
        self.equal = same_bytes
        self.extent,self.depth = extent,depth

    def start(self,files):
        self.regions = list(extents(files,self.extent))
        self.before = self.file.allocations

    def releases(self,files):
        stamp = now()
        pages = self.file.read([(offset,n) for offset,n,_,_ in self.regions],self.depth)
        self.wait = self.moved = 0
        for k,(j,slab,age) in enumerate(pages):
            page = memoryview(slab)
            self.last = now()
            self.wait += self.last-stamp
            self.moved += (j!=k)
            offset,_,first,stop = self.regions[j]
            for i in range(first,stop):
                item = files[i]
                start = item.offset-offset
                yield i,(item,page[start:start+item.size],self.last-age)
            stamp = now()

    def summary(self,start):
        fresh,reused,idle = self.file.allocations
        return (len(self.regions),fresh-self.before[0],reused-self.before[1],
                idle,self.wait,self.last-start,self.moved)
