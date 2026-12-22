"""Physical source extents and residence. No field parsing or token decisions."""
from csv import DictReader
from time import perf_counter_ns as now
from typing import NamedTuple

from src.data.header import read_spans


def bind(folder,row):
    # The input is a parseable with a declared chart. Only the forward
    # half receives the chart. The inverse has just the token tape.
    options = {}
    if "chart" in row:
        with (folder/row["chart"]).open() as f:
            options["spans"] = tuple(read_spans(f))
    if "stride" in row:
        options["stride"] = int(row["stride"])
    if "frames" in row:
        options.update((k,int(row[k])) for k in ("width","height","fps","rate","frames"))
        options.update(channels=2,bits=16)
    return folder/row["file"],options


class Item(NamedTuple):
    file: str
    offset: int
    size: int
    options: dict
    source: str
    tokens: str
    count: int


def members(folder,tapes):
    with tapes.open() as f:
        ref = {r["file"]:r for r in DictReader(f,delimiter="\t")}
    first = 0
    with (folder/"sources.tsv").open() as f:
        for row in DictReader(f,delimiter="\t"):
            path,options = bind(folder,row)
            length = int(row["physical_bytes"])
            r = ref[path.name]
            yield Item(path.name,first,length,options,row["source_sha256"],r["id_sha256"],int(r["ids"]))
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


def loads(file,regions,depth,issued=None):
    # All submissions for one file use the same handle and concurrent
    # Metal queue. Completion is demanded only when a view is consumed.
    reads = [None]*depth
    def issue(j):
        offset,size,_,_ = regions[j]
        if issued is not None:
            issued[j] = now()
        reads[j%depth] = file.submit(offset,size)
    for j in range(min(depth,len(regions))):
        issue(j)
    for j in range(len(regions)):
        buf = memoryview(reads[j%depth])
        if j+depth<len(regions):
            issue(j+depth)
        yield buf


def arrivals(items,regions,pages,views,base=0):
    """Expose the same immutable byte slices for local IO and remote pages."""
    for (offset,size,first,stop),buf in zip(regions,pages,strict=True):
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
    def __init__(self,path,manifest,extent,depth,capacity):
        from src.data.header import FileInput, same_bytes
        self.file = FileInput(str(path),capacity)
        self.equal = same_bytes
        self.extent,self.depth = extent,depth
        self.directory = {}
        pos = 0
        for r in manifest:
            n = int(r["physical_bytes"])
            self.directory[r["file"]] = (pos,n)
            pos += n

    def start(self,files):
        self.items = [Item(path.name,*self.directory[path.name],options,"","",0)
                      for path,options in files]
        self.regions = list(extents(self.items,self.extent))
        self.before = self.file.allocations

    def releases(self,files):
        issued = [0]*len(self.regions)
        pages = loads(self.file,self.regions,self.depth,issued)
        self.wait = 0
        for j,(offset,_,first,stop) in enumerate(self.regions):
            stamp = now()
            page = next(pages)
            self.last = now()
            self.wait += self.last-stamp
            for i in range(first,stop):
                item = self.items[i]
                start = item.offset-offset
                yield i,(files[i],page[start:start+item.size],issued[j])

    def summary(self,start):
        fresh,reused,idle = self.file.allocations
        return (len(self.regions),fresh-self.before[0],reused-self.before[1],
                idle,self.wait,self.last-start)
