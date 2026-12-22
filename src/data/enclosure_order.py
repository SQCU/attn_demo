"""One coefficient order for an availability class.

Sources declare products, never serialized offsets.  At depth d a product
contributes its d box minus its (d-1) box.  The same compact schedule ranks
and unranks occupied rows, visits acquisition strips, and projects requests.
Only the two innermost dimensions (orientation and channel) are value lanes.
"""
from __future__ import annotations

from bisect import bisect_right
from functools import cached_property, lru_cache
from typing import NamedTuple

def native():
    import _enclosure
    return _enclosure


def signed_bin(rank):
    return -(rank//2+1) if rank&1 else rank//2


class Axis(NamedTuple):
    name: str
    ends: tuple[int,...]
    law: str
    first: int = 0
    stop: int = 0
    links: tuple[int,...] = ()

    @classmethod
    def folded(cls,name,length):
        """Mallat packing, including unpaired tails, with no padded leaves."""
        widths = [length]
        while widths[-1] > 1:
            widths.append((widths[-1]+1)//2)
        return cls(name,tuple(reversed(widths)),"fold")

    @classmethod
    def spectral(cls,name,length):
        return cls(name,tuple(1<<d for d in range((length-1).bit_length()))+(length,),"band")

    @classmethod
    def centered(cls,length):
        # Pair the two signs in the same refinement. An even transform
        # has a single unmatched negative Nyquist bin in the final shell.
        sizes = tuple((1<<d)-1 for d in range(1,length.bit_length()))
        return cls("bin",sizes+(length,),"signed")

    def display(self,x):
        return signed_bin(x) if self.law=="signed" else x

    def index(self,x):
        return 2*abs(x)-int(x<0) if self.law=="signed" else x

    @classmethod
    def fixed(cls,name,length):
        return cls(name,(length,),"fixed")

    @classmethod
    def linked(cls,name,parents):
        """A declared ordered list of anchors and their dependent coordinates."""
        parents = tuple(parents)
        depths,ends = [],[]
        for i,parent in enumerate(parents):
            if parent < -1 or parent>=i:
                raise ValueError("a dependency must already be available")
            depth = 0 if parent==-1 else depths[parent]+1
            if depths and depth<depths[-1]:
                raise ValueError("dependent coordinates must be declared by level")
            if depth==len(ends):
                ends.append(i+1)
            else:
                ends[depth] = i+1
            depths.append(depth)
        return cls(name,tuple(ends),"linked",links=parents)

    @classmethod
    def paths(cls,depth):
        return cls("port",tuple((2<<d)-1 for d in range(depth+1)),"tree")

    @property
    def last(self):
        return self.stop or self.ends[-1]

    def end(self,d):
        return max(self.first,min(self.last,self.ends[min(d,len(self.ends)-1)]))

    def depth(self,x):
        return bisect_right(self.ends,x)

    def validate(self):
        """A named parent law must give a predecessor at every declared level."""
        if (not self.ends or not 0<=self.first<self.last<=self.ends[-1] or
            any(x>=y for x,y in zip((0,)+self.ends,self.ends))):
            raise ValueError("invalid closure extent")
        if self.law!="linked" and self.links:
            raise ValueError("only linked axes carry explicit predecessors")
        match self.law:
            case "linked":
                consistent = Axis.linked(self.name,self.links).ends==self.ends
            case "fixed" | "chain":
                consistent = len(self.ends)==1
            case "fold":
                consistent = self.ends==Axis.folded(self.name,self.ends[-1]).ends
            case "tree" | "band" | "signed":
                # The largest parent is at the end of a band, or on one
                # of its final two signed bins. Never expand an axis here.
                consistent = all(self.parent(x)<lo for lo,hi in zip(self.ends,self.ends[1:])
                                 for x in range(max(lo,hi-2),hi))
            case _:
                raise ValueError("unknown closure declaration")
        if not consistent:
            raise ValueError("parent law disagrees with declared levels")

    def parent(self,x):
        d = self.depth(x)
        if not d:
            return x
        match self.law:
            case "linked":
                return self.links[x]
            case "tree":
                return (x-1)//2
            case "band":
                return x//2
            case "signed":
                f = signed_bin(x)
                return self.index((abs(f)//2)*(-1 if f<0 else 1))
            case "fold":
                # A carried unpaired tail has no contrast until it meets
                # another child. Follow its actual enclosing support.
                j = x-self.ends[d-1]
                for a in range(d-1,0,-1):
                    j //= 2
                    k = self.ends[a-1]+j
                    if k < self.ends[a]:
                        return k
                return 0
            case _:
                raise ValueError("undeclared parent law")

    def intersecting(self,start,stop):
        """Folded coordinate intervals influencing a half-open leaf interval."""
        lo,hi = max(0,start),min(self.last,stop)
        if lo>=hi:
            return ()
        if self.law!="fold":
            return ((lo,hi),)
        intervals = [(0,1)]
        for d,(first,end) in enumerate(zip(self.ends,self.ends[1:])):
            span = 1 << (len(self.ends)-1-d)
            a,b = first+lo//span,min(end,first+(hi+span-1)//span)
            if a<b:
                intervals.append((a,b))
        return tuple(intervals)

    def support(self,x):
        """Leaf interval of a packed coordinate. A folded root covers the axis."""
        if self.law!="fold":
            return x,x+1
        d = self.depth(x)
        if not d:
            return 0,self.ends[-1]
        width = 1<<(len(self.ends)-d)
        left = (x-self.ends[d-1])*width
        return left,min(left+width,self.ends[-1])


class Product(NamedTuple):
    family: str
    axes: tuple[Axis,...]
    channels: int
    components: tuple[str,...]
    bounds: tuple[int,int]
    temporal: int = 0
    instance: int = 0
    requires: tuple[int,...] = ()
    encoding: str = "signed"

    @property
    def storage(self):
        return tuple(a.last-a.first for a in self.axes)+(len(self.components),self.channels)

    @property
    def plane(self):
        """Source offsets use the unsliced strides, even for a ragged tail."""
        return self.family,self.instance,tuple(a.ends[-1] for a in self.axes)

    @property
    def levels(self):
        return max(len(a.ends) for a in self.axes)

    def point(self,xyz,component,channel):
        return Point(self.family,self.instance,tuple((a.name,a.display(x)) for a,x in zip(self.axes,xyz,strict=True)),
                     component,channel)


class Point(NamedTuple):
    """A semantic address, independent of offsets, gaps and acquisition strips."""
    family: str
    instance: int
    coordinates: tuple[tuple[str,int],...]
    component: str
    channel: int


@lru_cache(maxsize=1024)
def _frontier(first,end,previous,width):
    return native().Frontier(first,end,previous,width)


class Section(NamedTuple):
    depth: int
    ordinal: int
    product: Product
    first: tuple
    end: tuple
    previous: tuple
    local: int

    @property
    def family(self):
        return self.product.family

    @property
    def frontier(self):
        p = self.product
        return _frontier(self.first,self.end,self.previous,
                         p.channels*len(p.components))

    @property
    def shape(self):
        return self.frontier.size,*self.product.bounds

    @property
    def label(self):
        return f"{self.family} {self.ordinal} {self.depth}"

    def point(self,site):
        xyz,lane = self.frontier.address(site)
        p = self.product
        i,c = divmod(lane,p.channels)
        return p.point(xyz,p.components[i],c)

    def context(self,site):
        """Structural parent and local role at a committed site.

        Do not key on its ordinal among retained siblings. A branch is
        identified by the actual digit within its enclosing cell.
        """
        point = self.point(site)
        enclosing,branch = [],[]
        for axis,(_,value) in zip(self.product.axes,point.coordinates,strict=True):
            x = axis.index(value)
            d = axis.depth(x)
            parent = axis.parent(x) if d==self.local else x
            if axis.law=="chain" and x:
                parent = x-1
            enclosing.append((axis.name,axis.ends[-1],axis.display(parent)))
            if axis.law=="chain" and x:
                digit = "next"
            elif not d or d!=self.local:
                digit = None
            elif axis.law=="linked":
                digit = x
            elif axis.law=="tree":
                digit = (x+1)&1
            elif axis.law=="fold":
                digit = (x-axis.ends[d-1])&1
            elif axis.law=="signed":
                digit = value-2*axis.display(parent)
            else:
                digit = x&1
            branch.append((axis.name,d,digit))
        parent = (point.family,point.instance,"scope" if not self.local else "cell",tuple(enclosing),
                  self.product.requires)
        role = (tuple(branch),point.component,point.channel)
        return parent,role

    def site(self,coordinates,component,channel):
        p = self.product
        if not 0<=channel<p.channels:
            raise ValueError("channel outside product")
        return self.frontier.rank(coordinates,p.components.index(component)*p.channels+channel)


class Order(NamedTuple):
    """Exactly one release. The caller, never a transform strip, advances it."""
    roots: tuple[Product,...]
    sections: tuple[Section,...]

    def cuts(self,rows,boundaries):
        """Complete *joint* passes, including stages consisting only of omissions.

        Every section has a logical end, even with no emitted value. A
        support marker precedes the sections covered by its stage.
        """
        edges = iter(boundaries)
        previous = next(edges)
        stage = None
        for s,_ in zip(self.sections,rows,strict=True):
            if stage is not None and s.depth!=stage:
                yield stage,previous
            stage = s.depth
            previous = next(edges)
            if previous.kind=="support":
                previous = next(edges)
        if stage is not None:
            yield stage,previous

    def locate(self,point):
        for i,section in enumerate(self.sections):
            p = section.product
            if ((point.family,point.instance)!=(p.family,p.instance) or
                point.component not in p.components or len(point.coordinates)!=len(p.axes)):
                continue
            xyz = tuple(a.index(x) for a,(_,x) in zip(p.axes,point.coordinates))
            if all(a.name==name and l<=x<r for a,(name,_),x,l,r in
                   zip(p.axes,point.coordinates,xyz,section.first,section.end,strict=True)) and any(
                       x>=b for x,b in zip(xyz,section.previous)):
                return i,section.site(xyz,point.component,point.channel)
        raise ValueError("no such coefficient in the declared product")


@lru_cache(maxsize=1024)
def _root_sections(p,ordinal,base):
    """Local shells depend on the product and its resolved entry depth."""
    sections = []
    if not p.axes or not 0<=p.temporal<=len(p.axes):
        raise ValueError("invalid temporal or total support rank")
    if p.channels<=0 or not p.components or len(set(p.components))!=len(p.components):
        raise ValueError("missing or duplicated lanes")
    if len(set(a.name for a in p.axes))!=len(p.axes):
        raise ValueError("duplicate coordinate name")
    positive,negative = p.bounds
    if not (0<=positive<1<<63 and 0<=negative<=1<<63):
        raise ValueError("value outside the signed 64-bit domain")
    if (p.encoding not in ("signed","observed","octet") or
        (p.encoding=="octet" and p.bounds!=(127,128)) or
        (p.encoding=="signed" and not positive+negative)):
        raise ValueError("inconsistent scalar declaration")
    for a in p.axes:
        a.validate()
    first = tuple(a.first for a in p.axes)
    previous = first
    for d in range(p.levels):
        end = tuple(a.end(d) for a in p.axes)
        if end!=previous and all(a<b for a,b in zip(first,end)):
            sections.append(Section(base+d,ordinal,p,first,end,previous,d))
        previous = end
    return tuple(sections)


@lru_cache(maxsize=1024)
def _requires(ordinal,indices):
    if tuple(sorted(set(indices)))!=indices or any(i<0 or i>=ordinal for i in indices):
        raise ValueError("prerequisites must be increasing, earlier root ordinals")
    return indices


@lru_cache(maxsize=128)
def order(roots):
    """Stable root order is the order of the source declaration."""
    sections,levels = [],[]
    for ordinal,p in enumerate(roots):
        parents = _requires(ordinal,p.requires)
        base = 1+max((levels[i] for i in parents),default=-1)
        sections.extend(_root_sections(p,ordinal,base))
        levels.append(sections[-1].depth)
    sections.sort(key=lambda s:(s.depth,s.ordinal))
    return Order(roots,tuple(sections))


@lru_cache(maxsize=128)
def _sparse_planes(plan):
    """One projection per source plane. Several roots can address the same plane."""
    slots = {p.plane:[] for p in plan.roots}
    for j,s in enumerate(plan.sections):
        slots[s.product.plane].append(j)
    return tuple((native().Plane(shape,tuple(plan.sections[j].frontier for j in indices)),
                  tuple(indices)) for (_,_,shape),indices in slots.items())


class Transfer:
    """Bind acquisition or synthesis once. Iterate strips in any physical order."""
    def __init__(self,plan,rows=None):
        self.plan = plan
        self.reading = rows is not None
        if self.reading:
            self.rows = tuple(rows)
            if len(self.rows)!=len(plan.sections):
                raise ValueError("source section count")

    @cached_property
    def rows(self):
        # A sparse source already supplies relations. Only acquisition
        # from strips needs mutable collectors at the section frontiers.
        return tuple(native().Collector() for _ in self.plan.sections)

    @cached_property
    def parts(self):
        parts = {p:[] for p in self.plan.roots}
        for section,r in zip(self.plan.sections,self.rows,strict=True):
            parts[section.product].append((section,r))
        return parts

    def finish(self):
        return tuple(r.finish() for r in self.rows)

    def occupied(self,product):
        return any(len(r) for _,r in self.parts[product])

    def _strips(self,product,origin,shape):
        for section,r in self.parts[product]:
            if self.reading and not r:
                continue
            if any(lo>=x+n or hi<=x for lo,hi,x,n in zip(section.first,section.end,origin,shape)):
                continue
            yield section.frontier,None if self.reading else r,r if self.reading else None

    def window(self,band,product,start,shape,values,scale):
        """Visit the exposed part of a folded band with the ordinary frontier."""
        t,f = product.axes[:2]
        origin = t.first,f.first,*start
        sizes = t.last-t.first,f.last-f.first,*shape[:-1]
        part = int(product.components==("imag",))
        for section,to,source in self._strips(product,origin,sizes):
            band.transfer(section,origin,sizes,values,to,source,part,scale)

    def strip(self,product,origin,values):
        """The last dimensions must be exactly (orientation, channel)."""
        import torch
        from .dataset_service import cpu_tensor_byte_view
        shape = tuple(values.shape)
        if (values.dtype!=torch.int64 or len(shape)!=len(product.axes)+2 or
            shape[-2:]!=product.storage[-2:] or any(
                x<a.first or x+n>a.last for x,n,a in zip(origin,shape[:-2],product.axes,strict=True))):
            raise ValueError("coefficient strip does not have its declared support and lanes")
        view = cpu_tensor_byte_view(values).view
        for section,to,source in self._strips(product,origin,shape):
            section.transfer(origin,shape[:-2],view,to,source,product.encoding=="observed")

    def from_sparse(self,planes):
        rows = [None]*len(self.plan.sections)
        for (plane,indices),source in zip(_sparse_planes(self.plan),planes,strict=True):
            # A parser can emit the declared sections at acquisition time.
            # Their order here is local to a plane. The plan still places
            # them at the same global depths as any physical relation.
            parts = source if isinstance(source,(tuple,list)) else plane.gather(source)
            for index,row in zip(indices,parts,strict=True):
                rows[index] = row
        return tuple(rows)

    def to_sparse(self,partitioned=()):
        for i,(plane,indices) in enumerate(_sparse_planes(self.plan)):
            parts = tuple(self.rows[j] for j in indices)
            yield parts if i in partitioned else plane.scatter(parts)
