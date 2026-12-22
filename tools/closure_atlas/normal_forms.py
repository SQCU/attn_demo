"""Compare native CL3 observations with the finite languages exported by Lean.

All source and wire traffic uses the public header. A reference row names
an observation and gives its formal body, independent of the native cursor.
"""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader
from io import BytesIO
from itertools import groupby, islice, product
from pathlib import Path

from src.data.header import (
    Axis, Description, Product, ReleaseReader, ReleaseWriter, SparseBytes, decode_tokens,
    file_prefix, file_reader, frame_parts, parse_frames, serialize, sparse_rows,
)
from .continuations import occupancy
from .equivalence import PAIR, pairs, table


def reference(path):
    languages = defaultdict(dict)
    with path.open() as f:
        for row in DictReader(f,delimiter="\t"):
            for mode in ("whole","staged"):
                languages[row["observation"],mode][int(row["ordinal"])] = bytes(
                    map(int,row[mode].split(","))) if row[mode] else b""
    return languages


def port_docs(guest,name):
    """All seven independent cells. The joint case interleaves two
    products at each of two levels, then admits a dependent root.
    """
    template = occupancy(guest)
    sizes = (1,2,4)
    if name=="joint":
        reading = Product("paths",(Axis.paths(1),),1,("v",),(1,0),encoding="observed")
        bins = reading._replace(family="bins",axes=(Axis.spectral("bin",2),))
        derived = reading._replace(family="result",axes=(Axis.fixed("site",2),),requires=(0,1))
        template = template._replace(roots=(reading,bins,derived))
        sizes = (1,1,2,1,2)
    elif name=="measured":
        template = template._replace(roots=(template.roots[0]._replace(encoding="observed"),))
    values = (None,1) if name=="presence" else (None,0,1)
    for labels in product(values,repeat=7):
        slots = iter(reversed(labels))
        payload = tuple(sparse_rows(pairs((i,v) for i,v in enumerate(next(slots) for _ in range(size))
                                          if v is not None)) for size in sizes)
        yield template._replace(payload=payload)


def forward(doc,expected):
    """Canonical source frame, native spelling, inverse of formal bytes plus a suffix."""
    frame = b"".join(frame_parts(doc))
    parsed, = parse_frames(BytesIO(frame))
    tx = parsed.encode()
    header = tx.wire[:tx.header_end]
    wire = header+expected
    rx = file_reader()
    stop = rx.take(wire+b"\0",0)
    recovered = rx.complete()
    errors = (parsed!=doc,tx.wire!=wire,recovered!=doc,stop!=len(wire),
              serialize(recovered)!=wire,b"".join(frame_parts(recovered))!=frame)
    return tx,header,errors


def language(header,forms):
    """Factor the formal words at every proper prefix. Observe the public
    octet set, then attempt every other digit on the actual suspended reader.
    """
    children = defaultdict(set)
    for form in forms:
        for i,b in enumerate(form):
            children[form[:i]].add(b)
    missing = extra = admitted = changed = terminal = 0
    for p,expected in children.items():
        prefix = header+p
        rx = file_reader().read(prefix)
        offered = set(rx.next_bytes)
        missing += len(expected-offered)
        extra += len(offered-expected)
        # Each rejected digit must leave the question open and the prefix intact.
        state = rx.question,rx.position,rx.serial,rx.next_bytes
        for digit in set(range(256))-expected:
            try:
                rx.read(bytes((digit,)))
            except ValueError:
                continue
            admitted += 1
            rx = file_reader().read(prefix)
        changed += state!=(rx.question,rx.position,rx.serial,rx.next_bytes)
    for form in forms:
        rx = file_reader().read(header+form)
        terminal += rx.question is not None or bool(rx.next_bytes)
    live = sum(map(len,children.values()))
    return (len(set(forms)),len(children),live,256*len(children)-live,
            sum(len(x)==1 for x in children.values()),missing,extra,admitted,changed,terminal)


def generate(header,radix):
    """Explore only from the reader. No target words or encoder choices
    enter the walk. Replay each terminal after the reader has stopped.
    """
    pending = [b""]
    while pending:
        word = pending.pop()
        rx = file_reader().read(header+word)
        if rx.question is not None:
            options = rx.next_bytes
            pending.extend(word+bytes((b,)) for b in options)
            yield len(options),None,None,0
            continue
        doc = rx.complete()
        start = ordinal = 0
        for section,row in zip(doc.sections,doc.payload,strict=True):
            for i,v in PAIR.iter_unpack(row.packed()):
                ordinal += (v+int(radix==3))*radix**(start+i)
            start += section.shape[0]
        yield None,ordinal,word,int(serialize(doc)!=header+word)


def generated_space(header,radix,forms):
    words = set()
    seen = set()
    opened = dead = single = spelling = replay = 0
    for n,i,word,error in generate(header,radix):
        if n is not None:
            opened += 1
            dead += n==0
            single += n==1
        else:
            words.add(word)
            seen.add(i)
            spelling += forms.get(i)!=word
            replay += error
    return (opened,len(words),len(seen),dead,single,len(forms.keys()-seen),len(seen-forms.keys()),
            len(words)-len(seen),spelling,replay)


def port_space(guest,name,mode,forms,observed,views,edges,generated):
    radix = 2 if name=="presence" else 3
    widths = (2,5,7) if name=="joint" else (1,3,7)
    stops = (2,4,5) if name=="joint" else (1,2,3)
    forward_map = [defaultdict(set) for _ in range(3)]
    inverse_map = [defaultdict(set) for _ in range(3)]
    totals = [0]*6
    hidden,direct,projection = [0]*3,[0]*3,[0]*3
    headers = set()
    for i,source in enumerate(port_docs(guest,name)):
        doc = source._replace(disclosure=mode)
        tx,h,counts = forward(doc,forms[i])
        totals = [a+b for a,b in zip(totals,counts,strict=True)]
        headers.add(h)
        wire = tx.wire
        rx = file_reader()
        for depth,c in doc.plan.cuts(doc.payload,tx.cuts):
            prefix = wire[:c.octets]
            label = i % radix**widths[depth]
            forward_map[depth][label].add(prefix)
            inverse_map[depth][prefix].add(label)
            rx.read(prefix[rx.position:])
            actual = file_prefix(rx).baseline()
            target = doc.select(through=depth)
            direct[depth] += actual!=target
            projection[depth] += actual.select(through=depth)!=target
            if mode=="staged" and depth<2:
                try:
                    rx.runs(stops[depth])
                except EOFError:
                    pass
                else:
                    hidden[depth] += 1
    observed.writerow((name,mode,len(forms),len(headers),*totals))
    for d,(f,r) in enumerate(zip(forward_map,inverse_map,strict=True)):
        views.writerow((name,mode,d,len(f),len(r),sum(len(x)>1 for x in f.values()),
                        sum(len(x)>1 for x in r.values()),direct[d],projection[d],hidden[d]))
    header = next(iter(headers))
    edges.writerow((name,mode,*language(header,forms.values())))
    generated.writerow((name,mode,*generated_space(header,radix,forms)))


def next_octets(rx):
    """Coalesce the live digits of the current native suspension for display."""
    ranges = []
    for _,group in groupby(enumerate(rx.next_bytes),lambda pair:pair[1]-pair[0]):
        first,*rest = (b for _,b in group)
        ranges.append(f"{first:02x}"+(f"–{rest[-1]:02x}" if rest else ""))
    return " ".join(ranges) or "-"


def trace_ports(ledger,name,mode,tx):
    """Record complete placements and committed values, advancing one byte per row.

    The seven cells belong to the small recorded chart. No display code
    is involved in decoding the wire or predicting its next question.
    """
    tape = tx.wire
    start = tx.header_end
    rx = file_reader(trace=None).read(tape[:start])
    for stop in range(start,len(tape)+1):
        if stop>start:
            rx.read(tape[stop-1:stop])
        cells = [["?"]*s.shape[0] for s in rx.header.sections]
        for j in range(rx.known_sections):
            cells[j] = ["."]*len(cells[j])
            for a,b in rx.runs(j):
                cells[j][a:b] = ["*"]*(b-a)
        for e in rx.events:
            cells[e.section][e.site] = str(e.value)
        q = rx.question
        ledger.writerow((name,mode,start,stop-start,tape[start:].hex(" "),
                         *((",".join(level)) for level in cells),bytes(rx.serial).hex(" "),
                         sum(s.end is not None for s in rx.stages),
                         sum(e.start==e.stop for e in rx.events),
                         q.scope if q else "-",q.operation if q else "-",
                         q.owner if q else "-",q.anchor if q and q.anchor is not None else "-",
                         next_octets(rx)))


def witnesses(out,programs,meter,ref):
    with (out/"witnesses.tsv").open("w") as f,(out/"prefixes.js").open("w") as snapshots:
        # Numeric cells and fixed labels only. Keep the ledger readable on file://.
        snapshots.write("const observationTSV = `")
        ledger = table(snapshots,"name mode header offset body root middle leaves serial stages "
                                 "silent scope operation owner anchor choices")
        records = table(f,"name mode fragment formalHex nativeHex stages inverseErrors spellingErrors")
        flags = occupancy(programs["implicit"])
        shifted = flags._replace(payload=(*flags.payload[:2],sparse_rows(pairs(((1,1),(2,1))))))
        measured = next(islice(port_docs(programs["implicit"],"measured"),214,None))
        for mode in ("staged","whole"):
            examples = [(k,v,ref["instructions",mode][0]) for k,v in programs.items()]
            for code,doc in ((31,flags),(55,shifted)):
                examples.append((f"presence-{code}",doc,ref["presence",mode][code]))
            examples.append(("measured-214",measured,ref["measured",mode][214]))
            for name,doc,form in examples:
                doc = doc._replace(disclosure=mode)
                tx = doc.encode()
                tape = tx.wire
                (out/f"{name}-{mode}.cl").write_bytes(tape)
                trace_ports(ledger,name,mode,tx)
                body = tape[tx.header_end:]
                cuts = ",".join(str(s.end) for s in tx.stages)
                records.writerow((name,mode,"body",form.hex(),body.hex(),cuts,
                                  int(decode_tokens(tape)!=doc),int(body!=form)))
            tx,rx = ReleaseWriter(),ReleaseReader()
            src = meter._replace(disclosure=mode)
            start = tx.publish(src).wire
            list(rx.read(start))
            changed = src._replace(layout=(b"W",))
            pub = tx.publish(changed)
            observed, = rx.read(pub.wire)
            close = tx.finish().wire
            list(rx.read(close))
            (out/f"unit-{mode}.cl").write_bytes(start+pub.wire+close)
            native = pub.wire[1:pub.header_end]
            form = ref["unit",mode][0]
            records.writerow(("unit-V-to-W",mode,"header",form.hex(),native.hex(),pub.header_end,
                              int(observed!=changed or not rx.closed),int(native!=form)))
        snapshots.write("`\n")


def divergence(src,programs,out):
    """Inspect the old singleton, the contracted successor and the optional root."""
    with (out/"progress.tsv").open("w") as f:
        rows = table(f,"name version mode offset section choices lead rejected changedOnReject replayErrors")
        for name,guest in programs.items():
            old = (src/"operands"/(name+".wire")).read_bytes()
            for tape in (old,serialize(guest._replace(disclosure="whole")),
                         serialize(guest._replace(disclosure="staged"))):
                head = file_reader().read(tape)
                cursor = file_reader().read(tape[:head.header_end])
                while cursor.question.scope!="sites":
                    cursor.read(tape[cursor.position:cursor.position+1])
                k = cursor.position
                state = cursor.question,cursor.serial,cursor.next_bytes
                rejected = 0
                try:
                    cursor.read(b"\x80")
                except ValueError:
                    rejected = 1
                changed = (cursor.position!=k or state!=(cursor.question,cursor.serial,cursor.next_bytes))
                resumed = cursor.read(tape[k:]).complete() if rejected else None
                rows.writerow((name,head.version,head.header.disclosure,k,state[0].owner,
                               state[2].hex(" "),"80",rejected,int(changed),int(resumed!=head.complete())))


def ranks(ref,out):
    """Translate each formal rank into a source value, observing singleton
    through 64-bit signed endpoints and every proper prefix of its spelling.
    """
    with (out/"ranks.tsv").open("w") as f,(out/"numerals.tsv").open("w") as samples:
        ledger = table(f,"mode upper ranks completeAlphabet parseErrors spellingErrors inverseErrors "
                         "suffixErrors replayErrors sourceErrors pendingErrors")
        show = table(samples,"upper rank value rankBytes choiceCounts")
        for (name,mode),forms in ref.items():
            if not name.startswith("rank-"):
                continue
            upper = int(name.split("-")[1])
            bounds = (upper,0) if upper<1<<63 else ((1<<63)-1,1<<63)
            axis = Product("reading",(Axis.fixed("sample",1),),1,("value",),bounds,encoding="observed")
            totals = [0]*6
            pending = 0
            for i,form in forms.items():
                value = i
                if bounds[1]:
                    value = (i+1)//2 if i%2 else -(i//2)
                    if i==upper:
                        value = -(1<<63)
                source = Description("meter",(),(),(axis,),(sparse_rows(pairs(((0,value),))),),
                                     disclosure=mode)
                tx,h,counts = forward(source,form)
                totals = [a+b for a,b in zip(totals,counts,strict=True)]
                rx = file_reader().read(h+form[:1])
                widths = []
                for pos,b in enumerate(form[1:]):
                    widths.append(len(rx.next_bytes))
                    pending += (b not in rx.next_bytes or widths[-1]<2 or rx.question.digit!=pos)
                    rx.read(bytes((b,)))
                pending += bool(rx.next_bytes) or rx.complete()!=source
                if mode=="staged" and i in (0,127,128,129,upper-1,upper):
                    show.writerow((upper,i,value,tx.wire[tx.support_end:].hex(" ") or "-",
                                   ",".join(map(str,widths)) or "-"))
            ledger.writerow((mode,upper,len(forms),int(len(forms)==upper+1),*totals,pending))


def metadata(meter,out):
    """Distinguish a changed value, extent and storage kind under one prior.
    The count column records a real suspension, independently of its answer.
    """
    empty = SparseBytes(1,sparse_rows())
    indexed = SparseBytes(1,sparse_rows(pairs(((0,87),))))
    n = (1<<63)-1
    sparse = SparseBytes(n,sparse_rows(pairs(((n-1,-1),))))
    with (out/"metadata.tsv").open("w") as f:
        ledger = table(f,"transition edits countDigits countChoices supportHex xorHex "
                         "unofferedErrors inverseErrors replayErrors")
        for name,before,after in (
            ("V-W",b"V",b"W"),("V-U",b"V",b"U"),("clear",b"V",b"\0"),
            ("extend",b"V",b"V\0"),("truncate",b"V",b""),("type",b"V",empty),
            ("indexed-set",empty,indexed),("indexed-clear",indexed,empty),
            ("indexed-last",empty,sparse),("indexed-revert",sparse,SparseBytes(n,sparse_rows())),
        ):
            base,target = (meter._replace(layout=(x,),disclosure="staged") for x in (before,after))
            tx,rx,replay = ReleaseWriter(),ReleaseReader(),ReleaseWriter()
            old, = rx.read(tx.publish(base).wire)
            replay.publish(old)
            pub = tx.publish(target)
            reader = rx.current
            counts = []
            unoffered = 0
            for b in pub.wire[:pub.header_end]:
                q = reader.question
                if (q.scope,q.owner,q.operation)==("edits",4,"count"):
                    counts.append(len(reader.next_bytes))
                unoffered += b not in reader.next_bytes
                list(rx.read(bytes((b,))))
            support = reader.metadata_support_end
            edits = sum(stop-first for _,_,_,runs in reader.metadata_runs() for first,stop in runs)
            recovered, = rx.read(pub.wire[pub.header_end:])
            repeated = replay.publish(recovered)
            end = tx.finish()
            list(rx.read(end.wire))
            ledger.writerow((name,edits,len(counts),",".join(map(str,counts)) or "-",
                             pub.wire[1:support].hex(),pub.wire[support:pub.header_end].hex() or "-",
                             unoffered,int(recovered!=target or not rx.closed),
                             int(repeated!=pub or replay.finish()!=end)))


def intervals(out):
    """The same forced last digit can occur in a count, gap, or run length.
    Follow each by a distinct public section so overconsumption is observable.
    """
    with (out/"intervals.tsv").open("w") as f:
        ledger = table(f,"operation extent sites supportHex followingHex questions "
                         "unofferedErrors cutErrors inverseErrors replayErrors")
        for label,n,sites in (
            ("count",128,range(128)),("gap",129,[128]),("length",130,range(129)),
            ("far",2**63-1,[2**63-2]),("empty",1,[]),
        ):
            p = Product("front",(Axis.fixed("ordinal",n),),1,("present",),(1,0))
            q = Product("tail",(Axis.fixed("site",1),),1,("v",),(9,0),requires=(0,))
            rows = sparse_rows(pairs((i,1) for i in sites)),sparse_rows(pairs(((0,9),)))
            doc = Description("interval",(),(),(p,q),rows)
            tx = doc.encode()
            stage,tail = tx.stages
            tape = tx.wire
            rx = file_reader().read(tape[:stage.start])
            questions = []
            unoffered = 0
            for b in tape[stage.start:stage.end]:
                questions.append(f"{rx.question.operation}.{rx.question.digit}")
                unoffered += b not in rx.next_bytes
                rx.read(bytes((b,)))
            cut = file_prefix(rx)
            early = cut.visible!=rows[:1] or rx.known_sections!=1 or cut.sealed
            recovered = rx.read(tape[tail.start:]).complete()
            ledger.writerow((label,n,len(sites),tape[stage.start:stage.end].hex(),
                             tape[tail.start:].hex(),",".join(questions),unoffered,int(early),
                             int(recovered!=doc),int(serialize(recovered)!=tape)))


def publish(src,atlas,out):
    out.mkdir(parents=True,exist_ok=True)
    ref = reference(atlas)
    programs = {name:decode_tokens((src/"operands"/(name+".wire")).read_bytes())
                for name in ("implicit","shuffled")}
    meter = decode_tokens((src/"records"/"meter.cl").read_bytes())
    witnesses(out,programs,meter,ref)
    divergence(src,programs,out)
    ranks(ref,out)
    metadata(meter,out)
    intervals(out)
    with ((out/"inverse.tsv").open("w") as f,(out/"partitions.tsv").open("w") as g,
          (out/"residuals.tsv").open("w") as h,(out/"generation.tsv").open("w") as k):
        observed = table(f,"chart mode observations headers parseErrors spellingErrors inverseErrors "
                           "suffixErrors replayErrors sourceErrors")
        views = table(g,"chart mode depth expectedViews prefixClasses splitViews mergedPrefixes "
                        "extraVisible projectionErrors prematurelyReadable")
        edges = table(h,"chart mode words openPrefixes liveDigits excludedDigits singletons missingErrors "
                        "extraErrors admittedErrors mutationErrors terminalErrors")
        generated = table(k,"chart mode openPrefixes completeWords observations deadErrors singletonErrors "
                            "missingErrors extraErrors splitErrors spellingErrors replayErrors")
        for name in ("presence","measured","joint"):
            for mode in ("staged","whole"):
                port_space(programs["implicit"],name,mode,ref[name,mode],observed,views,edges,generated)
                h.flush()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("atlas",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    publish(args.source,args.atlas,args.out)
