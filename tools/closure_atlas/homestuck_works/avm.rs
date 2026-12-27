//! Static sections supplied by the SWF parser. A block is emitted once.
//! Conditional fallthrough precedes the taken edge. References preserve
//! joins, exits and cycles without unrolling a single runtime iteration.
use crate::forms::{Product, Role};
use std::collections::{BTreeMap, VecDeque};
use swf::{avm1, avm2, extensions::ReadSwfExt};

#[derive(Default)]
pub struct Stats {
    pub avm1: usize,
    pub avm2: usize,
    pub ops: usize,
    pub blocks: usize,
    pub splits: usize,
    pub joins: usize,
    pub loops: usize,
    pub exits: usize,
    pub external: usize,
    pub unknown: usize,
    pub suffixes: usize,
    pub catch: usize,
    pub bytes: usize,
    pub copied: usize,
    pub outside: Vec<(usize, usize, i64, usize, u8)>,
    pub exact: usize,
    pub bodies: usize,
}

enum Flow {
    Next,
    Stop,
    Jump(i64),
    If(i64),
    Wait(u8),
    Switch(Vec<i64>),
}
struct Inst {
    start: usize,
    end: usize,
    flow: Flow,
}
type Slice<'a> = (&'static Role, &'a [u8]);

fn emit(
    code: &[u8],
    ops: &[Inst],
    nested: &[Slice<'_>],
    exceptions: &[avm2::types::Exception],
    p: &mut Product,
    parent: u32,
    s: &mut Stats,
) {
    s.ops += ops.len();
    let first = p.spans.0.len();
    // Each block starts at a declared entry or a control boundary. The
    // offsets in this observation are local byte offsets, never pointers.
    let mut labels: BTreeMap<usize, usize> = BTreeMap::new();
    let mut exits: BTreeMap<usize, Vec<(&Role, i64)>> = BTreeMap::new();
    let mut lead = |offset: i64| {
        if let Ok(i) = ops.binary_search_by_key(&(offset as usize), |o| o.start) {
            labels.insert(offset as usize, i);
        }
    };
    lead(0);
    for e in exceptions {
        lead(e.from_offset.into());
        lead(e.to_offset.into());
        lead(e.target_offset.into());
        p.words(
            parent,
            b"CATH",
            &[e.from_offset, e.to_offset, e.target_offset, e.type_name.0, e.variable_name.0],
        );
        s.catch += 1;
    }
    for (i, op) in ops.iter().enumerate() {
        let after = op.end as i64;
        let edges: Vec<(&Role, i64)> = match &op.flow {
            Flow::Next => continue,
            Flow::Stop => vec![],
            Flow::Jump(t) => vec![(b"JUMP", *t)],
            Flow::If(t) => vec![(b"NEXT", after), (b"TAKE", *t)],
            Flow::Wait(n) => {
                let skip = ops.get(i + *n as usize + 1).map_or(code.len(), |x| x.start);
                vec![(b"NEXT", after), (b"SKIP", skip as i64)]
            }
            Flow::Switch(v) => v
                .iter()
                .enumerate()
                .map(|(j, &t)| {
                    let role: &Role = if j == 0 { b"DFLT" } else { b"CASE" };
                    (role, t)
                })
                .collect(),
        };
        lead(after);
        for &(_, t) in &edges {
            lead(t);
        }
        if edges.len() > 1 {
            s.splits += 1;
        }
        exits.insert(i, edges);
    }
    let mut scheduled = vec![false; ops.len()];
    let mut queue = VecDeque::new();
    let mut chunks = Vec::new();
    for &(kind, bytes) in nested {
        if !bytes.is_empty() {
            // Ruffle returns slices of the same action stream, including
            // function bodies beyond their variable-size action headers.
            let offset = bytes.as_ptr() as usize - code.as_ptr() as usize;
            chunks.push((offset, kind, bytes));
        }
    }
    chunks.sort_by_key(|x| x.0);
    for &initial in labels.values() {
        if scheduled[initial] {
            continue;
        }
        scheduled[initial] = true;
        queue.push_back(initial);
        while let Some(i) = queue.pop_front() {
            let at = ops[i].start;
            let stop = labels.range(at + 1..).next().map_or(ops.len(), |(_, v)| *v);
            let end = ops[stop - 1].end;
            let block = p.words(parent, b"BLOC", &[at as u32, (end - at) as u32]);
            s.blocks += 1;
            let mut head = at;
            let first = chunks.partition_point(|t| t.0 < at);
            for &(lo, kind, inner) in chunks[first..].iter().take_while(|x| x.0 < end) {
                if lo > head {
                    p.node(block, b"CODE", &code[head..lo]);
                    s.copied += lo - head;
                }
                let env = p.words(block, kind, &[lo as u32, inner.len() as u32]);
                action(inner, p, env, s);
                head = lo + inner.len();
            }
            if end > head {
                p.node(block, b"CODE", &code[head..end]);
                s.copied += end - head;
            }
            let straight = [(b"NEXT", end as i64)];
            let edges = exits.get(&(stop - 1)).map_or(&straight[..], |v| v.as_slice());
            for &(kind, target) in edges {
                p.words(block, kind, &[target as u32]);
                if target == code.len() as i64 {
                    s.exits += 1;
                    continue;
                }
                if let Some(&next) = labels.get(&(target as usize)) {
                    if next <= i {
                        s.loops += 1;
                    }
                    if !scheduled[next] {
                        scheduled[next] = true;
                        queue.push_back(next);
                    } else {
                        s.joins += 1;
                    }
                } else {
                    s.external += 1;
                    s.outside.push((ops[stop - 1].start, end, target, code.len(), code[ops[stop - 1].start]));
                }
            }
        }
    }
    let end = ops.last().map_or(0, |op| op.end);
    if end < code.len() {
        p.node(parent, b"TAIL", &code[end..]);
        s.suffixes += 1;
        s.copied += code.len() - end;
    }
    s.bodies += 1;
    if reassembled(p, parent, first, code) {
        s.exact += 1;
    }
}

// Invert the block permutation. Each nested body already has its own
// independent comparison. At the outer level its original range is
// accounted for at the declaration, and its bytes belong to that child.
fn reassembled(p: &Product, parent: u32, first: usize, src: &[u8]) -> bool {
    let mut chunks = vec![];
    let mut block = 0;
    let mut write = 0;
    let mut limit = 0;
    let start = p.spans.0[first - 1].0;
    let mut lo = start;
    for (idx, &(hi, owner, kind)) in p.spans.0.iter().enumerate().skip(first) {
        let data = &p.bytes[lo..hi];
        lo = hi;
        let word = |i| u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        if owner == parent && &kind == b"BLOC" {
            if write != limit {
                return false;
            }
            block = idx as u32;
            write = word(0);
            limit = write + word(4);
            chunks.push((write, limit));
        } else if owner == parent && &kind == b"TAIL" {
            if !src.ends_with(data) {
                return false;
            }
            chunks.push((src.len() - data.len(), src.len()));
        } else if owner == block && &kind == b"CODE" {
            if src.get(write..write + data.len()) != Some(data) {
                return false;
            }
            write += data.len();
        } else if owner == block && matches!(&kind, b"FUNC" | b"FUN2" | b"TRY " | b"WITH" | b"CTCH" | b"FINL")
        {
            if word(0) != write {
                return false;
            }
            write += word(4);
        }
    }
    chunks.sort_unstable();
    let mut next = 0;
    for (a, b) in chunks {
        if a != next {
            return false;
        }
        next = b;
    }
    write == limit && next == src.len()
}

pub fn action(code: &[u8], p: &mut Product, parent: u32, s: &mut Stats) {
    use avm1::types::Action::*;
    s.avm1 += 1;
    s.bytes += code.len();
    let mut reader = avm1::read::Reader::new(code);
    let mut ops = vec![];
    let mut children: Vec<Slice> = vec![];
    while !reader.as_slice().is_empty() {
        let start = code.len() - reader.as_slice().len();
        let Ok(op) = reader.read_action() else { break };
        let end = code.len() - reader.as_slice().len();
        if end <= start {
            break;
        }
        let flow = match op {
            End | Return | Throw => Flow::Stop,
            Jump(j) => Flow::Jump(end as i64 + i64::from(j.offset)),
            If(j) => Flow::If(end as i64 + i64::from(j.offset)),
            WaitForFrame(w) => Flow::Wait(w.num_actions_to_skip),
            WaitForFrame2(w) => Flow::Wait(w.num_actions_to_skip),
            DefineFunction(f) => {
                children.push((b"FUNC", f.actions));
                Flow::Next
            }
            DefineFunction2(f) => {
                children.push((b"FUN2", f.actions));
                Flow::Next
            }
            With(w) => {
                children.push((b"WITH", w.actions));
                Flow::Next
            }
            Try(t) => {
                children.push((b"TRY ", t.try_body));
                if let Some((_, b)) = t.catch_body {
                    children.push((b"CTCH", b));
                }
                if let Some(b) = t.finally_body {
                    children.push((b"FINL", b));
                }
                Flow::Next
            }
            Unknown(_) => {
                s.unknown += 1;
                Flow::Next
            }
            _ => Flow::Next,
        };
        ops.push(Inst { start, end, flow });
    }
    for (_, data) in &children {
        s.bytes -= data.len();
    }
    emit(code, &ops, &children, &[], p, parent, s);
}

// AVM2 uses relative-to-next conditional offsets. A lookupswitch
// measures offsets from the opcode itself and retains its case order.
pub fn abc(data: &[u8], p: &mut Product, parent: u32, s: &mut Stats) -> bool {
    use avm2::types::Op::*;
    let Ok(abc) = avm2::read::Reader::new(data).read() else { return false };
    for m in abc.method_bodies {
        s.avm2 += 1;
        let code = &m.code;
        s.bytes += code.len();
        let env = p.words(
            parent,
            b"METH",
            &[
                m.method.0,
                code.len() as u32,
                m.max_stack,
                m.num_locals,
                m.init_scope_depth,
                m.max_scope_depth,
            ],
        );
        let mut ops = Vec::new();
        let mut reader = avm2::read::Reader::new(code);
        while !reader.as_slice().is_empty() {
            let start = code.len() - reader.as_slice().len();
            let Ok(op) = reader.read_op() else { break };
            let end = code.len() - reader.as_slice().len();
            if end <= start {
                break;
            }
            let flow = match op {
                ReturnValue | ReturnVoid | Throw => Flow::Stop,
                Jump { offset } => Flow::Jump(end as i64 + i64::from(offset)),
                IfEq { offset }
                | IfFalse { offset }
                | IfGe { offset }
                | IfGt { offset }
                | IfLe { offset }
                | IfLt { offset }
                | IfNe { offset }
                | IfNge { offset }
                | IfNgt { offset }
                | IfNle { offset }
                | IfNlt { offset }
                | IfStrictEq { offset }
                | IfStrictNe { offset }
                | IfTrue { offset } => Flow::If(end as i64 + i64::from(offset)),
                LookupSwitch(table) => Flow::Switch(
                    std::iter::once(table.default_offset)
                        .chain(table.case_offsets.iter().copied())
                        .map(|x| start as i64 + i64::from(x))
                        .collect(),
                ),
                _ => Flow::Next,
            };
            ops.push(Inst { start, end, flow });
        }
        emit(code, &ops, &[], &m.exceptions, p, env, s);
    }
    true
}
