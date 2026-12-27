//! Independent observations of the tag tape and of static AVM entry points.
//! Dynamic execution lives in observe.rs. The original CWS/FWS/ZWS file has
//! its own byte-exact spelling in the originals manifest.
use crate::{avm, forms::*};
use rayon::prelude::*;
use std::{
    fs,
    io::{self, Write},
    path::Path,
};
use swf::{Tag, extensions::ReadSwfExt, read::Reader};

#[derive(Default)]
struct Index {
    tape: Spans,
    graph: Product,
    code: avm::Stats,
    sprites: usize,
    tags: usize,
    frames: usize,
    buttons: usize,
    clips: usize,
    embedded: usize,
    streams: usize,
    sound_bytes: usize,
    video: usize,
    skipped: usize,
    partial: usize,
}
fn label(tag: u16) -> &'static Role {
    match tag {
        0 => b"END ",
        1 => b"SHOW",
        4 | 26 | 70 | 94 => b"PLAC",
        5 | 28 => b"DROP",
        6 | 21 | 35 | 90 => b"JPEG",
        7 | 34 => b"BUTN",
        12 => b"ACTN",
        14 => b"SND ",
        15 | 89 => b"PLAY",
        17 => b"BSND",
        18 | 45 => b"ASTR",
        19 => b"AUDK",
        20 | 36 => b"BITS",
        39 => b"SPRT",
        43 => b"NAME",
        59 => b"INIT",
        60 => b"VSTR",
        61 => b"VIDP",
        72 | 82 => b"ABC ",
        _ => b"TAG ",
    }
}
impl Index {
    fn actions(&mut self, tag: Tag<'_>, origin: [u32; 3], parent: u32) {
        let g = &mut self.graph;
        let s = &mut self.code;
        match tag {
            Tag::DoAction(data) | Tag::DoInitAction { action_data: data, .. } => {
                let p =
                    g.words(parent, if matches!(tag, Tag::DoAction(_)) { b"ACTN" } else { b"INIT" }, &origin);
                avm::action(data, g, p, s);
            }
            Tag::PlaceObject(po) => {
                if let Some(records) = po.clip_actions {
                    let p = g.words(parent, b"PLAC", &origin);
                    for a in records.records {
                        let e = g.words(p, b"CLIP", &[a.events.bits(), u32::from(a.key_code.unwrap_or(0))]);
                        avm::action(a.action_data, g, e, s);
                        self.clips += 1;
                    }
                }
            }
            Tag::DefineButton(b) | Tag::DefineButton2(b) => {
                let p = g.words(parent, b"BUTN", &origin);
                for a in b.actions {
                    let e = g.words(p, b"WHEN", &[u32::from(b.id), u32::from(a.conditions.bits())]);
                    avm::action(a.action_data, g, e, s);
                    self.buttons += 1;
                }
            }
            Tag::DoAbc(data) | Tag::DoAbc2(swf::DoAbc2 { data, .. }) => {
                let p = g.words(parent, b"ABC ", &origin);
                if !avm::abc(data, g, p, s) {
                    g.node(p, b"TAIL", data);
                    self.skipped += 1;
                }
            }
            _ => (),
        }
    }
    fn timeline(&mut self, mut data: &[u8], ver: u8, owner: u32, sprite: u32, parent: u32) {
        let mut frame = 0;
        let mut scope = owner;
        while !data.is_empty() {
            let lo = self.tape.end();
            let mut reader = Reader::new(data, ver);
            let Ok((tag, size)) = reader.read_tag_code_and_length() else {
                self.partial += 1;
                break;
            };
            let header = data.len() - reader.as_slice().len();
            let Some((raw, rest)) = data.split_at_checked(header + size) else {
                self.partial += 1;
                break;
            };
            let payload = &raw[header..];
            let head = self.tape.add(lo + header, scope, label(tag));
            if scope == owner {
                scope = head;
            }
            self.tags += 1;
            if tag == 39 && size >= 4 {
                self.sprites += 1;
                let id = u32::from(u16::from_le_bytes([payload[0], payload[1]]));
                let timeline = self.tape.add(lo + header + 4, head, b"TIME");
                let entry = self.graph.words(parent, b"SPRT", &[id, frame, lo as u32]);
                self.timeline(&payload[4..], ver, timeline, id, entry);
            } else if size > 0 {
                let (start, role) = match tag {
                    14 => {
                        self.embedded += 1;
                        (7, b"AUDK")
                    }
                    19 => {
                        self.streams += 1;
                        (0, b"AUDK")
                    }
                    61 => {
                        self.video += 1;
                        (4, b"VIDP")
                    }
                    _ => (0, b"DATA"),
                };
                if start > 0 && start < size {
                    let meta = self.tape.add(lo + header + start, head, b"DESC");
                    self.tape.add(lo + raw.len(), meta, role);
                } else {
                    self.tape.add(lo + raw.len(), head, role);
                }
                if tag == 14 || tag == 19 {
                    self.sound_bytes += size.saturating_sub(start);
                }
                if matches!(tag, 4 | 7 | 12 | 26 | 34 | 59 | 70 | 72 | 82 | 94) {
                    match Reader::new(raw, ver).read_tag() {
                        Ok(action) => self.actions(action, [sprite, frame, lo as u32], parent),
                        Err(_) => self.skipped += 1,
                    }
                }
            }
            data = rest;
            if tag == 1 {
                frame += 1;
                self.frames += 1;
                scope = owner;
            }
            if tag == 0 {
                break;
            }
        }
        if !data.is_empty() {
            self.tape.add(self.tape.end() + data.len(), owner, b"TAIL");
        }
    }
}

fn file(path: &str) -> io::Result<(String, Vec<Document>, Vec<String>)> {
    let file = fs::read(path)?;
    let swf = swf::decompress_swf(&file[..]).map_err(|e| io::Error::other(format!("{path} {e}")))?;
    let version = swf.header.version();
    let mut x = Index::default();
    let root = x.graph.words(ROOT, b"FILE", &[version.into(), swf.header.num_frames().into()]);
    x.timeline(&swf.data, version, ROOT, 0, root);
    let mut docs = vec![];
    let suffix = path.strip_prefix("pack/").unwrap();
    let tags = format!("views/tags/{suffix}.tags");
    fs::create_dir_all(Path::new(&tags).parent().unwrap())?;
    fs::write(&tags, &swf.data)?;
    docs.push(Document::new(&tags, "tag-stream", "swf-tags", "spans", x.tape).derived_from(path));
    let c = &x.code;
    if c.avm1 + c.avm2 > 0 || x.skipped > 0 {
        docs.push(
            x.graph
                .save(&format!("views/graph/{suffix}.blocks"), "static-branches", "avm")?
                .derived_from(path),
        );
    }
    let outside = c
        .outside
        .iter()
        .map(|&(lo, hi, target, len, op)| format!("{path}\t{lo}\t{hi}\t{target}\t{len}\t{op:02x}"))
        .collect();
    let mut row = path.to_owned();
    for n in [
        version as usize,
        swf.data.len(),
        x.tags,
        x.sprites,
        x.frames,
        x.buttons,
        x.clips,
        x.embedded,
        x.streams,
        x.sound_bytes,
        x.video,
        c.avm1,
        c.avm2,
        c.ops,
        c.blocks,
        c.splits,
        c.joins,
        c.loops,
        c.exits,
        c.external,
        c.catch,
        c.unknown,
        c.suffixes,
        x.skipped,
        x.partial,
        c.bytes,
        c.copied,
        c.bodies,
        c.exact,
    ] {
        row.push('\t');
        row.push_str(&n.to_string());
    }
    Ok((row, docs, outside))
}
pub fn parse(paths: &[String], dir: &str) -> io::Result<()> {
    let mut table = crate::log(
        dir,
        "swf",
        concat!(
            "path\tversion\ttag_bytes\ttags\tsprites\tframes\tbutton_actions\tclip_actions\tdefine_sound",
            "\tstream_blocks\tsound_payload_bytes\tvideo_frames\taction_sections\tabc_methods\tops\tblocks",
            "\tsplits\trepeated_targets\tback_edges\tend_targets\texternal\texceptions\tunknown_ops",
            "\tundecoded_tails\tskipped_tags\tpartial_timelines\tcode_bytes\temitted_code_bytes\tbodies\texact_local_order"
        ),
    )?;
    let mut outside = crate::log(dir, "unresolved", "path\tstart\tafter\ttarget\tlocal_length\topcode_hex")?;
    let mut works = vec![];
    let rows = paths
        .par_iter()
        .filter(|p| p.to_ascii_lowercase().ends_with(".swf"))
        .map(|p| file(p))
        .collect::<io::Result<Vec<_>>>()?;
    for (line, docs, unresolved) in rows {
        writeln!(table, "{line}")?;
        works.extend(docs);
        for edge in unresolved {
            writeln!(outside, "{edge}")?;
        }
    }
    outside.flush()?;
    table.flush()?;
    manifest(dir, works)
}
