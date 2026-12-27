//! Original byte partitions, including packed pixels, extension blocks, ICC
//! profiles, exact markup and any trailing material. No decoding to a raster.
use crate::forms::*;
use std::fmt::Write;
#[derive(Default)]
pub struct Art {
    pub marks: Spans,
    pub kind: String,
    pub frames: usize,
    pub delay: u64,
    pub details: String,
    pub actions: usize,
    pub choices: usize,
    pub triggers: usize,
    pub status: String,
}
impl Art {
    fn finish(&mut self, src: &[u8]) {
        if self.marks.end() < src.len() {
            self.marks.add(src.len(), ROOT, b"TAIL");
        }
    }
}
fn subblocks(s: &[u8], mut i: usize) -> Option<usize> {
    loop {
        let n = *s.get(i)? as usize;
        i += 1;
        if n == 0 {
            return Some(i);
        }
        i += n;
    }
}
fn palette(flags: u8) -> usize {
    if flags & 128 == 0 { 0 } else { 6 << (flags & 7) }
}
fn le(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}
fn gif(a: &mut Art, s: &[u8]) -> Option<()> {
    let mut i = 13 + palette(*s.get(10)?);
    s.get(..i)?;
    let header = a.marks.add(i, ROOT, b"HEAD");
    let mut control = None;
    let mut scope = header;
    let mut loop_count = None;
    while i < s.len() {
        let start = i;
        match s[i] {
            0x3b => {
                a.marks.add(i + 1, header, b"STOP");
                return Some(());
            }
            0x21 => {
                let label = *s.get(i + 1)?;
                i = subblocks(s, i + 2)?;
                let data = s.get(start..i)?;
                let kind = match label {
                    0xf9 if data.len() == 8 => {
                        control = Some((data[3], le(&data[4..]), data[6]));
                        b"GCTL"
                    }
                    0xff => {
                        if data.len() >= 19
                            && matches!(&data[3..14], b"NETSCAPE2.0" | b"ANIMEXTS1.0")
                            && data[14..16] == [3, 1]
                        {
                            loop_count = Some(le(&data[16..]));
                        }
                        b"APPL"
                    }
                    0xfe => b"COMM",
                    0x01 => {
                        control = None;
                        b"PTXT"
                    }
                    _ => b"EXTN",
                };
                if label == 0xf9 {
                    scope = header;
                }
                let id = a.marks.add(i, scope, kind);
                if kind == b"GCTL" {
                    scope = id;
                }
                if kind == b"PTXT" {
                    scope = header;
                }
            }
            0x2c => {
                let d = s.get(i..i + 10)?;
                let end_prefix = i + 10 + palette(d[9]) + 1;
                i = subblocks(s, end_prefix)?;
                let descriptor = a.marks.add(end_prefix, scope, b"IMAG");
                scope = header;
                a.marks.add(i, descriptor, b"LZW ");
                let (flags, time, idx) = control.take().unwrap_or_default();
                writeln!(
                    a.details,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    a.frames,
                    start,
                    i,
                    le(&d[1..]),
                    le(&d[3..]),
                    le(&d[5..]),
                    le(&d[7..]),
                    time,
                    (flags >> 2) & 7,
                    if flags & 1 == 1 { idx as i32 } else { -1 },
                    d[9] >> 6 & 1,
                    loop_count.map_or(-1, i32::from)
                )
                .unwrap();
                a.delay += time as u64;
                a.frames += 1;
            }
            _ => return None,
        }
    }
    None
}
fn png(a: &mut Art, s: &[u8]) -> Option<()> {
    let head = a.marks.add(8, ROOT, b"HEAD");
    let mut i = 8;
    while i < s.len() {
        let n = u32::from_be_bytes(s.get(i..i + 4)?.try_into().ok()?) as usize;
        let name: &Role = s.get(i + 4..i + 8)?.try_into().ok()?;
        i += n + 12;
        s.get(..i)?;
        if name == b"fcTL" {
            a.frames += 1;
        }
        // Chunk names in a file are data. Only standard grammar roles become
        // metadata, so custom chunks cannot cause a TEXT binding.
        let tag = match name {
            b"IHDR" | b"IDAT" | b"PLTE" | b"IEND" | b"acTL" | b"fcTL" | b"fdAT" | b"tRNS" => name,
            _ => b"CHNK",
        };
        a.marks.add(i, head, tag);
        if name == b"IEND" {
            a.frames = a.frames.max(1);
            return Some(());
        }
    }
    None
}
fn webp(a: &mut Art, s: &[u8]) -> Option<()> {
    let head = a.marks.add(12, ROOT, b"HEAD");
    let mut i = 12;
    while i < s.len() {
        let role = match s.get(i..i + 4)? {
            b"VP8 " | b"VP8L" => b"IMAG",
            b"ANMF" => b"FRAM",
            _ => b"CHNK",
        };
        let n = u32::from_le_bytes(s.get(i + 4..i + 8)?.try_into().ok()?) as usize;
        i += 8 + n + (n & 1);
        s.get(..i)?;
        a.marks.add(i, head, role);
        if role == b"FRAM" || role == b"IMAG" {
            a.frames += 1;
        }
    }
    Some(())
}
fn icon(a: &mut Art, s: &[u8]) -> Option<()> {
    let n = le(s.get(4..6)?) as usize;
    let table = s.get(6..6 + n * 16)?;
    let head = a.marks.add(6 + n * 16, ROOT, b"HEAD");
    let mut extents = Vec::new();
    for record in table.chunks_exact(16) {
        let size = u32::from_le_bytes(record[8..12].try_into().ok()?) as usize;
        let start = u32::from_le_bytes(record[12..].try_into().ok()?) as usize;
        extents.push((start, start + size));
    }
    extents.sort();
    for (start, end) in extents {
        if start < a.marks.end() || end > s.len() {
            return None;
        }
        if start > a.marks.end() {
            a.marks.add(start, head, b"GAP ");
        }
        a.marks.add(end, head, b"IMAG");
        a.frames += 1;
    }
    Some(())
}
fn jpeg(a: &mut Art, s: &[u8]) -> Option<()> {
    let head = a.marks.add(2, ROOT, b"HEAD");
    let mut i = 2;
    while i < s.len() {
        if s[i] != 255 {
            return None;
        }
        while *s.get(i)? == 255 {
            i += 1;
        }
        let code = s[i];
        i += 1;
        if code == 0xd9 {
            a.marks.add(i, head, b"STOP");
            return Some(());
        }
        if matches!(code, 0xd0..=0xd8 | 1) {
            a.marks.add(i, head, b"MARK");
            continue;
        }
        let len = u16::from_be_bytes(s.get(i..i + 2)?.try_into().ok()?) as usize;
        if len < 2 {
            return None;
        }
        i += len;
        s.get(..i)?;
        let role = match code {
            0xda => b"SOS ",
            0xdb => b"DQT ",
            0xc4 => b"DHT ",
            0xc0..=0xcf => b"SOF ",
            0xe0..=0xef => b"APP ",
            _ => b"MARK",
        };
        let mark = a.marks.add(i, head, role);
        if code != 0xda {
            continue;
        }
        a.frames = 1;
        let mut lo = i;
        while i < s.len() {
            if s[i] != 255 {
                i += 1;
                continue;
            }
            let start = i;
            while *s.get(i)? == 255 {
                i += 1;
            }
            if s[i] == 0 {
                i += 1;
                continue;
            }
            if matches!(s[i], 0xd0..=0xd7) {
                i += 1;
                a.marks.add(i, mark, b"RSTR");
                lo = i;
                continue;
            }
            i = start;
            break;
        }
        if i > lo {
            a.marks.add(i, mark, b"SCAN");
        }
    }
    None
}
fn element(a: &mut Art, node: roxmltree::Node<'_, '_>, parent: u32) {
    let role = match node.tag_name().name() {
        "action" | "JumpEvent" | "NHSceneChange" => {
            a.actions += 1;
            b"ACTN"
        }
        "YesNoChoice" | "LockoutChoice" | "BranchMacro" | "choice" => {
            a.choices += 1;
            b"FORK"
        }
        "trigger" | "IfTrue" | "IfFalse" | "IfGTE" | "IfLTE" | "IfEqual" => {
            a.triggers += 1;
            b"COND"
        }
        "scene" | "room" => b"ROOM",
        "sprite" | "character" => b"OBJ ",
        "animation" => b"ANIM",
        "args" => b"ARGS",
        "asset" | "assets" => b"ASST",
        _ => b"ELEM",
    };
    let end = node.range().end;
    let inner = node.children().next().map_or(end, |c| c.range().start);
    let here = a.marks.add(inner, parent, role);
    for c in node.children() {
        if a.marks.end() < c.range().start {
            a.marks.add(c.range().start, here, b"TEXT");
        }
        if c.is_element() {
            element(a, c, here);
        } else {
            a.marks.add(c.range().end, here, if c.is_text() { b"TEXT" } else { b"MARK" });
        }
    }
    if a.marks.end() < end {
        a.marks.add(end, here, b"EXIT");
    }
}
pub fn parse(s: &[u8], ext: &str) -> Option<Art> {
    let mut a = Art::default();
    let complete = if s.starts_with(b"GIF87a") || s.starts_with(b"GIF89a") {
        let done = gif(&mut a, s);
        a.kind = if a.frames > 1 { "gif-animated" } else { "gif-still" }.into();
        done
    } else if s.starts_with(b"\x89PNG\r\n\x1a\n") {
        let done = png(&mut a, s);
        a.kind = if a.frames > 1 { "png-animated" } else { "png" }.into();
        done
    } else if s.starts_with(b"\xff\xd8") {
        a.kind = "jpeg".into();
        jpeg(&mut a, s)
    } else if s.starts_with(b"RIFF") && s.get(8..12) == Some(b"WEBP") {
        a.kind = "webp".into();
        webp(&mut a, s)
    } else if s.starts_with(b"\0\0\x01\0") && ext == "ico" {
        a.kind = "ico".into();
        icon(&mut a, s)
    } else if ext == "xml" {
        let doc = roxmltree::Document::parse(std::str::from_utf8(s).ok()?).ok()?;
        let root = doc.root_element();
        a.kind = match root.tag_name().name() {
            "sburb" => "sburb",
            "scene" => "scene",
            _ => "xml",
        }
        .into();
        if root.range().start > 0 {
            a.marks.add(root.range().start, ROOT, b"HEAD");
        }
        element(&mut a, root, ROOT);
        Some(())
    } else {
        return None;
    };
    a.status = if complete.is_some() { "parsed" } else { "partial" }.into();
    a.finish(s);
    Some(a)
}
