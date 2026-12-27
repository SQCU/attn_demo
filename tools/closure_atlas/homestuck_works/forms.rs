//! Source declarations. Only the native ccctok writer knows the wire grammar.
//! A span owns [previous_end, end) plus nested children in preorder.
use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::Path,
};

pub type Role = [u8; 4];
pub const ROOT: u32 = u32::MAX;

#[derive(Default)]
pub struct Spans(pub Vec<(usize, u32, Role)>);

impl Spans {
    pub fn add(&mut self, end: usize, parent: u32, role: &Role) -> u32 {
        let id = self.0.len() as u32;
        self.0.push((end, parent, *role));
        id
    }
    pub fn end(&self) -> usize {
        self.0.last().map_or(0, |s| s.0)
    }
}

#[derive(Default)]
pub struct Product {
    pub bytes: Vec<u8>,
    pub spans: Spans,
}
impl Product {
    pub fn node(&mut self, parent: u32, kind: &Role, data: &[u8]) -> u32 {
        self.bytes.extend_from_slice(data);
        self.spans.add(self.bytes.len(), parent, kind)
    }
    pub fn words(&mut self, parent: u32, kind: &Role, data: &[u32]) -> u32 {
        for v in data {
            self.bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.spans.add(self.bytes.len(), parent, kind)
    }
    pub fn save(self, path: &str, relation: &str, kind: &str) -> io::Result<Document> {
        fs::create_dir_all(Path::new(path).parent().unwrap())?;
        fs::write(path, self.bytes)?;
        Ok(Document::new(path, relation, kind, "spans", self.spans))
    }
}
pub struct Document {
    pub path: String,
    pub relation: String,
    pub parent: String,
    pub kind: String,
    pub mode: String,
    pub spans: Spans,
}
impl Document {
    pub fn new(p: &str, r: &str, k: &str, m: &str, spans: Spans) -> Self {
        Self { path: p.into(), parent: p.into(), relation: r.into(), kind: k.into(), mode: m.into(), spans }
    }
    pub fn derived_from(mut self, parent: &str) -> Self {
        self.parent = parent.into();
        self
    }

    // Collection labels are for choosing documents. No label enters CCC.
    fn group(&self) -> &'static str {
        match self.kind.as_str() {
            "gif-still" | "jpeg" | "png" | "webp" | "ico" => "image",
            "gif-animated" | "mp4" | "webm" | "flv" | "mov" | "wmv" => "motion",
            "mp3" | "mpga" | "m4a" | "ogg" | "oga" | "wav" | "audio" => "audio",
            "avm" | "swf" | "swf-tags" => "bytecode",
            "playback" => "runtime",
            "scene" | "sburb" | "soundtrack" => "metadata",
            _ if self.mode == "text" => "text",
            _ => "bytes",
        }
    }
}

// The writer reads the first six fields. The loader index uses the last
// two to keep every view of one source in the same split.
pub fn manifest(folder: &str, mut docs: Vec<Document>) -> io::Result<()> {
    fs::create_dir_all(folder)?;
    docs.sort_by(|a, b| a.path.cmp(&b.path));
    let mut names = BufWriter::new(File::create(format!("{folder}/works.tsv"))?);
    let mut out = BufWriter::new(File::create(format!("{folder}/spans.bin"))?);
    let mut first = 0;
    for d in docs {
        if d.path.contains(['\n', '\t', '\r']) {
            return Err(io::Error::other("unrepresentable path in collection index"));
        }
        writeln!(
            names,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            d.path,
            d.relation,
            d.kind,
            d.mode,
            first,
            d.spans.0.len(),
            d.group(),
            d.parent
        )?;
        first += d.spans.0.len();
        for (end, parent, role) in d.spans.0 {
            out.write_all(&(end as u64).to_le_bytes())?;
            out.write_all(&parent.to_le_bytes())?;
            out.write_all(&role)?;
        }
    }
    out.flush()?;
    names.flush()
}
