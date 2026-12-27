//! Convert the local collection to declarations for the shared archive writer.
use collection_sources::forms;
mod art;
mod avm;
mod catalog;
mod flash;
use forms::*;
use rayon::prelude::*;
use std::{
    fs,
    io::{self, BufWriter, Write},
    path::Path,
};
use walkdir::{DirEntry, WalkDir};

fn keep(e: &DirEntry) -> bool {
    !e.file_name().to_string_lossy().starts_with('.') && e.path() != Path::new("pack/archive/data/plugins")
}
fn inventory() -> io::Result<Vec<String>> {
    let mut result = Vec::new();
    for item in WalkDir::new("pack").into_iter().filter_entry(keep) {
        let item = item?;
        if item.file_type().is_file() {
            result.push(
                item.into_path()
                    .into_os_string()
                    .into_string()
                    .map_err(|_| io::Error::other("non-UTF8 filename"))?,
            );
        }
    }
    result.sort();
    Ok(result)
}
fn extension(path: &str) -> String {
    Path::new(path).extension().and_then(|s| s.to_str()).unwrap_or_default().to_ascii_lowercase()
}
fn log(dir: &str, name: &str, header: &str) -> io::Result<BufWriter<fs::File>> {
    let mut f = BufWriter::new(fs::File::create(format!("{dir}/{name}.tsv"))?);
    writeln!(f, "{header}")?;
    Ok(f)
}
fn source(path: &str) -> io::Result<(Document, art::Art)> {
    let ext = extension(path);
    if matches!(ext.as_str(), "gif" | "jpg" | "jpeg" | "png" | "xml" | "ico") {
        let data = fs::read(path)?;
        if let Some(mut a) = art::parse(&data, &ext) {
            let d = Document::new(path, "original", &a.kind, "spans", std::mem::take(&mut a.marks));
            return Ok((d, a));
        }
        if data.trim_ascii_start().get(..14).is_some_and(|x| x.eq_ignore_ascii_case(b"<!DOCTYPE HTML")) {
            let a = art::Art { kind: "archived-html".into(), status: "literal".into(), ..Default::default() };
            return Ok((Document::new(path, "original", &a.kind, "text", Spans::default()), a));
        }
    }
    let text = matches!(ext.as_str(), "xml" | "html" | "js" | "css" | "md" | "json" | "txt" | "");
    let mut a = art::Art::default();
    a.kind = if ext.is_empty() { "dialogue".into() } else { ext };
    a.status = if matches!(a.kind.as_str(), "jpg" | "jpeg" | "gif" | "png" | "xml") {
        "literal-fallback"
    } else {
        "literal"
    }
    .into();
    let mut marks = Spans::default();
    let n = fs::metadata(path)?.len() as usize;
    if a.kind == "swf" && n > 8 {
        let header = marks.add(8, ROOT, b"HEAD");
        marks.add(n, header, b"BODY");
    }
    let d = Document::new(path, "original", &a.kind, if text { "text" } else { "binary" }, marks);
    Ok((d, a))
}
fn originals(paths: &[String], dir: &str) -> io::Result<()> {
    let rows = paths.par_iter().map(|p| source(p)).collect::<io::Result<Vec<_>>>()?;
    let mut table =
        log(dir, "sources", "path\tkind\tstatus\tspans\tframes\tdelay_cs\tactions\tchoices\ttriggers")?;
    let mut gif = log(
        dir,
        "gif",
        "path\tframe\tfrom\tuntil\tleft\ttop\twidth\theight\tdelay_cs\tdisposal\ttransparent\tinterlaced\tloop_count",
    )?;
    let mut docs = Vec::new();
    for (d, a) in rows {
        writeln!(
            table,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            d.path,
            d.kind,
            a.status,
            d.spans.0.len(),
            a.frames,
            a.delay,
            a.actions,
            a.choices,
            a.triggers
        )?;
        for row in a.details.lines() {
            writeln!(gif, "{}\t{row}", d.path)?;
        }
        docs.push(d);
    }
    table.flush()?;
    gif.flush()?;
    manifest(dir, docs)
}
fn main() -> io::Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    let dir = &args[2];
    fs::create_dir_all(dir)?;
    let paths = inventory()?;
    match args[1].as_str() {
        "originals" => originals(&paths, dir),
        "music" => catalog::build(&paths, dir, args.get(3)),
        "flash" => flash::parse(&paths, dir),
        _ => Err(io::Error::other("unknown source set")),
    }
}
