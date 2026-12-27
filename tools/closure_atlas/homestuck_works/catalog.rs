//! Match the archive's own album, track and Flash keys. A player ID is
//! a reference. A byte-bearing audio document requires a local recording.
use crate::forms::*;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::Path,
};

fn db(name: &str) -> io::Result<Value> {
    let b = fs::read(format!("pack/archive/data/{name}.json"))?;
    Ok(serde_json::from_slice(&b)?)
}
fn local(id: &str, pages: &Value) -> Vec<String> {
    if id == "ps_titlescreen" {
        return vec!["pack/extras/PS_titlescreen/PS_titlescreen.swf".into()];
    }
    if let Some(key) = id.strip_prefix("assets://") {
        return vec![format!("pack/{key}")];
    }
    pages[id]["media"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m.as_str())
        .map(|m| format!("pack/{}", m.trim_start_matches("assets://").trim_start_matches('/')))
        .collect()
}
pub fn build(paths: &[String], dir: &str, owned: Option<&String>) -> io::Result<()> {
    let music = db("music")?;
    let story = db("mspa")?;
    let tracks = music["tracks"].as_object().ok_or(io::Error::other("track catalog"))?;
    let mut docs = vec![];
    let mut sources = BTreeMap::new();
    let mut audio = crate::log(dir, "tracks", "track\tbandcamp_id\tpages\tlocal_recording\tbytes")?;
    let mut links = crate::log(dir, "credits", "page\ttrack\tasset\tpresent\tbandcamp_id")?;
    let mut packets = Vec::new();
    let mut packet_source = |src: &str| {
        packets.push(Document::new(src, "packet-stream", &crate::extension(src), "packets", Spans::default()))
    };
    for src in paths {
        if matches!(
            &crate::extension(src)[..],
            "ogg" | "oga" | "mp3" | "mpga" | "wav" | "m4a" | "flv" | "mov" | "mp4" | "webm" | "wmv"
        ) {
            packet_source(src);
        }
    }
    if let Some(list) = owned {
        // No URL/format guessing. Each row explicitly binds one local file
        // to a key from the user's catalog. Keep the uploaded bytes intact.
        for row in fs::read_to_string(list)?.lines().filter(|s| !s.is_empty()) {
            let (key, src) = row.split_once('\t').ok_or(io::Error::other("expected track TAB local path"))?;
            if !tracks.contains_key(key) || sources.contains_key(key) || key.contains(['/', '\\']) {
                return Err(io::Error::other(format!("unknown or duplicate track {key}")));
            }
            let dst = format!("views/owned/{key}.{}", crate::extension(src));
            fs::create_dir_all("views/owned")?;
            let len = fs::copy(src, &dst)?;
            docs.push(Document::new(&dst, "local-recording", "audio", "binary", Spans::default()));
            packet_source(&dst);
            sources.insert(key.to_owned(), (dst, len));
        }
    }
    let mut p = Product::default();
    let root = p.node(ROOT, b"CATL", b"UHC2");
    // Cargo feature unification can change the iteration order of
    // serde_json maps. Only record keys are unordered. The lists of
    // credits and of media on a page keep their declared order.
    for (key, t) in tracks.iter().collect::<BTreeMap<_, _>>() {
        let owner = p.node(root, b"TRAK", key.as_bytes());
        let bc = t["bandcampId"].as_u64();
        if let Some(id) = bc {
            p.node(owner, b"BCID", &id.to_le_bytes());
        }
        for (kind, prop) in [(b"ALBM", "album"), (b"NAME", "name")] {
            if let Some(text) = t[prop].as_str() {
                p.node(owner, kind, text.as_bytes());
            }
        }
        let mut pages = 0;
        for page in t["pages"].as_array().into_iter().flatten().filter_map(|v| v.as_str()) {
            p.node(owner, b"PAGE", page.as_bytes());
            pages += 1;
        }
        let (file, bytes) = sources.get(key).map_or(("", 0), |(f, n)| (f.as_str(), *n));
        if !file.is_empty() {
            p.node(owner, b"FILE", file.as_bytes());
        }
        writeln!(audio, "{key}\t{}\t{pages}\t{file}\t{bytes}", bc.map_or(String::new(), |n| n.to_string()))?;
    }
    let credits = music["flashes"].as_object().ok_or(io::Error::other("flash credits"))?;
    for (page, f) in credits.iter().collect::<BTreeMap<_, _>>() {
        let entry = p.node(root, b"SHOW", page.as_bytes());
        let paths = local(page, &story["story"]);
        for src in &paths {
            p.node(entry, b"FILE", src.as_bytes());
        }
        for key in f["tracks"].as_array().into_iter().flatten().filter_map(|v| v.as_str()) {
            p.node(entry, b"CRED", key.as_bytes());
            let bc = music["tracks"][key]["bandcampId"].as_u64().map_or(String::new(), |id| id.to_string());
            for path in &paths {
                writeln!(links, "{page}\t{key}\t{path}\t{}\t{bc}", u8::from(Path::new(path).is_file()))?;
            }
        }
    }
    docs.push(p.save("views/music/credits.bin", "track-links", "soundtrack")?);
    audio.flush()?;
    links.flush()?;
    manifest(&format!("{dir}/packets"), packets)?;
    manifest(dir, docs)
}
