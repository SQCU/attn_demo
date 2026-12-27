//! Replay declared inputs in fresh players. No player plug-in, network, filesystem
//! navigator, accelerator, audible output or user credentials are installed.
use collection_sources::forms;
use forms::*;
use rayon::prelude::*;
use ruffle_core::{
    FloatDuration, LoadBehavior, PlayerBuilder, PlayerEvent as Event,
    backend::locale::DeterministicLocaleBackend,
    config::NetworkingAccessMode,
    events::{KeyDescriptor, KeyLocation, LogicalKey, MouseButton, NamedKey, PhysicalKey},
    record,
    tag_utils::SwfMovieData,
};
use std::{
    fs,
    io::{self, Write},
    panic::catch_unwind,
};

#[derive(Clone, Copy)]
enum Input {
    Idle,
    Click(u32, u32),
    Right,
    Space,
    Up,
}
const CHOICES: &[Input] = &[
    Input::Idle,
    Input::Click(50, 50),
    Input::Click(50, 85),
    Input::Click(20, 50),
    Input::Click(80, 50),
    Input::Right,
    Input::Space,
    Input::Up,
];

impl Input {
    fn describe(self) -> [u32; 3] {
        match self {
            Self::Idle => [0, 0, 0],
            Self::Click(x, y) => [1, x, y],
            Self::Right => [2, 0, 0],
            Self::Space => [3, 0, 0],
            Self::Up => [4, 0, 0],
        }
    }
    fn events(self, w: u32, h: u32, down: bool) -> Vec<Event> {
        let (physical_key, logical_key) = match self {
            Self::Idle => return vec![],
            Self::Click(u, v) => {
                let (x, y) = (w as f64 * u as f64 / 100., h as f64 * v as f64 / 100.);
                let button = MouseButton::Left;
                return if down {
                    vec![Event::MouseMove { x, y }, Event::MouseDown { x, y, button, index: Some(0) }]
                } else {
                    vec![Event::MouseUp { x, y, button }]
                };
            }
            Self::Right => (PhysicalKey::ArrowRight, LogicalKey::Named(NamedKey::ArrowRight)),
            Self::Up => (PhysicalKey::ArrowUp, LogicalKey::Named(NamedKey::ArrowUp)),
            Self::Space => (PhysicalKey::Space, LogicalKey::Character(' ')),
        };
        let key = KeyDescriptor { physical_key, logical_key, key_location: KeyLocation::Standard };
        vec![if down { Event::KeyDown { key } } else { Event::KeyUp { key } }]
    }
}

#[derive(Default, PartialEq, Eq)]
struct Frame {
    frame: u32,
    events: Vec<[u32; 5]>,
}
type Trace = Vec<Frame>;
fn run(raw: &[u8], input: Input, warm: usize, steps: usize) -> io::Result<Trace> {
    let movie = SwfMovieData::from_data(raw, "file:///collection/movie.swf".into(), None, None)
        .map_err(|e| io::Error::other(e.to_string()))?;
    record::begin(movie.data());
    let (w, h) = (movie.width().to_pixels().ceil() as u32, movie.height().to_pixels().ceil() as u32);
    let player = PlayerBuilder::new()
        .with_movie(movie)
        .with_autoplay(true)
        .with_load_behavior(LoadBehavior::Blocking)
        .with_allow_networking(NetworkingAccessMode::None)
        .with_locale(DeterministicLocaleBackend::default())
        .with_viewport_dimensions(w.max(1), h.max(1), 1.)
        .build();
    let mut p = player.lock().unwrap();
    let mut states = Vec::with_capacity(warm + steps);
    let dt = FloatDuration::from_millis(1000. / p.frame_rate().max(1.));
    for i in 0..warm + steps {
        if i == warm || i == warm + 2 {
            for e in input.events(w, h, i == warm) {
                p.handle_event(e);
            }
        }
        p.run_frame();
        p.update_timers(dt);
        let events = record::take();
        states.push(Frame { frame: p.current_frame().unwrap_or(0) as u32, events });
    }
    Ok(states)
}
fn emit(out: &mut Product, parent: u32, frames: &[Frame]) {
    for state in frames {
        let frame = out.words(parent, b"TICK", &[state.frame]);
        for entry in &state.events {
            for v in entry {
                out.bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        if !state.events.is_empty() {
            out.spans.add(out.bytes.len(), frame, b"EXEC");
        }
    }
}
fn replay(path: &str, warm: usize, steps: usize) -> io::Result<(Document, String)> {
    let raw = fs::read(path)?;
    let mut out = Product::default();
    let root = out.words(ROOT, b"PLAY", &[warm as u32, steps as u32, 2]);
    let mut baseline = run(&raw, Input::Idle, warm, steps)?;
    let baseline_tail = baseline.split_off(warm);
    let before = out.words(root, b"INIT", &[]);
    emit(&mut out, before, &baseline);
    let mut first = Some(baseline_tail);
    let mut results: Vec<Trace> = Vec::new();
    let mut ids = Vec::new();
    let mut branches = [0, 0];
    let mut entries = [0, 0];
    let mut unstable = 0;
    let mut drift = 0;
    let mut distinct_frames = std::collections::BTreeSet::new();
    for &input in CHOICES {
        let node = out.words(root, b"INPT", &input.describe());
        for trial in 0..2 {
            let tail = if let Some(tail) = first.take() {
                tail
            } else {
                let mut t = run(&raw, input, warm, steps)?;
                let tail = t.split_off(warm);
                if t != baseline {
                    drift += 1;
                    let before = out.words(node, b"INIT", &[]);
                    emit(&mut out, before, &t);
                }
                tail
            };
            let id = results.iter().position(|s| *s == tail).unwrap_or(results.len());
            if trial == 1 && Some(&id) != ids.last() {
                unstable += 1;
            }
            if id == results.len() {
                let state = out.words(node, b"PATH", &[id as u32]);
                emit(&mut out, state, &tail);
                distinct_frames.insert(tail.iter().map(|s| s.frame).collect::<Vec<_>>());
                results.push(tail);
            } else {
                out.words(node, b"JOIN", &[id as u32]);
            }
            ids.push(id);
        }
    }
    for e in baseline.iter().chain(results.iter().flatten()).flat_map(|s| &s.events) {
        match e[0] {
            1 => entries[0] += 1u64,
            2 => branches[0] += 1u64,
            3 => entries[1] += 1u64,
            _ => branches[1] += 1u64,
        }
    }
    let mut stats = format!(
        "{path}\tok\t{warm}\t{steps}\t{drift}\t{unstable}\t{}\t{}\t{}\t{}\t{}\t{}",
        results.len(),
        distinct_frames.len(),
        entries[0],
        branches[0],
        entries[1],
        branches[1]
    );
    for pair in ids.chunks_exact(2) {
        stats.push_str(&format!("\t{}/{}", pair[0], pair[1]));
    }
    let name = format!("views/live-{warm}/{path}.trace");
    Ok((out.save(&name, "observation", "playback")?.derived_from(path), stats))
}
fn main() -> io::Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    let warm: usize = args[2].parse().unwrap();
    let steps: usize = args[3].parse().unwrap();
    let dir = &args[4];
    fs::create_dir_all(dir)?;
    let list = fs::read_to_string(&args[1])?;
    let paths = list.lines().filter(|p| !p.is_empty()).collect::<Vec<_>>();
    let jobs = paths
        .par_iter()
        .map(|path| match catch_unwind(|| replay(path, warm, steps)) {
            Ok(Ok((d, stats))) => (Some(d), stats),
            Ok(Err(e)) => (None, format!("{path}\t{e}")),
            Err(_) => (None, format!("{path}\truntime-failure")),
        })
        .collect::<Vec<_>>();
    let mut log = io::BufWriter::new(fs::File::create(format!("{dir}/playback.tsv"))?);
    writeln!(
        log,
        "path\tstatus\twarm\tsteps\tprefix_changes\tunequal_repeats\tobservations\tframe_sequences\tavm1_entries\tavm1_ifs\tavm2_entries\tavm2_branches\tidle\tcenter\tlower\tleft\tright\tarrow_right\tspace\tarrow_up"
    )?;
    let mut docs = Vec::new();
    for (doc, line) in jobs {
        writeln!(log, "{line}")?;
        if let Some(d) = doc {
            docs.push(d);
        }
    }
    log.flush()?;
    manifest(dir, docs)
}
