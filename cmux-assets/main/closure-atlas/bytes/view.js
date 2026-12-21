"use strict";

// All measurements come from the saved receiver traces. This page only selects observations.
const byId = id => document.getElementById(id);
const fmt = n => Number(n).toLocaleString("en-US");
const readTable = key => {
  const [columns, ...rows] = receipts[key].trim().split("\n").map(line => line.split("\t"));
  return rows.map(row => Object.fromEntries(columns.map((k, i) => [k, row[i]])));
};
const scenes = readTable("scenes");
const records = readTable("records");
const cuts = readTable("cuts");
const matches = readTable("matches");
const costs = readTable("costs");
const tracks = readTable("tracks");
const steps = readTable("steps");
function element(tag, label, css) {
  const node = document.createElement(tag);
  if (label !== undefined) node.textContent = label;
  if (css) node.className = css;
  return node;
}
function toggle(id, change) {
  const buttons = byId(id).querySelectorAll("button");
  for (const button of buttons) {
    button.onclick = () => {
      for (const b of buttons) b.setAttribute("aria-pressed", b === button);
      change(button.dataset);
    };
  }
}
function table(id, columns, rows) {
  const t = byId(id);
  t.replaceChildren();
  const header = t.createTHead().insertRow();
  for (const label of columns) header.append(element("th", label));
  const body = t.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    for (const part of row) line.insertCell().append(part);
  }
}

const stopInput = byId("stop");
const phaseNames = ["Header support", "Header values", "Body support", "Body values"];
function showMeter(file) {
  const record = records.find(r => r.name === file);
  const hex = receipts[file].match(/../g);
  const bounds = [0, record.metaSupportEnd, record.metadataEnd, record.supportEnd, record.bytes].map(Number);
  const [, , header, , end] = bounds;
  const tape = byId("tape");
  const phases = byId("phases");
  const wasFull = stopInput.value === stopInput.max;
  stopInput.max = end;
  if (wasFull) stopInput.value = end;
  tape.replaceChildren();
  phases.replaceChildren();
  byId("download").href = "records/" + file + ".cl";
  const bytes = hex.map((byte, i) => {
    if (i % 16 === 0) tape.append(element("small", String(i).padStart(3, "0")));
    const phase = bounds.findIndex(v => v > i) - 1;
    const cell = element("span", byte.toUpperCase(), "p" + phase);
    cell.title = "Offset " + i + " · " + phaseNames[phase];
    tape.append(cell);
    return cell;
  });
  const buttons = phaseNames.map((label, i) => {
    const b = element("button", label, "p" + i);
    b.append(element("span", (bounds[i+1] - bounds[i]) + " bytes"));
    b.onclick = () => {
      stopInput.value = bounds[i+1];
      reveal();
    };
    phases.append(b);
    return b;
  });
  const trace = steps.filter(row => row.file === file);
  function reveal() {
    const at = Number(stopInput.value);
    const observed = trace[at];
    byId("recent").textContent = observed.suffix.toUpperCase() || "—";
    const {scope, operation, owner, anchor, digit} = observed;
    const context = [];
    if (owner !== "-") context.push((scope === "value" || scope === "sites" ? "section " : "field ") + owner);
    if (anchor !== "-") context.push((scope === "value" ? "site " : "offset ") + fmt(anchor));
    if (Number(digit) > 0) context.push("digit " + (Number(digit) + 1));
    byId("question").textContent = scope === "end" ? "End of record" :
      ["Next byte", scope + " / " + operation, ...context].join("  ·  ");
    byId("offset").textContent = at + " / " + end + " B";
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", at === bounds[i+1]));
    bytes.forEach((b, i) => {
      b.classList.toggle("pending", i >= at);
      b.classList.toggle("edge", at === i + 1);
    });
    const slots = byId("slots");
    slots.replaceChildren();
    const state = byId("state");
    const note = byId("meaning");
    if (observed.headerSupport === "0") {
      state.textContent = at === 0 ? "Waiting for a publication" : "Header placement is incomplete";
      note.textContent = "The field count and runs locate edits against the inherited header.";
    } else if (observed.header === "0") {
      state.textContent = "Header edits located";
      note.textContent = "The large indexed field changes at 3 and 999,999,999. Its contents and the chart become available at byte count " + header + ".";
    } else if (observed.bodySupport === "0") {
      state.textContent = "Declaration complete";
      note.textContent = "Metadata reads +43 and −7. The body declares a billion possible readings. Wait for the occupied ranges.";
    } else {
      const measurements = observed.committed === "-" ? [] : observed.committed.split(" ");
      const incomplete = observed.partialInteger === "1";
      const sealed = observed.sealed === "1";
      const count = measurements.length;
      state.textContent = sealed ? "All four readings committed" :
        (incomplete ? "First value still incomplete" :
        "Four sites known · " + count + (count === 1 ? " value" : " values") + " committed");
      observed.sites.split(" ").forEach((site, i) => {
        const cell = element("div", "site " + site);
        const value = i < count ? Number(measurements[i]).toLocaleString("en-US", {signDisplay:"always"}).replace("-", "−") : "…";
        cell.append(element("b", value, i < count ? "known" : ""));
        slots.append(cell);
      });
      note.textContent = sealed ? "No bytes were sent for any other reading." :
        (incomplete ? "The three-byte rank FE A5 1D needs its last byte before it identifies +240,000." :
        "The two runs cover [0, 2) and [5, 7). Each ellipsis marks an occupied site awaiting a value.");
    }
  }
  stopInput.oninput = reveal;
  reveal();
}
toggle("sample", ({file}) => showMeter(file));
showMeter("meter");

let mode = "film";
let edited = false;
const scenePicker = byId("scene");
const level = byId("level");
const video = byId("video");
const picture = byId("picture");
const edit = byId("edit");
for (const s of scenes) scenePicker.add(new Option(s.scene + " · " + s.title, s.scene));

function showLocality(scene, comparisons) {
  const [whole, stages] = comparisons;
  byId("comparison").textContent = scene.title + " · " + (mode === "film" ? "film" : "JPEG") +
    ". Keep fine detail around the " + scene.subject.toLowerCase() +
    " and reduce it elsewhere. Compare that edit to the complete source.";
  table("matches", ["Schedule", "Exact prefix (B)", "In blocks of 16 (B)", "Shared sites", "Enclosure hits", "Serial hits"],
    comparisons.map(row => [row.mode === "whole" ? "Whole" : "By level", ...[
      row.prefix, row.block16, row.common, row.last, row.serial3
    ].map(fmt)]));
  byId("conclusion").textContent = "Publishing levels kept " + fmt(stages.prefixSites) +
    " complete values in the identical prefix, versus " + fmt(whole.prefixSites) +
    " for one publication. " + fmt(stages.common - stages.serial3) +
    " shared sites kept their spelling but changed their three-byte window in the level stream.";
  byId("keyExamples").href = scene.scene + "/key-examples.tsv";
}
function showCosts(scene, cost) {
  byId("accounting").textContent = scene.title + " · complete " + (mode === "film" ? "film" : "JPEG") +
    " in one publication, before any local edits. " + fmt(cost.occupied) +
    " occupied sites have " + fmt(cost.runs) + " maximal runs across " +
    fmt(cost.extent) + " possible sites.";
  table("costs", ["Header support", "Header XOR", "Body support", "Body values", "Record (B)"],
    [[cost.headerSupport, cost.headerValues, cost.bodySupport, cost.values, cost.record].map(fmt)]);
  byId("oldCost").textContent = "With the same source and " + fmt(cost.priorOccupied) +
    " occupied sites, the archived joint spelling used " + fmt(cost.priorBytes) +
    " bytes. Each figure excludes any separate stream close.";
  byId("population").href = scene.scene + "/populations.tsv";
  byId("fieldHash").href = scene.scene + "/sources.tsv";
  const t = tracks.find(row => row.scene === scene.scene);
  byId("container").textContent = scene.title + " · AVFoundation supplied " + t.video +
    " video and " + t.audio + " audio sample ranges. The original file occupies " +
    fmt(t.source) + " bytes. The standalone record occupies " + fmt(t.encoded) +
    " bytes. The source and inverse hashes " + (t.exact === "True" ? "match." : "differ.");
  byId("original").href = "../" + scene.scene + "/input.mp4";
  byId("sampleGraph").href = scene.scene + "/track/spans.tsv";
  byId("sampleWire").href = scene.scene + "/track/input.cl";
  byId("trackHash").href = scene.scene + "/track/replay.txt";
}
function showMedia() {
  const scene = scenes.find(s => s.scene === scenePicker.value);
  const pick = row => row.scene === scene.scene && row.source === mode;
  const levels = cuts.filter(pick);
  const comparisons = matches.filter(pick);
  const film = mode === "film";
  const path = scene.scene + "/" + mode + "/";
  level.max = levels.length - 1;
  const point = levels[Number(level.value)];
  const source = path + (film ?
    (edited ? "a" : (level.value === level.max ? "full" : "cut" + level.value)) + ".mp4" :
    (edited ? "a" : ["dc", "two", "four", "full"][level.value]) + ".jpg");
  const playing = !video.paused;
  picture.hidden = film;
  video.hidden = !film;
  if (film) {
    if (video.getAttribute("src") !== source) {
      const previous = video.currentTime || 0;
      video.src = source;
      video.onloadedmetadata = () => {
        if (previous > 0) video.currentTime = Math.min(video.duration, previous);
        if (playing) video.play().catch(() => {});
      };
    }
  } else {
    video.pause();
    picture.src = source;
  }
  byId("media").href = source;
  byId("capture").href = path + "records.tsv";
  byId("hashes").href = path + (film ? "prefixes.txt" : "jpeg.txt");
  byId("downloadCut").href = path + (film ? "level-0.cl" : "full-levels.cl");
  byId("downloadCut").textContent = film ? "First level ↓" : "Level stream ↓";
  byId("playerNote").textContent = film ?
    "512 × 320 RGB · 144 instants at 50 Hz · 48 kHz stereo. MP4 files are playback copies. Inverse comparisons use RGB and PCM before playback encoding." :
    "JPEG levels admit DC, 2 × 2, 4 × 4 and full 8 × 8 coefficient regions. Each view is rendered from the selected coefficients.";
  byId("levelName").textContent = edited ? scene.subject : "Level " + level.value + " of " + level.max;
  edit.textContent = edited ? "Return to level" : "View local edit";
  edit.setAttribute("aria-pressed", edited);
  level.disabled = edited;
  byId("siteCaption").textContent = edited ? "Sites in common" : "Occupied sites";
  byId("sites").textContent = fmt(edited ? comparisons[0].common : point.sites);
  const sizes = byId("sizes");
  sizes.replaceChildren();
  const amounts = edited ? comparisons.map(r => Number(r.edited) - 1) : [Number(point.whole), Number(point.levels)];
  amounts.forEach((amount, i) => {
    const item = element("div", undefined, "amount");
    const row = element("div", i === 0 ? "Whole" : "By level", "line");
    row.append(element("b", fmt(amount) + " B"));
    const bar = element("div", undefined, "track");
    const fill = element("div");
    fill.style.width = (100 * amount / Math.max(...amounts)) + "%";
    bar.append(fill);
    item.append(row, bar);
    sizes.append(item);
  });
  byId("explain").textContent = edited ?
    "The edit is shown at its full extent. Sizes exclude the stream close byte." :
    "Both cuts include " + fmt(point.values) + " B of values. Header and support cost " +
    fmt(point.wholeOverhead) + " B whole or " + fmt(point.levelOverhead) + " B by level. The stream close is excluded.";
  showLocality(scene, comparisons);
  showCosts(scene, costs.find(pick));
}
scenePicker.onchange = showMedia;
level.oninput = showMedia;
edit.onclick = () => {
  edited = !edited;
  showMedia();
};
toggle("mode", choice => {
  if (mode !== choice.mode) {
    mode = choice.mode;
    level.max = mode === "film" ? 10 : 3;
    level.value = mode === "film" ? 6 : 2;
    showMedia();
  }
});
showMedia();

const paths = {score: "llvm", commands: "llvm", history: "llvm", text: "short",
               image: "short", photo: "short", sound: "short", video: "short"};
table("ledger", ["Record", "Header runs¹", "Header XOR", "Body runs", "Values", "Alone (B)", "In stream (B)"],
  records.map(row => {
    const a = element("a", row.name === "0" ? "CHP1" : row.name);
    a.href = row.name === "0" ? "parameters/0.wire" : (paths[row.name] || "records") + "/" + row.name + ".cl";
    a.download = "";
    a.title = row.kind + " · " + fmt(row.roots) + " roots · " + fmt(row.sites) + " sites";
    return [a, ...[row.metaSupportEnd, row.metadataEnd - row.metaSupportEnd, row.supportEnd - row.metadataEnd,
      row.valueBytes, row.bytes, row.streamBytes].map(fmt)];
  }));
const durations = scenes.map(s => Number(s.seconds));
byId("duration").textContent = Math.min(...durations).toFixed(2) + " to " + Math.max(...durations).toFixed(2) + " seconds";
