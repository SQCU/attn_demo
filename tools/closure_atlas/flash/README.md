# Flash Atlas

Open `flash/Flash Atlas.app` inside the UHC action archive. The macOS app reads
`actions.tsv`, `actions.runs`, `clodtok-768.ccv` and the original ID tapes.
The live paths need neither the source pack nor an external player.

Select a movie and choose **Play**. Click its stage to send keyboard or pointer
input. **Unmute** enables audio. A movie's navigation request exposes a page
or link button. That opens a local destination panel, including the original
image, media or another playable movie where the collection has it.
**Record** starts a fresh execution. **Save** commits its observations and
leaves the stage running. **Replay** supplies saved inputs and then returns
control to the user. **Replay & record** followed by **Take over** saves the
replayed prefix and a new continuation when you choose **Save**.

## What is replayed

The port uses [Ruffle's self-hosted player](https://github.com/ruffle-rs/ruffle/blob/master/web/packages/selfhosted/README.md)
and the [Ruffle loading API](https://github.com/ruffle-rs/ruffle/blob/master/web/packages/core/src/public/config/load-options.ts).
The [collection's resource rules](https://github.com/GiovanH/unofficial-homestuck-collection/blob/main/src/resources.js)
inform local resolution of legacy host names. The app serves the UI and
allowlisted originals over an in-process WebKit scheme. Script access,
external navigation and remote resource loading are disabled. The page panel
reads the collection's own `mspa.json` from the original tapes. Its reads stay
outside the movie's load history.

The earlier static graphs describe possible edges. The old eight headless
probes sampled executions around a 24-step prefix. Neither sets a playback
horizon. Here an AVM instance keeps executing original SWF bytes for as long
as the user chooses. Graph rows and AVM traces never drive the stage.

Each recorded clock callback supplies one complete byte tree, with the
original SWF as the split parent. The source declares `CTRL` then `FRAM`,
optional `EXEC` and optional `LOAD`. The common ccctok and clodtok code
writes the tape. A saved session contains its own vocabulary, `actions.toml`,
`actions.tsv`, `actions.runs` and `session.u16`. The shared window reader sees
one document per callback. A replay walks those documents in arrival order.

* `CTRL` contains elapsed milliseconds, actual step count, viewport width,
  height and scale, Ruffle PlayerEvents and any indexed pointer crossings.
  Several inputs and zero or several steps can share a callback.
* `FRAM` records the observed root timeline number. `EXEC` stores five little-endian
  u32s per observation. Kinds 1 and 2 are AVM1 entry and If with movie ordinal
  and byte offsets. Kinds 3 through 6 are AVM2 entry, IfTrue, IfFalse and
  LookupSwitch with unit, method and verified opcode positions. Kind 7 binds
  a unit to a child movie. The final word is the entry extent, decision or
  switch target according to kind.
* `LOAD` records the local request path, bytes, IDs and query, child ordinals
  and URLs, and blocked navigation targets. The root has ordinal zero.
  Child ordinal tracking retains weak references. An unavailable request
  stays visible with zero bytes and IDs.

Fresh execution receives only the original assets, clock, viewport and
inputs. It computes frame numbers and decisions again. Capture and replay
wait for in-flight local loader work before the next clock release, removing
host timing races in the measured schedules. Ordinary play follows the
display scheduler. Ruffle's fixed locale supplies a reproducible clock seed.
Host time, persistent browser saves, unavailable network services and exact
Flash Player compatibility are outside this observation model.
[Ruffle documents its implementation status](https://ruffle.rs/compatibility).

## Build

The build used Apple Silicon, macOS deployment target 26, static zstd,
Rust 1.101, wasm-bindgen 0.2.127, Node 24 and a Java 21 runtime. Run the
Ruffle preparation once per clean disposable checkout. The app bundles the
modified runtime and upstream licenses. Media stays in the user's archive.
Set the shell variables `archive` and `work` to the absolute paths of the
action archive and a separate scratch directory before starting in the repo.

```sh
src="$PWD/tools/closure_atlas/flash"
export MACOSX_DEPLOYMENT_TARGET=26.0
export ZSTD_ROOT="$(brew --prefix zstd)"
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version 0.2.127
git clone --filter=blob:none --no-checkout https://github.com/ruffle-rs/ruffle.git "$work/ruffle"
(
  cd "$work/ruffle"
  git sparse-checkout init --cone
  git sparse-checkout set audio build_playerglobal build_tools core desktop export exporter flv frontend-utils macros render scanner swf tests/framework tests/fs-tests-runner tests/input-format tests/mocket tests/socket-format tools video web web_common wstr
  git checkout --detach dbc35ddbb30d7435cc85aa5f6bea50b1374b2975
  (cd web && npm ci --ignore-scripts --workspace=ruffle-core --workspace=ruffle-selfhosted)
  sh "$src/ruffle.sh"
)
sh "$src/ruffle.sh" --install "$work/ruffle/web/packages/selfhosted/dist" "$archive"
```

## Reproduce the observations

Here `archive` points at the UHC action archive and `work` is the local
scratch directory. A sweep accepts a half-open range of catalog ordinals.
These calls use the same app offscreen, with a message queue supplying
presentation callbacks on a worker without a display link. All steps and
input positions below are observation parameters. The interactive UI
supplies neither a duration nor a list of input choices.

```sh
exe="$archive/flash/Flash Atlas.app/Contents/MacOS/FlashAtlas"
"$exe" --root "$archive" sweep 0-471 54 41 click > "$work/sweep.log" 2>&1
node "$src/summarize.mjs" "$archive" "$work/sweep.log"
"$exe" --root "$archive" browser pack/storyfiles/hs2/03077/03077.swf 216 117 ArrowRight
"$exe" --root "$archive" browser pack/storyfiles/hs2/06379/06379.swf 195 116 click
"$exe" --root "$archive" browser pack/storyfiles/hs2/06379/06379.swf 2048 1875 click
"$exe" --root "$archive" follow pack/storyfiles/hs2/06394/06394.swf 96 64 click
"$exe" --root "$archive" trace "$session"
"$exe" --root "$archive" windows "$session"
```

Use a session directory name from `flash/comparison.tsv` for `session`.
`trace` recovers the actual controls, frames, AVM record counts and resource
references from the saved IDs. `windows` writes the native loader comparison.
The sweep first records idle execution, forks it with a center pointer move
and press at step 41 and release at 43, then re-executes both recordings.
A zero first difference means equal observed outputs for that intervention.
It says nothing about untried inputs, hidden state or pixel equality.

## Observed on m6v3

With the original-action tapes alone, all 471 archived SWFs ran. The 942
recorded runs contained 50,868 callbacks with 38,999 AVM entries and
840,045 decisions. Replaying those 942 runs in fresh players reproduced every
recorded control, root timeline number, ordered AVM observation and asset
record. Across all 8,325,388 next-ID pairs the shared loader agreed with
sequential replay on inputs, targets, scopes, masks, cuts and wire lengths.

Each idle and click pair differed in its controls at exactly two callbacks.
The first changed output was at step 41 for 68 files, 43 for one and 49
for one. The observed AVM record changed in those 70 files, the root frame
sequence in 47 and the resource or navigation record in nine. The other
401 had **no observed response** to this specific click.

Separate browser event dispatches exercised keyboard and pointer handlers.
A 2,048-callback run accepted a pointer press at callback 1,875, advanced
853 actual player steps and replayed exactly. A link from 06394 opened
page 008298 and decoded the linked 650 by 450 GIF locally.

Four requested paths lacked bytes. Sweetcred requested settings.xml and a
literal undefined path. Title 00476 requested MochiLC.swf and services.swf.
Their missing responses are recorded. No replacement bytes were supplied.

The private archive retains `comparison.tsv`, `total.tsv`, `windows.tsv`,
`missing.tsv`, the source logs and all individual sessions in `flash/`.
The metric is equality of these observations at the stated inputs, with no
claim about all reachable states, unobserved media, pixels or audio samples.
