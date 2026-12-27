#!/bin/sh
# Run in a disposable, clean Ruffle checkout. The built-in core and selfhosted
# workspaces need their npm dependencies and the matching wasm-bindgen CLI.
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
[ "$(git rev-parse HEAD)" = dbc35ddbb30d7435cc85aa5f6bea50b1374b2975 ]
git apply "$here/../homestuck_works/ruffle.patch" "$here/player.patch"
cat "$here/../homestuck_works/record.rs" "$here/capture.rs" > core/src/record.rs
cat "$here/clock.rs" >> web/src/lib.rs
perl -pi -e 's/if crate::record::is_source\((\w+\.entire_data\(\))\) \{ crate::record::event\((\d), 0,/if let Some(asset) = crate::record::asset($1) { crate::record::event($2, asset,/' core/src/avm1/activation.rs
perl -pi -e 's/record::next_unit/record::unit/' core/src/avm2/script.rs
# Only TextControlCode already derives Deserialize in this revision.
perl -pi -e '
s/^pub (enum|struct) (PlayerEvent|MouseWheelDelta|ImeEvent|MouseButton|GamepadButton|KeyDescriptor|PhysicalKey|LogicalKey|NamedKey|KeyLocation) \{/#\[derive(serde::Serialize, serde::Deserialize)\]\npub $1 $2 {/;
s/^pub enum TextControlCode \{/#\[derive(serde::Serialize)\]\npub enum TextControlCode {/;
' core/src/events.rs
cd web
export CARGO_FEATURES=lzma CARGO_FLAGS='--no-default-features --features canvas,webgl,console_error_panic_hook'
npm run build --workspace=ruffle-core
npm run build --workspace=ruffle-selfhosted
