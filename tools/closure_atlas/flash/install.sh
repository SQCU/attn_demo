#!/bin/sh
# install.sh path/to/ruffle/web/packages/selfhosted/dist path/to/tape-root
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
repo=$(CDPATH='' cd "$src/../../.." && pwd)
www=$1
app="$2/flash/Flash Atlas.app"
out="$app/Contents"
mkdir -p "$out/MacOS" "$out/Resources"
if [ -z "${ZSTD_ROOT:-}" ]; then ZSTD_ROOT=$(brew --prefix zstd); fi
clang++ -std=c++20 -O3 -pthread -fobjc-arc -I"$repo/src/data" -I"$src/.." \
    -I"$ZSTD_ROOT/include" "$src/player.mm" "$ZSTD_ROOT/lib/libzstd.a" \
    -framework AppKit -framework WebKit -o "$out/MacOS/FlashAtlas"
cat > "$out/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>FlashAtlas</string>
<key>CFBundleName</key><string>Flash Atlas</string>
<key>CFBundleIdentifier</key><string>org.attn-demo.flash-atlas</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
find "$out/Resources" -name 'ruffle_web_bg.*.wasm' -type f -delete
cp "$src/index.html" "$src/stage.js" "$src/style.css" "$www/ruffle.js" \
    "$www"/ruffle_web_bg.*.wasm "$www/LICENSE_MIT" "$www/LICENSE_APACHE" "$out/Resources/"
codesign -s - --force "$app"
