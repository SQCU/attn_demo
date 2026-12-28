#!/bin/sh
# Unified Homestuck Closure Atlas driver.
# Usage:
#   sh tools/closure_atlas/homestuck.sh works PACK RUN_DIR [mode]
#   sh tools/closure_atlas/homestuck.sh measure [--works] PACK RUN_DIR
#   sh tools/closure_atlas/homestuck.sh reference-fields OUT LEDGER...
#   sh tools/closure_atlas/homestuck.sh report [--text-view DIR | RUN_DIR]
set -eu
export LC_ALL=C

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
DEFAULT_BOOK=$REPO_ROOT/cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/clodtok-768.ccv

native_flags() {
    if [ -n "${AV_PREFIX:-}" ]; then
        av="-I$AV_PREFIX/include -L$AV_PREFIX/lib -lavformat -lavcodec -lswresample -lavutil -lz -lm -liconv"
        if [ "$(uname)" = Darwin ]; then
            av="$av -framework CoreFoundation -framework CoreVideo -framework CoreMedia -framework VideoToolbox -framework Security"
        fi
    else
        av=$(pkg-config --cflags --libs libavformat libavcodec libavutil)
    fi
    if [ -n "${ZSTD_ROOT:-}" ]; then
        zstd="-I$ZSTD_ROOT/include $ZSTD_ROOT/lib/libzstd.a"
    else
        zstd=$(pkg-config --cflags --libs libzstd)
    fi
}

inline_tsv_tables() {
    template=$1
    dir=$2
    marker=$3
    require_existing=$4
    shift 4
    {
        sed "/^$marker$/,\$d" "$template"
        for table in "$@"; do
            if [ "$require_existing" = "all" ] || [ -f "$dir/$table.tsv" ]; then
                printf '<script id="data-%s" type="text/plain">\n' "$table"
                sed 's/</\\u003c/g' "$dir/$table.tsv"
                printf '</script>\n'
            fi
        done
        if [ "$marker" = '<script>' ]; then
            sed -n '/^<script>$/,$p' "$template"
        else
            printf '</body>\n</html>\n'
        fi
    } > "$dir/index.html"
}

cmd_report() {
    # Render committed archive measurements. Copy only numeric ledgers and
    # source-relative names. The index, media, actions and dictionary stay local.
    if [ "${1:-}" = "--text-view" ]; then
        dir=$(cd "$2" && pwd)
        inline_tsv_tables "$SCRIPT_DIR/homestuck_view.html.in" "$dir" '<\/body>' all \
            text markers reference agreement unicode unicode-tiling views engram cue spellings digit-cost
        exit 0
    fi
    cd "$1"
    p=public
    mkdir -p "$p"
    f=private/fields/motion.tsv
    # Normalize scheduling order in the ledger independently of action order.
    { head -1 "$f"; tail -n +2 "$f" | sort; } > "$p/fields.tsv"
    awk -F '\t' '
      function add(g, i) {
         n[g]++
         if ($2!="ok") {failed[g]++; return}
         for(i=5; i<columns; i++) sum[g,i]+=$i
         if ($31>peak[g]) peak[g]=$31
         if ($42>err[g]) err[g]=$42
         uneven[g]+=($35!=$12)
         different[g]+=($22>0)
         mismatches[g]+=($39+$40+$41!=$17)
         if ($5==2) two[g]+=($11!=$9)
      }
      function show(g, i) {
         if (!n[g]) return
         printf "%s\t%.0f\t%.0f",g,n[g],failed[g]
         for(i=5;i<=41;i++) printf "\t%.0f",(i==31?peak[g]:sum[g,i])
         printf "\t%.12g",err[g]
         for(i=43;i<columns;i++) printf "\t%.0f",sum[g,i]
         printf "\t%.0f\t%.0f\t%.0f\t%.0f\n",uneven[g],different[g],mismatches[g],two[g]
      }
      NR==1 {
         printf "group\tfiles\tfailed"
         columns=NF
         for(i=5;i<columns;i++) printf "\t%s",$i
         print "\tmissing_cuts\twrong_movies\trole_count_errors\ttwo_display_motion_count_errors"
         next
      }
      {
         add("all")
         if ($5==1) {add("still");next}
         add("animated")
         if ($5<=5) {add("short");add($5 " displays")}
         else add("long")
      }
      END {show("all");show("still");show("animated");show("short");show("long")
           for (j=2;j<=5;j++) show(j " displays")}
    ' "$p/fields.tsv" > "$p/field-summary.tsv"
    # Optional paired comparison. The old run ended before the archive was
    # exhausted. Never use unpaired rows as the denominator of a speedup.
    if [ -n "${EARLIER_FIELDS:-}" ]; then
      awk -F '\t' 'BEGIN{OFS="\t";print "path","frames","earlier_motion","motion","earlier_wire","wire","earlier_ids","ids"}
        FNR==1{next}
        $2!="ok"{next}
        FILENAME!=ARGV[ARGC-1]{m[$1]=$11;w[$1]=$14;i[$1]=$17;next}
        $1 in w {print $1,$5,m[$1],$11,w[$1],$14,i[$1],$17}' "$EARLIER_FIELDS"/*.tsv "$p/fields.tsv" > "$p/pairs.tsv"
      awk -F '\t' 'NR==1{print "files\tearlier_motion\tmotion\tearlier_wire\twire\tearlier_ids\tids\tsmaller_wire\tfewer_ids";next}
        {for(i=3;i<=8;i++)s[i]+=$i; w+=($5>$6);t+=($7>$8)} END{printf "%d",NR-1;for(i=3;i<=8;i++)printf "\t%.0f",s[i];printf "\t%d\t%d\n",w,t}' "$p/pairs.tsv" > "$p/paired.tsv"
    fi
    awk 'NR==1||FNR>1' stats/*/assets.tsv >"$p/assets.tsv"
    awk 'NR==1 {print "collection\t" $0} FNR>1{split(FILENAME,parts,"/");print parts[2] "\t" $0}' stats/*/asset-frequency.tsv >"$p/frequency.tsv"
    if [ -f stats/windows.tsv ]; then cp stats/windows.tsv "$p/"; fi
    cp stats/replay.tsv index/flash/swf.tsv index/flash/unresolved.tsv index/live/playback.tsv "$p/"
    awk -F '\t' 'NR==1{next}
      {split($1,m,"-");a[m[1]]++;a["all"]++
       for(i=2;i<=7;i++) {n[m[1],i]+=$i;n["all",i]+=$i}}
      END{print "source\tshards\trows\tbytes\tbare_exact\tccc_exact\tbare_retile\tccc_retile"
          split("all originals live flash packets music",g," ")
          for(j=1;j<=6;j++){printf "%s\t%d",g[j],a[g[j]];for(i=2;i<=7;i++)printf "\t%.0f",n[g[j],i];print ""}}' "$p/replay.tsv" > "$p/roundtrip.tsv"
    awk -F '\t' 'BEGIN{OFS="\t";print "group","measure","value"}
      FNR==1{next}
      FILENAME==ARGV[1] {tracks++;band+=($2!="");recordings+=($5>0);next}
      FILENAME==ARGV[2] {p[$1]=1;m[$2]=1;credit[$1,$2]=1;links++;local+=$4;next}
      FILENAME==ARGV[3] {if($11>0) embedded++;sound+=$11;next}
      {traces++;if($7>1) branches++;if($8>1) frame++;bad+=$6;prefix+=$5}
      END{print "catalog","tracks",tracks;print "catalog","bandcamp_ids",band
          print "catalog","supplied_recordings",recordings+0
          print "catalog","pages",length(p);print "catalog","credited_tracks",length(m)
          print "catalog","page_tracks",length(credit);print "catalog","links",links
          print "catalog","links_with_local_asset",local;print "flash","embedded",embedded
          printf "flash\tsound_bytes\t%.0f\n",sound
          print "live","players",traces;print "live","distinct_for_input",branches
          print "live","distinct_frame_sequences",frame;print "live","repeat_mismatches",bad
          print "live","pre_input_mismatches",prefix
      }' index/music/tracks.tsv index/music/credits.tsv index/flash/swf.tsv index/live/playback.tsv > "$p/relations.tsv"
    if [ -f reference/reference.tsv ]; then
        cp reference/reference.tsv reference/cuts.tsv "$p/"
        awk -F '\t' 'NR==1{print "clips\tframes\tgif\tccc\tids\tljpeg\tx264rgb\tljpeg_exact\tx264_exact\tsmaller_than_ljpeg\tsmaller_than_x264";next}
        {for (i=4;i<=9;i++)s[i]+=$i; s[9]+=$10;a+=$11;b+=$12; j+=($6<$8);x+=($6<$9+$10)}
        END{printf "%d",NR-1;for(i=4;i<=9;i++)printf "\t%.0f",s[i];printf "\t%d\t%d\t%d\t%d\n",a,b,j,x}' "$p/reference.tsv" >"$p/codec-summary.tsv"
    fi
    if [ -s "$p/cuts.tsv" ]; then
        inline_tsv_tables "$SCRIPT_DIR/homestuck_media_view.html.in" "$p" '<script>' existing \
            field-summary paired roundtrip reference codec-summary cuts relations windows
    fi
}

cmd_reference_fields() {
    # Offline reference encoders. Production ccctok never shells out.
    # Run in the private collection root. Input ledgers are per-worker
    # motion.tsv files. Selection uses the GIF descriptor geometry only.
    ff=${FFMPEG:-ffmpeg}
    motion=${MOTION:-private/hsmotion}
    vocab=${BOOK:-private/clodtok-768.ccv}
    out=$1
    shift
    mkdir -p "$out"
    tab=$(printf '\t')
    awk -F "$tab" '
      FNR>1 && $2=="ok" && $5>1 {
        group=$5<=5?$5:($5<=10?6:($5<=30?11:31))
        printf "%d\t%.17g\t%s\n",group,$25/($3*$4*$5),substr($1,6)
      }' "$@" | sort -t "$tab" -k1,1n -k2,2g -k3,3 > "$out/coverage.tsv"
    awk -F "$tab" '{
      rank[$1,count[$1]++]=$3
    } END{
      for (g in count) for (p=1;p<=9;p+=4) print rank[g,int((count[g]-1)*p/10)]
      print "advimgs/ps/autoparry.gif"
      print "advimgs/ps/brutalaffront.gif"
    }' "$out/coverage.tsv" | sort -u > "$out/examples.lst"
    "$motion" encode "$vocab" "$out/examples.lst" index/originals/gif.tsv "$out" 4 direct
    printf 'path\twidth\theight\tframes\tgif\tccc\tids\tljpeg\tx264rgb\talpha\tljpeg_exact\tx264_exact\n' > "$out/reference.tsv"
    printf 'path\tstage\twire\tids\timage_terms\tmotion_terms\tbgra_sse\twrong_channels\tvalues\n' > "$out/cuts.tsv"
    "$ff" -version > "$out/ffmpeg.txt"
    work=$(mktemp -d "$out/scratch.XXXXXXXX")
    trap 'rm -rf "$work"' EXIT
    # Force one output per original display. Hold times and loop data belong
    # to the common side information for these reference elementary streams.
    : > "$work/metrics.tsv"
    while IFS="$tab" read -r file status w h n rest; do
      if [ "$file" = path ]; then continue; fi
      if [ "$status" != ok ]; then echo "$file failed field replay" >&2; exit 1; fi
      tape="$out/$file.u16.zst"
      "$motion" replay "$vocab" "$tape" full > "$work/in"
      "$motion" cuts "$vocab" "$tape" "$work/in" "$file" >> "$out/cuts.tsv"
      encode() {
        "$ff" -loglevel error -nostdin -y -f rawvideo -pix_fmt bgra -s "${w}x$h" -r 25 -i "$work/in" \
            -an -fps_mode passthrough -threads 1 "$@"
      }
      decode() { "$ff" -loglevel error -nostdin -y -threads 1 -f "$1" -i "$2" -fps_mode passthrough -pix_fmt "$3" -f rawvideo "$4"; }
      size() { wc -c < "$1" | tr -d ' '; }
      encode -c:v libx264rgb -pix_fmt bgr24 -preset medium -qp 0 -f h264 "$work/rgb"
      decode h264 "$work/rgb" bgra "$work/rgb.bgra"
      alpha=0
      channels=bgr24
      if cmp -s "$work/in" "$work/rgb.bgra"; then
        xx=1
      else
        channels=bgra
        encode -vf alphaextract -pix_fmt gray -c:v libx264 -preset medium -qp 0 -f h264 "$work/alpha"
        alpha=$(size "$work/alpha")
        "$ff" -loglevel error -nostdin -y -threads 1 -f h264 -i "$work/rgb" -threads 1 -f h264 -i "$work/alpha" \
          -filter_complex '[0:v]format=bgra[c];[1:v]format=gray[a];[c][a]alphamerge' \
          -fps_mode passthrough -pix_fmt bgra -f rawvideo "$work/bgra"
        if cmp -s "$work/in" "$work/bgra"; then xx=1;else xx=0;fi
      fi
      encode -c:v ljpeg -pix_fmt "$channels" -f image2pipe "$work/ljpg"
      decode mjpeg "$work/ljpg" bgra "$work/ljpg.bgra"
      if cmp -s "$work/in" "$work/ljpg.bgra"; then lx=1;else lx=0;fi
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$file" "$(size "$work/ljpg")" "$(size "$work/rgb")" "$alpha" "$lx" "$xx" >> "$work/metrics.tsv"
    done < "$out/motion.tsv"
    awk -F "$tab" 'BEGIN{OFS="\t"}
      NR==FNR { j[$1]=$2; x[$1]=$3; a[$1]=$4; je[$1]=$5; xe[$1]=$6; next }
      $1 in j { print $1,$3,$4,$5,$24,$14,$17,j[$1],x[$1],a[$1],je[$1],xe[$1] }
    ' "$work/metrics.tsv" "$out/motion.tsv" >> "$out/reference.tsv"
}

cmd_measure() {
    # Run on an Apple Silicon worker from the committed checkout. No downloads.
    # The public TSV directory is the only output intended for the repository.
    umask 077
    if [ "${1:-}" = "--works" ]; then
        shift
        cmd_works "$@"
        return
    fi
    pack=$(cd "$1" && pwd)
    mkdir -p "$2"
    out=$(cd "$2" && pwd)
    cd "$REPO_ROOT"
    py=${PY:-python3}
    native=$out/native
    stats=$out/public
    private=$out/private
    index=$out/index
    ref=$out/reference
    books=$(dirname "$DEFAULT_BOOK")
    mkdir -p "$native" "$stats" "$private" "$index" "$ref"
    export PYTHONPATH="$REPO_ROOT:$native:${PYTHONPATH:-}"
    cxx=${CXX:-clang++}
    include=$("$py" -c 'import sysconfig;print(sysconfig.get_path("include"))')
    bind=$("$py" -c 'import importlib.util as u,pathlib;print(pathlib.Path((u.find_spec("pybind11") or u.find_spec("torch")).origin).parent/"include")')
    suffix=$("$py" -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')
    sh "$REPO_ROOT/src/data/build_tile_device.sh" "$native/tile"
    build_native() {
      tool=$1
      shift
      "$cxx" -std=c++20 -O3 -mcpu=native -pthread -Isrc/data "$SCRIPT_DIR/homestuck_$tool.cc" "$@" "@$native/tile/tile_device.rsp" -o "$native/$tool"
    }
    native_flags
    swiftc -O "$SCRIPT_DIR/homestuck_index.swift" -o "$native/index" & pid_idx=$!
    build_native text & pid_txt=$!
    build_native replay $zstd & pid_rep=$!
    (
      build_native reference -fPIC -fvisibility=hidden -bundle -undefined dynamic_lookup -I"$include" -I"$bind"
      mv "$native/reference" "$native/_hs_reference$suffix"
    ) & pid_ref=$!
    build_native media $av & pid_med=$!
    wait "$pid_idx"
    wait "$pid_txt"
    wait "$pid_rep"
    wait "$pid_ref"
    wait "$pid_med"
    "$native/index" "$pack" "$index"
    for group in views unicode unicode-blocks unicode-locations cue markup colors entities spellings digits digit-cost; do
      cp "$index/$group.tsv" "$stats/"
    done
    cp "$DEFAULT_BOOK" "$private/"
    # Only Land's external reference implementation needs CPython. It is outside
    # the native tokenization and held-out fitting paths.
    for mode in vocabulary markup record reading game damara; do
      for family in 3.0 4.7; do echo "$family $mode"; done
    done | xargs -P 6 -n 2 "$py" -c 'import _hs_reference,sys;_hs_reference.run(sys.argv[3],sys.argv[4],sys.argv[1],sys.argv[2])' "$index" "$ref"
    awk 'FNR==1 && NR!=1{next}{print}' "$ref"/ctok-*.tsv >"$stats/reference.tsv"
    {
      printf 'book\tview\tfields\tnormalized_fields\tframe_cost_per_field\tcontent_ids\n'
      cat "$ref"/*.frame
    } >"$stats/frames.tsv"
    "$native/text" "$index" "$ref" "$books" "$private/text" "$stats"
    "$native/media" "$pack" "$index" "$private/clodtok-768.ccv" "$private/media" "$stats"
    "$native/replay" "$private" compare "$pack" "$index" "$stats/replay.tsv"
    (cmd_report --text-view "$stats")
}

cmd_works() {
    # Native collection run. Paths name local data, tools and an isolated
    # working directory. All generated payloads stay outside the repository.
    umask 077
    pack=$(cd "$1" && pwd -P)
    mkdir -p "$2"
    run=$(cd "$2" && pwd -P)
    mode=${3:-all}
    export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-6}
    cd "$run"
    if [ ! -e pack ]; then ln -s "$pack" pack; fi
    if [ "$(cd pack && pwd -P)" != "$pack" ]; then
        echo "The run directory already points at another archive" >&2
        exit 1
    fi
    mkdir -p bin index stats views private/media
    case "$mode" in
        all|build|viewer|build_fields) sh "$REPO_ROOT/src/data/build_tile_device.sh" "$run/build/tile" ;;
    esac
    native_build() {
        name=$1
        shift
        case "$name" in
            field_*) source=$name; target=$name ;;
            *) source=homestuck_$name; target=hs$name ;;
        esac
        set -- "$@" "@$run/build/tile/tile_device.rsp"
        "${CXX:-c++}" -std=c++20 -O3 -mcpu="${CCC_CPU:-native}" -pthread -I"$REPO_ROOT/src/data" \
          "$SCRIPT_DIR/$source.cc" "$@" -o "$run/bin/$target"
    }
    build_fields() {
        native_flags
        native_build field_throughput $av $zstd & rate_pid=$!
        native_build field_traffic $av $zstd & traffic_pid=$!
        native_build motion $av $zstd & motion_pid=$!
        wait "$rate_pid"
        wait "$traffic_pid"
        wait "$motion_pid"
    }
    build() {
        cp "$DEFAULT_BOOK" "$(dirname "$DEFAULT_BOOK")/mingram-768.ccv" private/
        for name in fields actions spectral; do cp "$SCRIPT_DIR/homestuck_works/$name.toml" private/; done
        cp "$SCRIPT_DIR/homestuck_works/live-fields.toml" .
        native_flags
        native_build media $av & media_pid=$!
        native_build replay $zstd & replay_pid=$!
        native_build motion $av $zstd & motion_pid=$!
        # Patch a private source copy. A sparse Ruffle checkout works too.
        ref=${RUFFLE_SRC:?Point RUFFLE_SRC at the local Ruffle checkout}
        sh "$SCRIPT_DIR/flash/ruffle.sh" --verify-pin "$ref"
        stage=$run/build/collection
        mkdir -p "$stage/engine"
        cp "$SCRIPT_DIR"/homestuck_works/*.rs "$SCRIPT_DIR"/homestuck_works/Cargo.* "$stage/"
        rsync -a --exclude .git --exclude target "$ref/" "$stage/engine/"
        git -C "$ref" archive HEAD core/src/avm1/activation.rs core/src/avm2/activation.rs core/src/avm2/script.rs core/src/lib.rs | tar -xf - -C "$stage/engine"
        sh "$SCRIPT_DIR/flash/ruffle.sh" --apply-record-patch "$stage/engine" "$SCRIPT_DIR/homestuck_works"
        cp "$stage/record.rs" "$stage/engine/core/src/record.rs"
        export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$run/build/target"}
        cargo build --manifest-path "$stage/Cargo.toml" --release --locked --features ruffle_core --bins
        cp "$CARGO_TARGET_DIR/release/hsindex" "$CARGO_TARGET_DIR/release/hsobserve" bin/
        wait "$media_pid"
        wait "$replay_pid"
        wait "$motion_pid"
        cp bin/hsreplay bin/hsmotion private/
    }
    declare_sources() {
        bin/hsindex originals index/originals
        bin/hsindex flash index/flash
        if [ -n "${OWNED_TRACKS:-}" ]; then
            bin/hsindex music index/music "$OWNED_TRACKS"
        else
            bin/hsindex music index/music
        fi
        awk -F '\t' '$2=="swf" {print $1}' index/originals/sources.tsv > index/live.lst
        awk -F '\t' '$2=="gif-still"||$2=="gif-animated" {print substr($1,6)}' \
          index/originals/sources.tsv >index/fields.lst
        mkdir -p index/live
        # These parameters define a finite observation, never a file cut.
        set -- bin/hsobserve index/live.lst "${WARM:-24}" "${STEPS:-8}" index/live
        if [ -x /usr/bin/sandbox-exec ]; then
            /usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' "$@"
        else
            "$@"
        fi
    }
    tapes() {
        for batch in originals live flash music packets; do
            folder=index/$batch
            if [ "$batch" = packets ]; then folder=index/music/packets; fi
            mkdir -p "stats/$batch"
            bin/hsmedia . "$folder" "$DEFAULT_BOOK" private/media "stats/$batch" "$batch"
        done
    }
    fields() {
        bin/hsmotion encode "$DEFAULT_BOOK" "${ROSTER:-index/fields.lst}" index/originals/gif.tsv \
            private/fields "${FIELD_WORKERS:-4}" direct
    }
    compare() {
        bin/hsreplay private compare-media . index stats/replay.tsv
    }
    catalog() {
        # Optionally include one physical copy of the original markup fields.
        # Keep all alternatives in their existing archive for paired evaluation.
        if [ -n "${TEXT_ARCHIVE:-}" ]; then
            cmp "$TEXT_ARCHIVE/clodtok-768.ccv" private/clodtok-768.ccv
            mkdir -p private/text
            for suffix in tsv clodtok.u16 ccctok-clodtok.u16; do
                cp "$TEXT_ARCHIVE/text/markup.$suffix" private/text/
            done
        fi
        bin/hsreplay private catalog index
    }
    windows() {
        bin/hsreplay private windows stats/windows.tsv "${WINDOW_PAIRS:-16384}"
    }
    reference() {
        (cmd_reference_fields reference private/fields/motion.tsv)
    }
    report() {
        (cmd_report "$run")
    }
    viewer() {
        app="$run/private/Closure Atlas.app"
        mkdir -p "$app/Contents/MacOS"
        cat >"$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
<key>CFBundleExecutable</key><string>ClosureAtlas</string>
<key>CFBundleIdentifier</key><string>local.attn-demo.closure-atlas</string>
<key>CFBundleName</key><string>Closure Atlas</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSPrincipalClass</key><string>NSApplication</string>
</dict>
</plist>
PLIST
        native_flags
        "${CXX:-c++}" -std=c++20 -O3 -fobjc-arc -I"$REPO_ROOT/src/data" \
            "$SCRIPT_DIR/homestuck_viewer.mm" $zstd "@$run/build/tile/tile_device.rsp" -framework AppKit -framework QuartzCore \
            -framework CoreGraphics -o "$app/Contents/MacOS/ClosureAtlas"
        codesign --force --sign - "$app"
    }
    case "$mode" in
        all) build; declare_sources; tapes; fields; compare; catalog; windows
            if [ "$(uname)" = Darwin ]; then viewer; fi
            report ;;
        build|build_fields|declare_sources|tapes|fields|compare|catalog|windows|reference|viewer|report) "$mode" ;;
        *) echo 'modes: all, build, build_fields, declare_sources, tapes, fields, compare, catalog, windows, reference, viewer, report' >&2; exit 2 ;;
    esac
}

subcommand=${1:-}
if [ $# -gt 0 ]; then shift; fi
case "$subcommand" in
    works) cmd_works "$@" ;;
    measure) cmd_measure "$@" ;;
    reference-fields) cmd_reference_fields "$@" ;;
    report) cmd_report "$@" ;;
    *)
        echo "usage: $0 {works|measure|reference-fields|report} ..." >&2
        exit 2
        ;;
esac
