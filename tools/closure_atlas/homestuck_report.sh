#!/bin/sh
# Render committed archive measurements. Copy only numeric ledgers and
# source-relative names. The index, media, actions and dictionary stay local.
set -eu
export LC_ALL=C
tool=$(cd "$(dirname "$0")" && pwd)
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
if [ "${1:-}" = "--text-view" ]; then
    dir=$(cd "$2" && pwd)
    inline_tsv_tables "$tool/homestuck_view.html.in" "$dir" '<\/body>' all \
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
    inline_tsv_tables "$tool/homestuck_media_view.html.in" "$p" '<script>' existing \
        field-summary paired roundtrip reference codec-summary cuts relations windows
fi
