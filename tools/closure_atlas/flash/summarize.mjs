// Reduce the offscreen sweep logs. Keep the actual tick tapes and per-release
// comparisons next to this report. A missing run is an incomplete observation.
import {readFileSync, writeFileSync} from "node:fs";
import {join} from "node:path";

const [root,...logs]=process.argv.slice(2);
const results=new Map(),dir=join(root,"flash"), lines=p=>readFileSync(p,"utf8").split("\n");
const paths=lines(join(root,"actions.tsv")).slice(1).flatMap(line=>{
    const [p,,,kind]=line.split("\t");
    return kind==="original" && /\.swf$/i.test(p)?[p]:[];
});
const missing=new Map();
for (const log of logs) for (const line of lines(log)) {
    if (line.startsWith("Unavailable local asset ")) {
        const path=line.slice("Unavailable local asset ".length);
        missing.set(path,(missing.get(path)??0)+1);
    }
    if (!line.startsWith('{"root":')) continue;
    const row=JSON.parse(line);
    if (!results.has(row.root)) results.set(row.root,[]);
    results.get(row.root).push(row);
}

const windows={};
function sum(id) {
    const [labels,all]=lines(join(dir,"sessions",id,"windows.tsv"));
    const values=all.split("\t");
    labels.split("\t").forEach((k,i)=>{
        if (i>=3 && k!=="parents") windows[k]=(windows[k]??0)+Number(values[i]);
    });
}
const rows=[],counts={originals:paths.length,complete:0,changed:0,unchanged:0,controlDiffs:0,
    avmChanged:0,frameChanged:0,assetsChanged:0,earliestChange:null,recordedSteps:0,
    replayedSteps:0,replayControlDiffs:0,replayFrameDiffs:0,replayAVMDiffs:0,
    replayAssetDiffs:0,exactReplays:0,childLoads:0,recordedEntries:0,recordedDecisions:0};
for (const p of paths) {
    const run=results.get(p);
    if (run?.length!==4) {
        console.error("Incomplete record for",p,run?.length??0);
        continue;
    }
    const [a,b,x,y]=run;
    sum(a.saved);
    sum(b.saved);
    counts.complete++;
    counts.controlDiffs+=b.control;
    if (b.first) {
        counts.changed++;
        counts.earliestChange=Math.min(counts.earliestChange??Infinity,b.first);
    } else counts.unchanged++;
    counts.avmChanged+=!!b.avm;
    counts.frameChanged+=!!b.frame;
    counts.assetsChanged+=!!b.assets;
    for (const r of [a,b]) {
        counts.recordedSteps+=r.steps;
        counts.recordedEntries+=r.entries;
        counts.recordedDecisions+=r.branches;
        counts.childLoads+=r.children;
    }
    for (const r of [x,y]) {
        counts.replayedSteps+=r.compared;
        counts.replayControlDiffs+=r.control;
        counts.replayFrameDiffs+=r.frame;
        counts.replayAVMDiffs+=r.avm;
        counts.replayAssetDiffs+=r.assets;
        counts.exactReplays+=+(r.compared===a.n && !(r.control||r.frame||r.avm||r.assets));
    }
    const row={root:p,steps:a.n,idle:a.saved,click:b.saved,first_output_diff:b.first};
    for (const k of ["control","frame","avm","assets"]) {
        row[k+"_diffs"]=b[k];
        row["idle_replay_"+k+"_diffs"]=x[k];
        row["click_replay_"+k+"_diffs"]=y[k];
    }
    for (const k of ["inputs","entries","branches","loads","children","endFrame","bytes","wire","ids"]) {
        row["idle_"+k]=a[k];
        row["click_"+k]=b[k];
    }
    rows.push(row);
}
function write(name,records) {
    const columns=Object.keys(records[0]);
    writeFileSync(join(dir,name+".tsv"),[columns,...records.map(r=>columns.map(c=>r[c]))]
        .map(row=>row.join("\t")+"\n").join(""));
}
write("comparison",rows);
write("total",[counts]);
write("windows",[windows]);
if (missing.size) write("missing",Array.from(missing,([path,requests])=>({path,requests})));
console.log(counts,windows);
