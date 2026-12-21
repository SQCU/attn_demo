"use strict";
const el = id => document.getElementById(id);
const val = id => el(id).value;
const number = n => Number(n).toLocaleString("en-US");
const pct = n => (100*n).toFixed(3)+"%";
const sum = (rs,k) => rs.reduce((n,r)=>n+Number(r[k]),0);
const tbody = (id,rows) => {
  const body=el(id);
  body.replaceChildren();
  for(const row of rows){
    const tr=body.insertRow();
    for(const x of row)tr.insertCell().append(x);
  }
};
const records = {};
for(const [k,table] of Object.entries(observed)){
  const lines=table.trim().split("\n"),fields=lines.shift().split("\t");
  records[k]=lines.map(line=>Object.fromEntries(line.split("\t").map((v,i)=>[fields[i],v])));
}
for(const id of ["once","live"])for(let i=0;i<10;i++)el(id).append(document.createElement("i"));
const titles=["All ten scenes","Aphelion","Night market","Tide pool","Daybreak local","Clockwork","Glasshouse","Side A","Harbor light","Facet drive","Altitude"];
titles.forEach((title,i)=>el("which").add(new Option(title,i)));
function sceneRows(name){
  return records[name].filter(r=>val("which")==="0"||r.scene===val("which"));
}
function hit(n){return Math.floor(n/Number(val("block")))*Number(val("block"))}
function update(){
  const edits=sceneRows("order-only").filter(r=>r.family===val("part"));
  const columns=["first","second half","last"];
  const order=["Recorded · 3–7","Two groups · estimate","All together · estimate"].map((title,j)=>[title,...columns.map(when=>{
    const rs=edits.filter(r=>r.edit===when&&((+r.groupEnd-r.groupStart===144)===(j!==1)));
    const n=rs.reduce((total,r)=>total+hit(j===0?r.prefix:r.reordered),0);
    return pct(n/sum(rs,"targetIDs"));
  })]);
  tbody("orders",order);
  const example=edits.find(r=>r.groupEnd==="144"&&r.groupStart==="0"&&r.edit==="first");
  el("impact").textContent=titles[example.scene]+"’s first edit shares "+number(example.prefix)+" IDs in the recorded order. Moving all earlier stages forward puts the first difference at "+number(example.reordered)+" IDs in the calculation. Shares use "+val("block")+"-ID blocks.";
  const fits=sceneRows("joint-support"),joint=fits.filter(r=>r.mode==="all");
  const short=sceneRows("release-width").filter(r=>r.widths==="ragged");
  function line(label,items,n,m,b){return [label,number(sum(items,n)),number(sum(items,m)),number(sum(items,b))]}
  tbody("fits",[line("3–7 frames",short,"MSites","MIDs","body"),line("Two intervals",fits.filter(r=>r.mode==="two"),"motionSites","motionIDs","bodyIDs"),
    line("144 at once",joint,"motionSites","motionIDs","bodyIDs")]);
  el("fitnote").textContent="With the whole duration available, the coarsest spatial motion section alone uses "+number(sum(joint,"rootSites"))+" of "+number(sum(joint,"rootPossible"))+" candidate scalars. These are fresh analyses. All input RGB and PCM bytes survived the field inverse. Body counts exclude headers.";
  function pair(k){
    return sceneRows(k).filter(r=>r.kind===val("kind")&&r.ref+" "+r.view===val("swap"));
  }
  const ps=pair("prefix-matches"), total=sum(ps,"viewIDs"),cached=sum(ps,"block"+val("block"));
  el("common").textContent=number(sum(ps,"lcp"));
  el("blocks").textContent=number(cached);
  el("eligibility").textContent=pct(cached/total)+" of "+number(total)+" requested IDs with "+val("block")+"-ID blocks. First split in "+ps[0].section+". Totals add the separate comparisons.";
  const ks=pair("key-matches"),overlap=sum(ks,"common"),initial=sum(ks,"prefixSites"),after=overlap-initial;
  el("aligned").textContent=number(overlap)+" occupied sites are common to both views, including "+number(after)+" beyond the prefix. "+(after?"Compare the same site after the split.":"There are no common sites left after the split.");
  const keys=[["serial2","Serial · 2 IDs"],["serial3","Serial · 3 IDs"],["serial4","Serial · 4 IDs"],["mixed3","Parent + lag 2 + last ID"],["last","Enclosure + last ID"],["value","Enclosure + decoded value"]];
  tbody("ranges",keys.map(([k,label])=>{
    const rate=after?(sum(ks,k)-initial)/after:0;
    const rail=document.createElement("div"),fill=document.createElement("div");
    rail.className="rail";fill.style.width=(100*rate)+"%";rail.append(fill);
    return [label,after?pct(rate):"—",rail];
  }));
  const all=pair("suffixes");
  el("global").textContent="A different question counts all ID triples, even inside a value or a header. "+pct(sum(all,"matched")/sum(all,"triples"))+" occur somewhere in the corresponding reference. That can happen at an unrelated site.";
}
for(const k of ["which","part","block","kind","swap"])el(k).onchange=update;
update();

let rate=100;
function plot(){
  const data=records["one-atom"].filter(r=>rate===100||r.halfStep%2===0);
  const step=el("step");step.max=data.length-1;
  const r=data[Number(step.value)],x=p=>26+(+p.halfStep)*762/144,y=v=>145-(v-114)*4.9;
  const line=k=>data.map(p=>x(p)+","+y(p[k])).join(" ");
  const mark=(k,tint,radius)=>'<circle cx="'+x(r)+'" cy="'+y(r[k])+'" r="'+radius+'" fill="'+tint+'"/>';
  el("plot").innerHTML=[116,128,140].map(v=>'<line x1="26" y1="'+y(v)+'" x2="788" y2="'+y(v)+'" stroke="#33424e"/><text x="1" y="'+(y(v)+4)+'" font-size="11" fill="#a2b2be">'+v+'</text>').join("")+
    '<polyline points="'+line("redAtOrigin")+'" fill="none" stroke="#62e2be" stroke-width="3.5"/>'+
    '<polyline points="'+line("reanalyzedRed")+'" fill="none" stroke="#ffb779" stroke-width="1.5"/>'+
    '<line x1="'+x(r)+'" x2="'+x(r)+'" y1="8" y2="154" stroke="#e1ecef" stroke-dasharray="3 3"/>'+
    mark("redAtOrigin","#62e2be",5)+mark("reanalyzedRed","#ffb779",3);
  el("readout").innerHTML=(+r.seconds).toFixed(2)+' s　<span class="green">Direct '+r.redAtOrigin+'</span>　<span class="gold">Reanalyzed '+r.reanalyzedRed+'</span>　'+number(r.changedPixels)+' changed pixels in this frame';
  for(const b of el("grid").children)b.setAttribute("aria-pressed",String(+b.dataset.rate===rate));
}
el("step").oninput=plot;
for(const b of el("grid").children)b.onclick=()=>{
  const time=el("step").value/rate;
  rate=+b.dataset.rate;
  el("step").max=rate===100?143:71;
  el("step").value=Math.round(rate*time);
  plot();
};
plot();
