"use strict";
// This page only opens the decoded files and displays observed receiver events.
// All transforms, projections, tokenization, inverses and comparisons ran offline.
const el = name => document.getElementById(name);
const fmt = n => Number(n).toLocaleString("en-US");
const pad = n => String(n).padStart(2,"0");
const keyset = ["full","a","b"], fps = 50, total = 144;
const cutNames = {dc:"1 × 1 · DC only",two:"2 × 2 frequencies",four:"4 × 4 frequencies"};
const q = new URLSearchParams(location.search);
let index = Math.min(9,Math.max(0,(Number(q.get("scene"))||1)-1))|0;
let mode = q.get("mode")==="jpeg" ? "jpeg" : "movie";
let key = keyset.includes(q.get("view"))?q.get("view"):"a";
let scene, directory, parsed, player, release, releaseIndex, traceRows, traceName="";
let frame=0, muted=true, running=true, players={}, request=0;
const speakers = [
  '<svg viewBox="0 0 24 24"><path d="M3 9H7L12 5V19L7 15H3Z M16 8Q20 12 16 16 M19 5Q26 12 19 19"/></svg>',
  '<svg viewBox="0 0 24 24"><path d="M3 9H7L12 5V19L7 15H3Z M16 9L22 15 M16 15L22 9"/></svg>'
];
function table(tag) {
  if(parsed[tag])return parsed[tag];
  const rows=scene.tables[tag].trimEnd().split("\n"), columns=rows.shift().split("\t");
  return parsed[tag]=rows.map(row=>{
    const cells=row.split("\t");
    return Object.fromEntries(columns.map((field,i)=>[field,cells[i]]));
  });
}
function data(view=key){return table("fields").find(row=>row.kind===mode && row.view===view)}
function isFilm(){return mode==="movie"}
function isCut(){return Object.hasOwn(cutNames,key)}
function caption(view){
  if(view==="full")return "Full detail";
  if(view==="both")return "A + B · Both selections";
  if(view in cutNames)return cutNames[view];
  return view.toUpperCase()+" · "+scene[view].name;
}
function position(node,[top,left,bottom,right]){
  Object.assign(node.style,{top:(top/3.2)+"%",left:(left/5.12)+"%",height:((bottom-top)/3.2)+"%",width:((right-left)/5.12)+"%"});
}
function showSelections(){
  for(const k of ["a","b"]){
    const node=el("rect"+k.toUpperCase());
    position(node,scene[k].rect);
    node.hidden=!el("boxes").checked||isCut()||!(key===k||key==="both"||key==="full");
  }
}
function ratio(x,y){return (100*Number(x)/Number(y)).toFixed(1)+"%"}
function pressed(parent,selector,value){
  for(const b of el(parent).querySelectorAll("button"))b.setAttribute("aria-pressed",String(b.dataset[selector]===value));
}
function button(title,action) {
  const b=document.createElement("button");
  b.title=title;b.setAttribute("aria-label",title);b.onclick=action;return b;
}
function selectScene(i){
  index=(i+observations.length)%observations.length;
  scene=observations[index];directory=pad(scene.n)+"/";parsed={};frame=0;
  player=null;request++;
  for(const v of Object.values(players)){v.pause();v.removeAttribute("src");v.load();v.remove()}
  players={};
  el("counter").textContent=pad(scene.n)+" / 10";
  el("title").textContent=scene.title;
  pressed("scenes","n",String(scene.n));
  redraw();
}
function selectView(v){if(key!==v){key=v;redraw()}}
function selectMode(value){
  if(value===mode)return;
  mode=value;
  if(isFilm()&&!keyset.includes(key))key="full";
  redraw();
}
function media(){
  const film=isFilm();
  for(const id of ["schedule","transport","players"])el(id).hidden=!film;
  for(const id of ["photo","prefix","union"])el(id).hidden=film;
  el("start").hidden=true;
  el("format").textContent=film?"512 × 320 · 50 Hz · stereo":"512 × 320 · 4:4:4";
  const old=player;
  player=null;request++;
  if(old){old.pause();old.hidden=true}
  if(!film){
    el("photo").alt=scene.title+" · "+caption(key);
    el("photo").src=directory+key+".jpg";
    return;
  }
  let v=players[key];
  if(!v){
    const k=key;
    v=document.createElement("video");players[k]=v;
    v.muted=muted;v.loop=true;v.playsInline=true;v.preload="auto";
    v.poster=directory+k+".png";v.src=directory+k+".mp4";
    v.setAttribute("aria-label",scene.title+" · "+caption(k));
    v.onclick=toggle;
    v.addEventListener("error",()=>{
      if(v===player){
        el("basis").textContent="This browser could not play the local MP4. Open the file link or the comparison reel.";
        el("basis").classList.add("error");el("start").hidden=false;
      }
    });
    el("players").append(v);
  }
  player=v;v.hidden=false;v.muted=muted;
  const revision=request;
  function ready(){
    if(v!==player||revision!==request)return;
    if(v.currentTime!==0||frame!==0)v.currentTime=(frame+.15)/fps;
    if(running)play();else transport();
  }
  if(v.readyState>=1)ready();else v.addEventListener("loadedmetadata",ready,{once:true});
  transport();
}
function transport(){
  el("play").textContent=running?"Ⅱ":"▶";
  el("play").setAttribute("aria-label",running?"Pause":"Play");
  el("mute").innerHTML=speakers[+muted];
  const action=muted?"Enable sound":"Mute";
  el("mute").setAttribute("aria-label",action);el("mute").title=action+" (M)";
}
function play(){
  if(!player)return;
  const view=player;
  running=true;el("start").hidden=true;
  const token=++request;
  transport();
  view.play().then(()=>{
    if(view!==player||token!==request)return;
    function follow(){
      if(token!==request||view!==player||!running)return;
      const f=Math.max(0,Math.min(total-1,Math.floor(view.currentTime*fps+0.001)));
      if(f!==frame){frame=f;frameChanged()}
      requestAnimationFrame(follow);
    }
    follow();
  }).catch(()=>{
    if(view===player&&token===request){
      running=false;el("start").hidden=false;transport();
    }
  });
}
function pause(){
  request++;running=false;
  if(player)player.pause();
  transport();
}
function toggle(){if(player){if(running)pause();else play()}}
function seek(n){
  if(!player)return;
  pause();frame=Math.min(143,Math.max(0,n));
  const view=player;
  if(view.readyState>=1)view.currentTime=(frame+.15)/fps;
  else view.addEventListener("loadedmetadata",()=>{if(player===view)view.currentTime=(frame+.15)/fps},{once:true});
  frameChanged();
}
function mute(){
  muted=!muted;
  if(player)player.muted=muted;
  transport();
}
function makeBars(){
  const rows=table(key),peak=Math.max(...rows.map(r=>+r.endID-r.startID));
  el("bars").replaceChildren();
  for(const [j,r] of rows.entries()){
    const cost=+r.endID-r.startID, first=+r.start+1, last=+r.start+(+r.frames);
    const b=button("Frames "+first+"–"+last+" · "+fmt(cost)+" IDs",()=>seek(+r.start));
    b.dataset.j=j;b.style.flexGrow=r.frames;
    const height=document.createElement("i");height.style.height=Math.max(4,100*cost/peak)+"%";
    b.append(height);el("bars").append(b);
  }
}
function frameChanged(){
  if(!isFilm())return;
  el("scrub").value=frame;
  el("tick").textContent=String(frame+1).padStart(3,"0")+" / 144";
  const rows=table(key);
  let j=rows.findIndex(r=>frame < +r.start+(+r.frames));
  if(releaseIndex===j)return;
  releaseIndex=j;release=rows[j];pressed("bars","j",String(j));
  el("interval").textContent=(j+1)+" / "+rows.length+" · "+release.frames+" frames";
  el("basis").textContent="Frames "+(+release.start+1)+"–"+(+release.start+(+release.frames))+
    " use "+fmt(+release.endID-release.startID)+" IDs. "+release.changes+" of "+release.fields+
    " header fields changed. Bar width follows duration and height follows ID count.";
  updateTrace();
}
function updateTrace(){
  if(isFilm()){
    traceRows=table(key+".events").filter(r=>r.startFrame===release.start);
    el("observed").textContent="Release "+(releaseIndex+1);
  }else{
    const cap={dc:1,two:2,four:3}[key]||4;
    traceRows=table((isCut()?"full":key)+".dct").filter(r=>+r.section<cap);
    el("observed").textContent="JPEG · frame 28";
  }
  const selector=el("trace");
  const schema=traceRows.map(r=>r.section).join("/")+(isFilm()?"v":"j");
  if(selector.dataset.schema!==schema){
    selector.dataset.schema=schema;
    selector.replaceChildren();
    for(const [j,r] of traceRows.entries()){
      const part=r.address.split(" ")[0], layer=isFilm()?Math.floor(+r.section/3):2**(+r.section);
      const name=isFilm()?({image:"Image",motion:"Motion",audio:"Sound"}[part]+" · level "+layer):"DCT through "+layer+" × "+layer;
      const edge=traceRows[j-1]?.section===r.section?"last":"first";
      const label=name+" · "+edge;
      const option=new Option(label,j);option.dataset.name=label;selector.add(option);
    }
  }
  const desired=traceName||(isFilm()?"Motion · level 9 · last":"DCT through 8 × 8 · first");
  const k=Array.from(selector.options).findIndex(o=>o.dataset.name===desired);
  selector.selectedIndex=k>=0?k:selector.length-1;
  showTrace();
}
function showTrace(){
  const r=traceRows[el("trace").selectedIndex];
  if(!r)return;
  el("address").textContent=r.address;
  const digits=r.IDs.split(" ");
  el("tokens").replaceChildren(...digits.map(v=>{const code=document.createElement("code");code.textContent=v;return code}));
  el("value").innerHTML="IDs ["+fmt(r.start)+", "+fmt(r.stop)+") → site "+fmt(r.site)+" → <strong>"+(+r.value>0?"+":"")+fmt(r.value)+"</strong>";
  const m=r.address.match(/\(y,x\)=\((\d+),\s*(\d+)\)/);
  el("scope").hidden=!m;
  el("marker").hidden=!m||!el("highlight").checked;
  let context="";
  if(m){
    const y=+m[1],x=+m[2];
    const [y0,y1]=isFilm()?traceBounds[0][y]:[8*y,8*y+8];
    const [x0,x1]=isFilm()?traceBounds[1][x]:[8*x,8*x+8];
    position(el("marker"),[y0,x0,y1,x1]);
    context=(x1-x0)+" × "+(y1-y0)+" pixels at ("+x0+", "+y0+")"+(isFilm()?" across the release.":".");
  }else{
    const b=+r.address.split(" ")[2],start=+release.start*960+b*256;
    context="Stereo frames ["+fmt(start)+", "+fmt(Math.min(start+256,(+release.start+(+release.frames))*960))+").";
  }
  el("context").textContent=context+" The IDs settle a gap and a signed value. The site is relative to this section.";
  showOccupancy(r);
}
function showOccupancy(event){
  const kind=isFilm()?"video":"jpeg";
  const start=isFilm()?release.start:"0";
  const part=table("occupancy").find(r=>r.kind===kind&&r.start===start&&r.section===event.section);
  el("liveSites").textContent=fmt(part.full)+" sites";
  el("composition").replaceChildren();
  el("members").replaceChildren();
  for(const [field,name,tint] of [["shared","Both","#dfe7ec"],["aOnly","Only A","var(--a)"],["bOnly","Only B","var(--b)"],["neither","Neither","#60717e"]]){
    const segment=document.createElement("i"),label=document.createElement("div");
    segment.style.flexGrow=part[field];
    segment.style.background=tint;
    el("composition").append(segment);
    label.innerHTML='<i style="background:'+tint+'"></i>'+name+'<code>'+fmt(part[field])+'</code>';
    el("members").append(label);
  }
  el("support").textContent="Of the occupied sites in the full section, "+fmt(part.neither)+
    " appear in neither selection. "+fmt(part.changedFromFull)+" retained values changed.";
}

function region(parent,k,name,extent,changes,n){
  const row=document.createElement("div");row.className="region "+k;
  row.innerHTML="<div><b>"+k.toUpperCase()+"</b> "+name+
    (extent?"<small>"+extent+"</small>":"")+"</div><code class='"+(+changes?"":"exact")+"'>"+fmt(changes)+" / "+fmt(n)+"</code>";
  el(parent).append(row);
}
function summary(){
  const r=data(),orig=data("full"), film=isFilm();
  el("choice").textContent=caption(key);
  el("share").textContent=ratio(r.ids,orig.ids)+" of full";
  el("amount").style.width=ratio(r.ids,orig.ids);
  el("unit").textContent=isCut()?"Prefix IDs":"Token IDs";
  for(const [tag,k] of [["count","ids"],["headers","header"],["wire","wire"]])el(tag).textContent=fmt(r[k]);
  el("regions").replaceChildren();el("sound").replaceChildren();
  el("compared").textContent=film?"Across 144 frames":"After JPEG decoding";
  for(const k of ["a","b"]){
    const s=scene[k],[y,x,h,w]=s.rect;
    const extent=(w-x)+" × "+(h-y)+" at ("+x+", "+y+")";
    region("regions",k,s.name,extent,r["pixels"+k.toUpperCase()],(w-x)*(h-y)*(film?144:1));
    if(film)region("sound",k,k==="a"?"0.00 – 1.44 s":"1.44 – 2.88 s","",r["samples"+k.toUpperCase()],69120);
  }
  el("soundtitle").hidden=el("sound").hidden=!film;
  let info=fmt(r.pixelsTotal)+" changed pixels across the whole "+(film?"film. ":"image. ");
  if(key==="full")info=film?"All original RGB and PCM bytes recovered. ":"All original JPEG bytes recovered. ";
  info+=film?"Counts precede H.264 and AAC playback encoding.":"Counts use the full JPEG as the reference.";
  el("comparison").textContent=info;
  const body=el("playback").tBodies[0];
  body.replaceChildren();
  for(const p of table("playback")){
    if((p.format==="jpg")===film)continue;
    const row=body.insertRow(), codec={jpg:"JPEG",mp4:"H.264",mpg:"MPEG-2"}[p.format];
    row.className=p.region;
    for(const value of [p.region.toUpperCase()+" · "+codec,(+p.keptMAE).toFixed(2),
                        (+p.otherMAE).toFixed(2),p.closer+" / "+p.frames]){
      row.insertCell().textContent=value;
    }
  }
}
function links(){
  const list=el("links");
  list.replaceChildren();
  function add(name,file,save=false){
    const a=document.createElement("a");
    a.textContent=name;a.href=directory+file;if(save)a.download=file;
    list.append(a);
  }
  if(isFilm()){
    add("Play MP4",key+".mp4");add("MPEG-2",key+".mpg",true);
    add("PCM · WAV",key+".wav");add("First release IDs","first/"+key+".u16.gz",true);
    add("First release digests","first/prefix.tsv",true);
    add("All IDs · local only",key+".u16.gz",true);
    add("Releases",key+".tsv",true);add("Coefficient trace",key+".events.tsv",true);
    add("Original RGB movie","input.mp4",true);add("MPEG-2 inverse","mpeg.tsv",true);
    add("Frame errors","frames.tsv",true);add("Replay log",key+".log");
  }else{
    const tape=isCut()?"full":key;
    add("Decoded JPEG",key+".jpg");add("Original JPEG","input.jpg");
    add(isCut()?"Full tape · u16":"IDs · u16",tape+".u16",true);
    add("DCT trace",tape+".dct.tsv",true);add("Cuts",tape+".jpeg.tsv",true);
    add("Replay log",tape+".jpeg.log");
  }
  add("Coefficient sets","occupancy.tsv",true);add("Field comparison","fields.tsv",true);
  add("Playback errors","playback.tsv",true);add("Source digests","sources.tsv",true);
}
function redraw(){
  releaseIndex=-1;
  document.documentElement.style.setProperty("--selected",key==="a"?"var(--a)":key==="b"?"var(--b)":"var(--ink)");
  pressed("mode","mode",mode);
  el("strip").replaceChildren();
  for(const k of keyset){
    const b=button(caption(k),()=>selectView(k));
    b.className="tile "+k;b.dataset.key=k;
    const image=document.createElement("img");
    image.src=directory+k+(isFilm()?".png":".jpg");image.alt="";
    const name=document.createElement("span");name.className="caption";
    name.innerHTML=caption(k)+"<span>"+fmt(data(k).ids)+" IDs</span>";
    b.append(image,name);el("strip").append(b);
  }
  pressed("strip","key",key);pressed("levels","key",key);
  el("union").setAttribute("aria-pressed",String(key==="both"));
  media();showSelections();summary();links();
  if(isFilm()){makeBars();frameChanged()}else updateTrace();
}
for(const [j,obs] of observations.entries()){
  const b=button(obs.title,()=>selectScene(j));
  b.dataset.n=obs.n;b.className="thumb";
  b.innerHTML='<img alt="" src="'+pad(obs.n)+'/full.jpg"><span>'+pad(obs.n)+'</span>';
  el("scenes").append(b);
}
el("prev").onclick=()=>selectScene(index-1);
el("next").onclick=()=>selectScene(index+1);
for(const b of el("mode").children)b.onclick=()=>selectMode(b.dataset.mode);
for(const b of el("levels").children)b.onclick=()=>selectView(b.dataset.key);
el("union").onclick=()=>selectView("both");
el("boxes").onchange=showSelections;
el("trace").onpointerdown=()=>{if(isFilm())pause()};
el("trace").onchange=()=>{traceName=el("trace").selectedOptions[0].dataset.name;showTrace()};
el("highlight").onchange=()=>{
  if(el("highlight").checked&&isFilm())pause();
  showTrace();
  if(el("highlight").checked)el("stage").scrollIntoView({block:"center"});
};
el("play").onclick=el("start").onclick=toggle;
el("mute").onclick=mute;
el("scrub").oninput=e=>seek(+e.target.value);
el("back").onclick=()=>seek(frame-1);el("forward").onclick=()=>seek(frame+1);
el("expand").onclick=()=>{
  if(player.requestFullscreen)player.requestFullscreen().catch(()=>window.open(player.src));
  else if(player.webkitEnterFullscreen)player.webkitEnterFullscreen();
  else window.open(player.src);
};
document.addEventListener("keydown",e=>{
  if(e.metaKey||e.altKey||e.ctrlKey||e.target.matches("input,select,textarea"))return;
  if(e.key===" "&&isFilm()&&!e.target.matches("button,summary")){e.preventDefault();toggle()}
  if(e.key==="ArrowLeft")seek(frame-1);
  if(e.key==="ArrowRight")seek(frame+1);
  if(e.key.toLowerCase()==="m"&&isFilm())mute();
  if(["1","2","3"].includes(e.key))selectView(keyset[+e.key-1]);
});
selectScene(index);
