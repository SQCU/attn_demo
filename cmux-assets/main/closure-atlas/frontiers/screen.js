"use strict"
const $ = id => document.getElementById(id)
const fmt = n => Number(n).toLocaleString("en-US")
function pct(n,d) {
  if(!d) return "—"
  if(n===d) return "100%"
  const value=(100*n/d).toFixed(4)
  return value==="100.0000" ? ">99.9999%" : value+"%"
}
const entries = (target,content) => $(target).replaceChildren(...content)
function el(tag,text) {
  const node = document.createElement(tag)
  if (text!==undefined) node.textContent=text
  return node
}
function read(tsv) {
  const [head,...body] = tsv.trimEnd().split("\n")
  const names=head.split("\t")
  return body.map(line=>Object.fromEntries(line.split("\t").map((value,i)=>
    [names[i],/^-?\d+$/.test(value) ? Number(value) : value])))
}
for(const scene of Object.values(catalog)) {
  for(const [key,value] of Object.entries(scene)) {
    if(typeof value==="string" && value.includes("\t")) scene[key]=read(value)
  }
}
const traces=Object.fromEntries(Object.entries(traceTables).map(([k,v])=>[k,read(v)]))
const media=$("film")
const kinds={I:"Appearance", M:"Motion", A:"Audio", DCT:"DCT", M9:"Motion · stage 9"}
const stagesJ=["dc","two","four","full"]
const index=n=>String(n).padStart(2,"0")
const pressed=(button,active)=>button.setAttribute("aria-pressed",String(active))
function button(title,active,fn) {
  const b=el("button",title)
  pressed(b,active)
  b.onclick=fn
  return b
}
function links(where,list) {
  entries(where,list.map(([label,path])=>{
    const a=el("a",label)
    a.href=path
    return a
  }))
}
function table(where,heads,rows,active=-1) {
  const t=el("table")
  const h=t.createTHead().insertRow()
  heads.forEach(text=>h.append(el("th",text)))
  const body=t.createTBody()
  rows.forEach((data,i)=>{
    const row=body.insertRow()
    if (i===active) row.className="chosen"
    data.forEach((x,j)=>row.append(el(j?"td":"th",typeof x==="number"?fmt(x):x)))
  })
  entries(where,[t])
}
function stats(values) {
  entries("stats",values.map(([label,value])=>{
    const node=el("div")
    node.append(el("b",fmt(value)),el("span",label))
    return node
  }))
}

let number=1, mode="movie", depth=7, projection="", target="a", step=2
let newTime=0, playing=false
const root=()=>index(number)+"/"
const get=()=>catalog[number]
const selectionFile=()=>projection|| (mode==="movie" ? (depth===10 ? "full" : "cut"+depth) : stagesJ[depth])
const max=()=>mode==="movie" ? 10 : 3
const projectName=k=>k==="time" ? "Time interval" : k==="both" ? "Both subjects" : get()[k].name

function movie(source) {
  if (media.getAttribute("src")===source) return
  if (media.readyState>0) {
    newTime=media.currentTime
    playing=!media.paused
  }
  media.src=source
  media.onloadedmetadata=()=>{
    media.currentTime=Math.min(newTime,Math.max(0,media.duration-.02))
    if(playing) media.play().catch(()=>{})
  }
  media.load()
}
function updateImage() {
  const video=mode==="movie"
  const src=root()+selectionFile()+(video?".mp4":".jpg")
  media.hidden=!video
  $("photo").hidden=video
  if(video) movie(src)
  else {
    media.pause()
    $("photo").src=src
    $("photo").alt=get().title+", "+(projection ? projectName(projection) : "DCT square "+(1<<depth))
  }
  const rect=$("rect")
  rect.hidden=projection!=="a" && projection!=="b"
  if(!rect.hidden) {
    const [y,x,endY,endX]=get()[projection].rect
    Object.assign(rect.style,{left:100*x/512+"%",top:100*y/320+"%",width:100*(endX-x)/512+"%",height:100*(endY-y)/320+"%"})
  }
  $("clock").textContent=video?"512 × 320 · 50 Hz · 48 kHz stereo":"512 × 320 · 4:4:4 · frame 27"
  $("file").href=src
  $("file").download=index(number)+"-"+src.split("/").pop()
  $("file").textContent=video?"Save MP4 ↓":"Save JPEG ↓"
}

function stageView() {
  const a=get(),video=mode==="movie"
  const stages=a.stages
  const jpeg=a["full.jpeg"].slice(1,-1)
  const r=video ? stages[depth] : jpeg[depth]
  const edits=video ? ["a","b","time"] : ["a","b","both"]
  $("kind").textContent=projection?"Local edit":depth===max()?"Complete field":"Literal prefix"
  $("stage").textContent=projection ? projectName(projection) : "Stage "+depth+" / "+max()
  $("passes").className=video?"":"jpeg"
  entries("passes",Array.from({length:max()+1},(_,d)=>{
    const b=button(video?d:(1<<d)+"×"+(1<<d),!projection && depth===d,()=>{depth=d;projection="";draw()})
    b.title="Stage "+d+" · "+fmt(video?stages[d].bytes:jpeg[d].wireBytes)+" bytes"
    b.setAttribute("aria-label",b.title)
    return b
  }))
  entries("edits",edits.map(k=>button(k==="time"?"Frames 53–90":k==="both"?"A + B":"Subject "+k.toUpperCase(),projection===k,()=>{
    projection=projection===k?"":k
    if(projection) target=projection
    draw()
  })))
  const files=[]
  if(!projection) {
    if(video) {
      $("summary").textContent=depth===0 ?
        "One smooth image coordinate, one motion pivot and the audio root span the entire release." :
        depth===10?"All 144 frames and all 138,240 stereo samples match the source exactly." :
        depth===9?"The RGB field is exact. One more stage completes the soundtrack." :
        "All 144 frames are present. This cut carries "+fmt(r.motion)+" motion values and "+fmt(r.audio)+" audio values."
      stats([["Packed bytes",r.bytes],["IDs after start",r.ids],["Occupied values",r.sites],["Changed pixels",r.rgbErrors]])
      if(depth<=5) files.push(["Byte cut ↓",root()+"cut"+depth+".wire"])
      if(depth<=3) files.push(["ID cut ↓",root()+"cut"+depth+".u16"])
      if(depth===10) files.push(["Full IDs · local ↓",root()+"full.u16.gz"])
      files.push(["Source digests ↗",root()+"sources.tsv"])
    } else {
      $("summary").textContent="The first "+(1<<depth)+" × "+(1<<depth)+" frequency square of every component block. "+(depth===3?"The original file is byte-exact.":"All blocks share this cut.")
      stats([["Packed bytes",r.wireBytes],["IDs after start",r.endID-1],["New values",r.sites],["Changed pixels",a.fields.find(f=>f.kind==="jpeg"&&f.view===selectionFile()).pixelsTotal]])
      files.push(["Full JPEG IDs ↓",root()+"full.u16"],["DCT stages ↗",root()+"full.jpeg.tsv"])
    }
  } else if(projection==="time") {
    const t=a.time[0]
    $("summary").textContent="Keep every contributing motion support for [53, 91), the full appearance and all audio. Drop other motion detail beyond stage zero."
    stats([["IDs with start + seal",t.ids],["Changed inside",t.inside],["Changed outside",t.before+t.after],["Changed stereo samples",t.audio]])
    files.push(["Time edit IDs · local ↓",root()+"time.u16.gz"],["Time counts ↗",root()+"time.tsv"])
  } else {
    const f=a.fields.find(row=>row.kind===mode && row.view===projection)
    const A=projection==="a"
    const protectedPixels=projection==="both"?f.pixelsA+f.pixelsB:A?f.pixelsA:f.pixelsB
    $("summary").textContent=video ? "Keep stages 0–5 everywhere. Retain full detail in the marked rectangle and the "+(A?"first":"second")+" half of the soundtrack." :
      "Keep DC in every block and all frequencies over "+(projection==="both"?"both subjects.":"the marked subject.")
    stats([["Packed bytes",f.wire],["IDs after start",f.ids],["Changed inside",protectedPixels],["Changed across field",f.pixelsTotal]])
    files.push([video?"Edited IDs · local ↓":"Edited JPEG IDs ↓",root()+projection+(video?".u16.gz":".u16")],["Field counts ↗",root()+"fields.tsv"])
  }
  links("tapes",files)
  $("footnote").textContent=video ?
    "Counts precede H.264/AAC playback encoding. Stage totals exclude the stream seal. Local ID archives are stored on this workstation. All cuts use the same 2.88 seconds of material." :
    "The complete JPEG uses the source tables. Edited previews use new display scans over the selected quantized coefficients. All displayed differences are measured against the original decoded pixels."
}
function axes() {
  const a=get(), video=mode==="movie", d=projection?max():depth
  const r=a.stages[d]
  const widths=video ? [["Windows",r.windowCells,9],["Signed bins",r.binCount,16],["Y",r.yCount,320],["X",r.xCount,512]] :
    [["Block rows",40,40],["Block columns",64,64],["V",1<<d,8],["U",1<<d,8]]
  $("stagefile").href=root()+(video?"stages.tsv":"full.jpeg.tsv")
  $("law").textContent=(projection ? "An edit keeps the original coordinate system. These are its available extents. " : "")+
    (video ? "Motion refines a product of folded time windows, signed frequency, height and width. The bars count available coordinates, before sparsity. A single window coordinate at stage zero covers all nine windows." :
    "JPEG fixes block locations and refines two frequency coordinates. All three component roots finish a stage before the next square begins.")
  entries("axes",widths.map(([label,n,N])=>{
    const node=el("div"),bar=el("i"),lit=el("i"),heading=el("small",label)
    node.className="axis"
    heading.append(el("b",n+" / "+N))
    lit.style.width=100*n/N+"%"
    bar.append(lit)
    node.append(heading,bar)
    return node
  }))
  if(video) table("all",["Stage","Bytes","IDs","Image","Motion","Audio","Δ pixels","Δ PCM"],a.stages.map(s=>[s.depth,s.bytes,s.ids,s.image,s.motion,s.audio,s.rgbErrors,s.pcmErrors]),projection?-1:d)
  else table("all",["Square","Bytes","IDs","New values"],a["full.jpeg"].slice(1,-1).map((s,i)=>[(1<<i)+" × "+(1<<i),s.wireBytes,s.endID-1,s.sites]),projection?-1:d)
}

function comparisons() {
  const a=get(), video=mode==="movie"
  if((video && target==="both")||(!video && target==="time")) target="a"
  const options=video?["a","b","time"]:["a","b","both"]
  entries("against",options.map(k=>new Option("Full ↔ "+projectName(k),k)))
  $("against").value=target
  const time=target==="time"
  const match=row=>row.ref==="full" && row.kind===mode && row.view===target
  const pre=time?a.time[0]:a["prefix-matches"].find(match)
  const length=time?pre.ids:pre.viewIDs
  $("lcp").textContent="The streams share "+fmt(time?pre.prefix:pre.lcp)+" IDs. Whole blocks of 16 cover "+
    fmt(pre.block16)+" of "+fmt(length)+" requested IDs ("+pct(pre.block16,length)+")."+
    (time?"":" The first difference occurs in "+pre.section+".")
  const rows=time?a.common:a["key-matches"].filter(match)
  const details=[]
  for(const family of (video?["I","M","A"]:["DCT"])) {
    const data=rows.filter(r=>(r.part||r.family)===family)
    const sum=k=>data.reduce((t,r)=>t+r[k],0)
    const shared=sum("common")-sum("prefixSites")
    const rate=k=>pct(sum(k)-sum("prefixSites"),shared)
    details.push([kinds[family],shared,rate("serial3"),rate("last"),rate("mixed3"),rate("value")])
  }
  table("matchTable",["Field","Shared sites","Serial","Enclosure","Mixed","Value"],details)
  $("keynote").textContent="Only shared addresses after divergence count here. Serial compares the last three IDs, enclosure compares parent, role and last ID, mixed compares parent and the outer two IDs. Value uses the full committed value. Equal keys can recur beyond a broken KV prefix. No learned model or cache was run."
  links("matchLinks",time?[["Shared sites ↗",root()+"common.tsv"],["Time edit ↗",root()+"time.tsv"]]:
    [["Prefix blocks ↗",root()+"prefix-matches.tsv"],["Address counts ↗",root()+"key-matches.tsv"],["Actual ID examples ↗",root()+"key-examples.tsv"]])
  $("other").hidden=!video
  table("isolated",["Edited field","Common IDs","Requested IDs","In 16-ID blocks","Removed sites"],
    a.isolated.map(v=>[kinds[v.family],v.prefix,v.targetIDs,pct(v.block16,v.targetIDs),v.removedSites]))
}
function eventTable() {
  const a=get(),video=mode==="movie"
  const available=video ? a.addresses.filter(r=>r.depth===(projection?9:depth)) :
    a["key-examples"].filter(r=>r.kind==="jpeg"&&r.ref==="full"&&r.view===target)
  const label=r=>video ? kinds[r.address.split(" ")[0]]+" · "+r.section+" / "+fmt(r.site) : "DCT section "+r.section+" / "+fmt(r.site)
  entries("site",available.map((r,i)=>new Option(label(r),i)))
  const first=video ? available.findIndex(v=>v.address.startsWith("M ")) : 0
  $("site").selectedIndex=Math.max(0,first)
  function show() {
    const r=available[$("site").selectedIndex]
    const items=!r?[]:video?[
      ["Full release", "Stage "+r.depth+" · IDs ["+fmt(r.start)+", "+fmt(r.stop)+")"],
      ["Address",r.address],["Value",fmt(r.value)],["Folded support",r.support],["Serial",r.serial],
      ["Parent",r.parent],["Role",r.role],["Final ID",r.digit]
    ]:[
      ["Comparison","Full JPEG ↔ "+projectName(target)],["DCT value",r.value],["Full IDs",r.leftIDs],
      ["Edited IDs",r.rightIDs],["Full serial",r.leftS3],["Edited serial",r.rightS3]
    ]
    entries("event",items.flatMap(([label,value])=>[el("dt",label),el("dd",value)]))
  }
  $("trace").querySelector("p").textContent=video?
    "Choose a sampled address from the full release"+(projection?" at its last motion stage":" at this stage")+". Positions include the start ID. Folded intervals count transform windows on a time axis and pixels on spatial axes.":
    "At the same JPEG coefficient address an edit can change the preceding gap. Compare the spelling and three-ID suffix at that exact commitment."
  $("site").onchange=show
  show()
  links("traceLinks",video?[["Stage addresses ↗",root()+"addresses.tsv"],["Transport replay ↗",root()+"transport.log"],["Relation counts ↗",root()+"occupancy.tsv"],["Isolated edits ↗",root()+"isolated.tsv"]]:
    [["Examples ↗",root()+"key-examples.tsv"],["Relation counts ↗",root()+"occupancy.tsv"]])
}
function program() {
  const name=$("language").value
  const visible=traces.ports.filter(row=>row.name===name)
  const r=visible[step]
  const rows=traces.observed.filter(row=>row.name===name)
  entries("steps",visible.map((v,i)=>button(v.cut.replace("depth ","D"),step===i,()=>{step=i;program()})))
  const tree=$("tree")
  const point=[[230,27],[145,98],[315,98],[62,171],[229,171]]
  function svg(type,attrs,text) {
    const node=document.createElementNS("http://www.w3.org/2000/svg",type)
    for(const [k,v] of Object.entries(attrs)) node.setAttribute(k,v)
    if(text) node.textContent=text
    tree.append(node)
    return node
  }
  tree.replaceChildren()
  const pending=r.pending.match(/\d+/g)?.map(Number)||[]
  for(let p=2;p<=rows.length;p++) {
    const [x,y]=point[p-1],[u,v]=point[Math.floor(p/2)-1]
    svg("line",{x1:u,y1:v,x2:x,y2:y,stroke:p<=r.visible?"#73e1bc":"#45535d","stroke-width":1.5})
  }
  for(let i=0;i<point.length;i++) {
    const p=i+1,known=p<=r.visible,asked=pending.includes(p)
    const [x,y]=point[i]
    const node=svg("rect",{x:x-58,y:y-20,width:116,height:40,rx:8,fill:known?"#14362e":"#131b22",
      stroke:known?"#73e1bc":asked?"#ffc184":"#304049","stroke-width":1.5})
    if(!known) node.setAttribute("stroke-dasharray","4 3")
    svg("text",{x,y:y+5,"text-anchor":"middle",opacity:asked||known?1:.4},known?rows[i].value:asked?"Port "+p+" ?":"·")
  }
  $("progress").textContent=fmt(r.bytes)+" bytes · "+(r.ids-1)+" predicted IDs · "+r.visible+" of 5 instructions"
  $("inst").textContent=pending.length?"The reader is waiting for "+(pending.length===1?"port ":"ports ")+pending.join(" and ")+".":"True"===r.sealed ?
    "The program is complete. Both layouts gave the same five instruction keys." :
    "All five instructions are known. The explicit table still owes its physical permutation."
  links("codeLinks",[["Wire ↓","operands/"+name+".wire"],["IDs ↓","operands/"+name+".u16"],["IN01 · 12-byte cut ↓","operands/program-prefix.wire"]])
}
function draw() {
  const a=get()
  $("title").textContent=index(number)+"   "+a.title
  Array.from($("scenes").children).forEach((item,i)=>pressed(item,i+1===number))
  pressed($("movie"),mode==="movie")
  pressed($("jpeg"),mode==="jpeg")
  stageView()
  updateImage()
  axes()
  comparisons()
  eventTable()
}
entries("scenes",Object.keys(catalog).map(key=>{
  const n=Number(key), thumb=el("img")
  thumb.alt=""
  thumb.src=index(n)+"/full.jpg"
  const b=button("",false,()=>{number=n;draw()})
  b.title=catalog[n].title
  b.setAttribute("aria-label",b.title)
  b.append(thumb,el("span",index(n)))
  return b
}))
$("against").onchange=e=>{target=e.target.value;comparisons();eventTable()}
$("language").onchange=program
for(const key of ["movie","jpeg"]) $(key).onclick=()=>{
  if(mode!==key) {mode=key;depth=key==="movie"?7:3;projection="";draw()}
}
table("ops",["Record","Kind","IDs","Values","Stable","Source"],traces.operands.map(row=>[
  row.name,row.format,row.digits,row.occupied,row.stableKeys+" / "+row.prefixKeys,
  row.sameSource==="True"?"exact":row.sameSource]))
function illustrateCut() {
  const n=Number($("commitments").value)
  $("known-count").textContent=n
  const histories=[
    ["Both spans together", "L0","R0","L1","R1"],
    ["All of L, then all of R", "L0","L1","R0","R1"],
    ["Both coarse, then R detail, then L detail", "L0","R0","R1","L1"],
  ]
  const rows=histories.map(([name,...order])=>{
    const known=order.slice(0,n)
    const state=span=>known.includes(span+"1")?"full":known.includes(span+"0")?"coarse":"pending"
    return [name,...order,"L "+state("L")+" · R "+state("R")]
  })
  table("arrival-plan",["History","1","2","3","4","Receiver"],rows)
  for (const row of $("arrival-plan").querySelectorAll("tbody tr")) {
    for(let i=1;i<=n;i++) row.cells[i].classList.add("known")
  }
}
$("commitments").oninput=illustrateCut
illustrateCut()
program()
draw()
