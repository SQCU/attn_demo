"use strict"
const $=id=>document.getElementById(id)
const text=(id,v)=>{$(id).textContent=v}
const fmt=(n,places=2)=>Number(n).toFixed(places)
const pct=n=>n<0.0005&&n>0?"<0.05%":fmt(100*n,n>.99?1:2)+"%"
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v))
const ui={machine:0,schedule:"aot",path:"reference",policy:"raw",model:"",cut:0,t:0,selected:0}
const colors=["#99a7da","#6ed7c3","#e5ae71"]
const fields=["control","coarse","detail"]
const group=d=>Math.max(0,(d[0]>>8)-1)
const kinds={moe:"Pure MoE",dense_active:"Dense · active",dense_total:"Dense · total",additive:"Additive",closure:"Closure",serial:"Serial",mixed:"Mixed"}
const names={reference:"Recorded score",body:"Sample after arrival",coarse:"Sample after coarse",partial:"Sample inside digit",custom:"Live score draw"}
const marks=["seed","opcode","add","constant"]
let data,example,doc,base,view,scores,media,refMedia,policyIndex=0
let currentTick=-1,playing=false,context,node,anchor,atStart,animation,loading=false
const signal=(id,error)=>{const box=$(id);box.hidden=!error;box.textContent=error||""}
function decode(s){
 const raw=atob(s),out=new Uint8Array(raw.length)
 for(let i=0;i<out.length;i++)out[i]=raw.charCodeAt(i)
 return out
}
function unpack(record){
 if(prism)return playScore(record)
 // Invert lossless differencing of the captured buffers, without simulating
 // either the generator or the VM in the browser.
 const [level,delta]=record.pcm.map(x=>new Int16Array(decode(x).buffer))
 let slope=0,value=0
 for(let i=0;i<level.length;i++){
  slope=(slope+level[i])&65535
  value=(value+slope)&65535
  level[i]=value
  delta[i]+=level[i]
 }
 const [plane,residual]=record.pixels.map(decode)
 for(let i=0;i<plane.length;i++){
  if(i%2048>=64)plane[i]+=plane[i-64]
 }
 for(let i=0;i<plane.length;i++){
  if(i%64)plane[i]+=plane[i-1]
  residual[i]+=plane[i]
 }
 return {sound:[level,delta],image:[plane,residual]}
}
function options(select,items,value){
 const node=$(select)
 node.replaceChildren(...items.map(([v,title])=>new Option(title,v)))
 node.value=String(value)
}
function mark(id,k){
 $(id).querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.k===k)))
}
function modelName(key){
 const spec=data.models[key].allocation
 return kinds[spec.kind]+(spec.percent?" · "+spec.percent+"%":"")
}
function showMachine(){
 example=data.cases[ui.machine]
 doc=example.schedules[ui.schedule]
 base=doc.reference
 refMedia=unpack(base)
 if(!doc.paths[ui.path]) ui.path="reference"
 options("path",["reference",...Object.keys(doc.paths)].map(k=>[k,names[k]]),ui.path)
 mark("schedule",ui.schedule)
 $("episode").value=example.episode
 const [w,l,b,d]=example.shape
 const split={shape:"Held-out shape",unseen:"Unseen rules",seen:"Seen rules",train:"Training",iid:"Independent words",dev:"Development"}
 const releases=base.cuts.filter(x=>x[0]==="arrival").length
 text("caseNotes",split[example.split]+" · "+w+" lanes × "+l+" lags · "+b+" ops × "+d+" layers · "+releases+(releases===1?" release":" releases"))
 showTrace()
}
function showTrace(){
 pause()
 view=ui.path==="reference"?base:doc.paths[ui.path]
 media=view===base?refMedia:unpack(view)
 const keys=Object.keys(view.scores)
 if(!keys.includes(ui.model))ui.model=keys[0]
 options("model",keys.map(k=>[k,modelName(k)]),ui.model)
 $("model").disabled=keys.length===1
 ui.cut=view.wire.length/2
 $("cut").max=ui.cut
 $("selection").max=view.digits.length-1
 $("time").max=example.ticks-1
 ui.selected=view.digits.findIndex((d,i)=>i>=((view.inherited||0)+1)&&d[3]===(prism?"modulation":"audio"))
 if(ui.selected<0)ui.selected=5
 ui.t=view.digits[ui.selected][4]||0
 text("prompt",view===base?"Canonical recording":"Fixed "+view.cut+" B · seed "+view.seed+" · T "+view.temperature+" · lengths given")
 text("rxLabel",view===base?"Decoded score":"Sampled score")
 text("complete",view.wire.match(/../g).join(" "))
 const p=view.proof
 const good=p.byte_exact&&p.id_exact&&p.observation_exact&&p.binding_exact&&p.prefix_exact!==false
 let receipt=good?"Wire, IDs, public bindings and recorded events recovered exactly.":"Round trip mismatch. See trace receipt."
 if(p.differences){
  const errors=Object.values(p.differences).reduce((a,b)=>a+b,0)+p.archived_id_mismatch
  receipt+=" "+errors+" source differences across "+(prism?"archived IDs, stereo samples, motion and texture fields.":"archived IDs, trace cells, audio samples and pixels.")
 }else receipt+=" The sampled program preserved the supplied byte prefix."
 text("hash","Wire SHA-256 · "+p.sha256)
 text("checks",receipt)
 text("loadCode",view.code.match(/../g).join(" "))
 text("instruction","Initial IN01 image. The running seed occupies byte 4. A patch toggles the constant at byte 15 before dispatch.")
 score()
}
function score(){
 policyIndex=ui.policy==="raw"?0:1
 scores=view.scores[ui.model]
 mark("policy",ui.policy)
 const total=scores.reduce((acc,row)=>acc+row[policyIndex],0)
 const body=scores.reduce((acc,row,i)=>acc+(view.digits[i][0]>=512?row[policyIndex]:0),0)
 const invalid=scores.reduce((acc,row)=>acc+row[2],0)/scores.length
 text("ppl",fmt(2**(total/scores.length),2))
 text("bpt",fmt(body/example.ticks,3))
 text("invalid",pct(invalid))
 text("idCount",scores.length+" IDs")
 const spec=data.models[ui.model]
 text("provenance",spec.train.toLocaleString("en-US")+" training IDs · seed "+spec.seed+" · "+spec.checkpoint.slice(0,10))
 text("layers",spec.heads.length?spec.heads.join("  ")+" · "+spec.allocation.slots+" rows per head. S reads prior IDs, E reads the open binding, M combines both.":"No Engram reads in this checkpoint. The public operands are still determined by the prefix.")
 update()
}
function drawFrame(id,plane,t){
 const ctx=$(id).getContext("2d")
 const frame=ctx.createImageData(64,32)
 for(let i=0;i<2048;i++){
  const a=plane[t*2048+i]
  frame.data[i*4]=frame.data[i*4+1]=frame.data[i*4+2]=a
  frame.data[i*4+3]=255
 }
 ctx.putImageData(frame,0,0)
}
function prepared(id){
 const el=$(id),s=window.devicePixelRatio||1
 const w=el.clientWidth,h=el.clientHeight
 if(!w||!h)return null
 if(el.width!==Math.round(s*w)||el.height!==Math.round(s*h)){el.width=Math.round(s*w);el.height=Math.round(s*h)}
 const c=el.getContext("2d")
 c.setTransform(s,0,0,s,0,0)
 c.clearRect(0,0,w,h)
 c.font="11px ui-monospace,Menlo,monospace"
 return [c,w,h]
}
function tracks(){
 const setup=prepared("tracks")
 if(!setup)return
 const [c,w,h]=setup
 const [,coarse,fine]=view.bytes[ui.cut]
 const start=46,width=w-start,step=width/example.ticks
 const x=t=>start+t*step
 c.fillStyle="#98a7af"
 for(const [name,y] of [["x",19],["audio",52],["write",78],[prism?"A / RGB":"A / V",100]])c.fillText(name,2,y)
 for(const y of [34,65,85]){
  c.fillStyle="#293034"
  c.fillRect(start,y,width,1)
 }
 c.strokeStyle="#546268"
 c.beginPath()
 base.trace.forEach((row,i)=>{c.lineTo(x(i+.5),31-row[4]*.10)})
 c.stroke()
 c.beginPath()
 c.strokeStyle=colors[1]
 for(let i=0;i<coarse;i++){
  c.lineTo(x(i+.5),31-view.trace[i][4]*.10)
 }
 c.stroke()
 for(let t=0;t<coarse;t++){
  const fineTick=t<fine
  const pcm=media.sound[Number(fineTick)]
  let sum=0
  const span=prism?1600:320
  for(let j=span*t;j<span*(t+1);j+=prism?4:1)sum+=pcm[j]*pcm[j]
  const height=prism?Math.min(14,Math.sqrt(sum/400)/256000):Math.sqrt(sum/320)/1000
  const markStep=Math.max(1,step-.35)
  c.fillStyle=fineTick?colors[2]:colors[1]
  c.globalAlpha=.6
  c.fillRect(x(t),49-height,markStep,2*height)
  c.globalAlpha=1
  const e=view.events[t]
  if(e[2]){c.fillStyle=colors[1];c.fillRect(x(t),75,markStep,-e[2]*7)}
  if(fineTick){
   c.fillStyle=colors[2]
   const au=prism?gains[e[14]]:e[3]*4,vi=prism?gains[e[15]]:e[4]*4
   if(au)c.fillRect(x(t),94,markStep,-au*1.25)
   if(vi)c.fillRect(x(t),105,markStep,-vi*1.25)
  }
 }
 if(fine<coarse){c.fillStyle="#6ed7c316";c.fillRect(x(fine),86,x(coarse)-x(fine),26)}
 if(coarse<example.ticks){c.fillStyle="#79868d20";c.fillRect(x(coarse),0,w-x(coarse),h)}
 c.fillStyle="#c4f271";c.fillRect(x(ui.t+.5)-.75,0,1.5,h)
}
function bars(){
 const setup=prepared("bars")
 if(!setup)return
 const [c,w,h]=setup
 const maximum=Math.ceil(Math.max(...scores.map(r=>r[policyIndex]))/2)*2||1
 text("unit","0–"+maximum+" bits")
 const step=w/scores.length
 c.fillStyle="#394245"
 for(let i=1;i<=3;i++)c.fillRect(0,i*h/3-1,w,1)
 if(view.inherited){
  c.fillStyle="#ffffff09";c.fillRect(0,0,view.inherited*step,h)
 }
 scores.forEach((row,i)=>{
  c.fillStyle=colors[group(view.digits[i])]
  const high=Math.min(h,Math.max(.7,(h-1)*row[policyIndex]/maximum))
  c.fillRect(i*step,h-high,Math.max(1,step-.6),high)
 })
 const completed=view.bytes[ui.cut][0]
 if(completed<scores.length){
  c.fillStyle="#161d218e";c.fillRect(completed*step,0,w-completed*step,h)
  c.fillStyle="#e0e5e8";c.fillRect(completed*step,0,1,h)
 }
 c.fillStyle="#c4f271"
 c.fillRect(step*(ui.selected+.5)-.8,0,1.6,h)
}
function state(){
 const t=ui.t,row=view.trace[t],ev=view.events[t]
 const [,coarse,fine,announced]=view.bytes[ui.cut]
 const active=t<coarse,complete=t<fine
 const details=v=>v>0?"+"+v:v<0?"−"+(-v):"·"
 const reg=(s,vals,finished)=>"x "+s[4]+"   g "+s[5]+"   R "+details(vals[2])+
    (finished?"   A "+details(prism?gains[vals[14]]:vals[3])+"   V "+details(prism?gains[vals[15]]:vals[4]):"   A ?   V ?")
 if(prism)stages.source.draw(refMedia,t,1)
 else drawFrame("source",refMedia.image[1],t)
 text("baseReg",reg(base.trace[t],base.events[t],true))
 if(prism){
  if(active)stages.receiver.draw(media,t,Number(complete))
  $("expand").disabled=!active
 }else if(active)drawFrame("receiver",media.image[Number(complete)],t)
 $("missing").hidden=active
 text("viewReg",active?reg(row,ev,complete):"No published register")
 text("lhs",fps+" Hz")
 text("rhs",complete?"Full":active?"Coarse":"Pending")
 text("clock",fmt(t/fps)+" / "+fmt(example.ticks/fps)+" s")
 text("tick","t "+t+" / "+(example.ticks-1))
 text("execution",active?(view.digits[1][0]===256?"SUM":"DIFF")+"("+row[1]+", "+row[2]+") → "+row[3]+"  R "+details(ev[2])+" → x "+row[4]:"Waiting for coarse pass")
 text("phase",active?(complete?"Detail applied":"Detail outstanding"):t<announced?"Announced":"Unannounced")
 $("time").value=t
 tracks()
}

function cells(id,offset,label,N,index,min,paint){
 const node=$(id)
 const n=Math.max(1,Math.min(N,Math.floor((node.clientWidth+3)/min)))
 const start=clamp(index-Math.floor(n/2),0,N-n)
 text(offset,label+" "+start)
 node.replaceChildren()
 const nodes=[]
 for(let i=start;i<start+n;i++){
  const b=document.createElement("button")
  paint(b,i)
  nodes.push(b)
 }
 node.replaceChildren(...nodes)
}
function inspection(){
 const k=ui.selected,d=view.digits[k]
 const [token,bit,width,kind,t,v,parent,role,lo,q,rank]=d
 const [raw,legal,invalid,choices]=scores[k]
 const [n,coarse,fine,total,high,bits]=view.bytes[ui.cut]
 const provenance=view!==base?(k<view.inherited?"prompt":view.supplied.includes(k)?"arrival":"draw"):"recorded"
 const val=v==null?"":kind==="opcode"?[" SUM"," DIFF"][v]:" "+v
 const site=t==null||kind==="end"||marks.includes(kind)?"":" · t "+t
 text("what","#"+k+" · "+kind+val+site)
 text("surprise",fmt(scores[k][policyIndex])+" bits")
 const sampled=view.sampled?.[k]!==undefined?" · sampled p "+pct(view.sampled[k]):""
 text("why","ID "+token+" · "+provenance+" · p "+pct(2**-scores[k][policyIndex])+sampled+" · Top legal IDs, "+ui.policy+" mass")
 $("choices").replaceChildren(...choices.map(([id,prob])=>{
  const item=document.createElement("div")
  item.className="choice"+(id===token?" selected":"")
  const b=document.createElement("b"),s=document.createElement("span"),bar=document.createElement("i")
  b.textContent=id+(id===token?" ✓":"")
  const p=prob*(policyIndex===0?1-invalid:1)
  s.textContent=pct(p)
  bar.style.width=p*100+"%"
  item.append(b,s,bar)
  return item
 }))
 const prior=view.digits.slice(Math.max(0,k-3),k).map(x=>x[0])
 if(k<3)prior.unshift(1024)
 text("operands","Prior IDs ["+prior.join(", ")+"] · parent "+parent+" · role "+role)
 text("frontier",coarse+" coarse · "+fine+" full · "+total+" announced ticks")
 text("count",ui.cut+" / "+(view.wire.length/2)+" B")
 $("cut").value=ui.cut
 $("selection").value=k
 $("back").disabled=!ui.cut
 $("next").disabled=ui.cut>=view.wire.length/2
 $("pull").disabled=loading||ui.cut===0||view!==base||ui.cut>=base.wire.length/2
 $("nextView").disabled=!view.cuts.some(c=>c[3]>ui.cut)
 text("packing","ID "+token+" · bits "+bit+"–"+(bit+width-1)+" · legal IDs "+lo+"–"+(lo+q-1))
 let meaning=""
 if(prism){
  const site=kind==="site"?v:kind
  const purpose={patch:"Toggle the low byte of CONST at offset 15.",presentation:"Toggle the persistent presentation bit.",
   write:"Apply a signed debugger update after the guest returns.",chord:"Start a held chord on the string voices.",
   bass:"Trigger the bass oscillator.",lead:"Play a scale degree on the FM lead.",drum:"Select drum voices by trigger bits.",
   orbit:"Set the orbit of the 3D camera.",tint:"Select a target hue.",lens:"Change the camera distance.",
   modulation:"Set the FM index of the lead voice.",answer:"Play an answering note.",spark:"Drive the stage lighting.",
   torsion:"Change camera roll and deformation.",chirp:"Scale a signed 800-sample stereo chirp before mixing.",
   band:"Scale a 32 × 32 Gabor packet before the texture lookup.",close:"All remaining sites in this pass inherit defaults.",
   release:"Announce the length of the next available span.",end:"End the document.",escape:"Narrow the unresolved site range."}
  const address=kind==="site"?"Support rank "+rank+" selects "+site+" at t "+t+". ":
    lo%256===224?(["chirp","band"].includes(kind)?"Gain "+gains[v]:"Value "+v)+" at the selected "+kind+" site. ":""
  meaning=address+(purpose[site]||"The four setup IDs specify the 17-byte guest image.")
 }
 text("meaning",meaning)
 text("decision",n+" complete IDs"+(high?" · pending bits "+bits.toString(2).padStart(high,"0"):ui.cut===view.wire.length/2?" · end":" · digit boundary"))
 cells("hex","wireOffset","Byte",view.wire.length/2,Math.floor(bit/8),matchMedia("(pointer:coarse)").matches?43:29,(b,i)=>{
  b.textContent=view.wire.slice(2*i,2*i+2)
  b.setAttribute("aria-label","Receive through byte "+i+" hex "+b.textContent)
  if(i>=ui.cut)b.classList.add("obscured")
  if(i*8<bit+width&&(i+1)*8>bit)b.classList.add("cross")
  if(i===ui.cut-1)b.classList.add("limit")
  b.onclick=()=>deliver(i+1)
 })
 cells("ids","idOffset","Index",view.digits.length,k,matchMedia("(pointer:coarse)").matches?46:38,(b,i)=>{
  b.textContent=view.digits[i][0]
  b.className=fields[group(view.digits[i])]
  if(i>=n)b.classList.add("obscured")
  if(i===k)b.classList.add("active")
  b.setAttribute("aria-label","Inspect token "+i+" ID "+b.textContent)
  b.onclick=()=>select(i)
 })
 bars()
}
function update(){state();inspection()}
function select(i){
 pause()
 ui.selected=clamp(i,0,view.digits.length-1)
 const t=view.digits[ui.selected][4]
 if(t!==null)ui.t=clamp(t,0,example.ticks-1)
 update()
}
function deliver(b){
 pause()
 ui.cut=clamp(b,0,view.wire.length/2)
 const [n,coarse,,,high]=view.bytes[ui.cut]
 ui.selected=clamp(high?n:n-1,0,view.digits.length-1)
 if(ui.t>=coarse&&coarse)ui.t=coarse-1
 update()
}
function seek(t){
 ui.t=clamp(t,0,example.ticks-1)
 const ix=view.digits.findLastIndex(d=>d[4]===ui.t&&d[0]>=512&&d[3]!=="close")
 if(ix>=0&&ix!==ui.selected){ui.selected=ix;inspection()}
 state()
}
function play(){
 if(playing){pause();return}
 if(ui.t>=example.ticks-1)ui.t=0
 const sound=$("sound").value
 context=context||new AudioContext()
 context.resume()
 const channels=prism?2:1
 const buffer=context.createBuffer(channels,example.ticks*ns,hz)
 const [,coarse,fine]=view.bytes[ui.cut]
 for(let j=0;j<channels;j++){
  const x=buffer.getChannelData(j)
  const scale=prism?8388608:32768
  if(sound==="source"){
   const stream=refMedia.sound[1]
   for(let i=0;i<x.length;i++)x[i]=stream[i*channels+j]/scale
  }else if(sound==="receiver"){
   for(let i=0;i<ns*coarse;i++)x[i]=media.sound[Number(i<ns*fine)][i*channels+j]/scale
  }
 }
 node=context.createBufferSource()
 node.buffer=buffer
 const gain=context.createGain()
 gain.gain.value=.40
 node.connect(gain).connect(context.destination)
 atStart=ui.t
 anchor=context.currentTime
 node.start(anchor,atStart/fps)
 playing=true
 text("play","Ⅱ Pause")
 function sync(){
  if(!playing)return
  const t=atStart+Math.floor((context.currentTime-anchor)*fps)
  if(t!==currentTick){seek(t);currentTick=t}
  if(t>=example.ticks)pause()
  else animation=requestAnimationFrame(sync)
 }
 sync()
}
function pause(){
 if(!playing)return
 playing=false
 node.stop()
 node.disconnect()
 cancelAnimationFrame(animation)
 text("play","▶ Play")
}
function chart(id,change){
 const el=$(id)
 function drag(event){
  const rect=el.getBoundingClientRect(),margin=id==="tracks"?46:0
  change(clamp((event.clientX-rect.left-margin)/(rect.width-margin),0,.999999))
 }
 el.onpointerdown=e=>{pause();el.setPointerCapture(e.pointerId);drag(e)}
 el.onpointermove=e=>{if(el.hasPointerCapture(e.pointerId))drag(e)}
}
function machines(){
 options("machine",data.cases.map((v,i)=>[i,"#"+v.episode+" · "+v.shape.join(" × ")]),ui.machine)
}
async function request(path,payload,done){
 pause()
 loading=true
 $("pull").disabled=$("load").disabled=true
 const status=$("mode").textContent
 text("mode","Decoding…")
 signal("error","")
 try{
  const reply=await fetch("/api/"+path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)})
  const result=await reply.json()
  if(!reply.ok)throw new Error(result.error)
  done(result)
 }catch(e){signal("error",e.message)}
 finally{loading=false;$("load").disabled=false;text("mode",status);inspection()}
}
function connect(){
 $("machine").onchange=e=>{ui.machine=+e.target.value;showMachine()}
 for(const b of $("schedule").querySelectorAll("button"))b.onclick=()=>{ui.schedule=b.dataset.k;showMachine()}
 $("path").onchange=e=>{ui.path=e.target.value;showTrace()}
 $("model").onchange=e=>{ui.model=e.target.value;score()}
 for(const b of $("policy").querySelectorAll("button"))b.onclick=()=>{ui.policy=b.dataset.k;score()}
 $("play").onclick=play
 $("sound").onchange=()=>{if(playing){pause();play()}}
 $("time").oninput=e=>{pause();seek(+e.target.value)}
 $("cut").oninput=e=>deliver(+e.target.value)
 $("back").onclick=()=>deliver(ui.cut-1)
 $("next").onclick=()=>deliver(ui.cut+1)
 $("all").onclick=()=>deliver(view.wire.length/2)
 $("coarse").onclick=()=>deliver(view.cuts.find(c=>c[0]==="coarse")[3])
 $("nextView").onclick=()=>deliver(view.cuts.find(c=>c[3]>ui.cut&&["coarse","detail","end"].includes(c[0]))?.[3]||view.wire.length/2)
 $("selection").oninput=e=>select(+e.target.value)
 chart("bars",f=>select(Math.floor(f*scores.length)))
 chart("tracks",f=>seek(Math.floor(f*example.ticks)))
 $("download").onclick=()=>{
  const url=URL.createObjectURL(new Blob([Uint8Array.from(view.wire.match(/../g),v=>parseInt(v,16))]))
  const a=document.createElement("a")
  a.href=url;a.download="IN01-"+example.episode+"-"+ui.schedule+"-"+ui.path+".bin";a.click()
  setTimeout(()=>URL.revokeObjectURL(url),2000)
 }
 $("live").hidden=!service
 $("episode").max=data.population-1
 $("load").onclick=()=>request("case",{episode:+$("episode").value},res=>{
  const i=data.cases.findIndex(x=>x.episode===res.episode)
  ui.machine=i>=0?i:data.cases.push(res)-1
  ui.path="reference";machines();showMachine()
 })
 $("pull").onclick=()=>{
  const source=doc
  request("pull",{doc:doc.doc,model:ui.model,cut:ui.cut,seed:+$("seed").value,temperature:+$("temp").value},res=>{
   source.paths.custom=res
   if(doc===source){ui.path="custom";showMachine()}
  })
 }
 document.onkeydown=e=>{
  if(e.code==="Space"&&![ "INPUT","SELECT","BUTTON","SUMMARY"].includes(e.target.tagName)){e.preventDefault();play()}
 }
 window.addEventListener("resize",()=>{if(view)update()})
}
async function openArchive(){
 const stream=new Blob([decode($("archive").textContent.trim())]).stream().pipeThrough(new DecompressionStream("gzip"))
 data=await new Response(stream).json()
 $("archive").remove()
 await openInstrument(data.instrument)
 ui.model=data.primary
 text("mode",service?"Local model connected":"Saved model traces")
 $("app").hidden=false
 machines()
 connect()
 showMachine()
}
openArchive().catch(e=>{signal("error",e.message);console.error(e)})
