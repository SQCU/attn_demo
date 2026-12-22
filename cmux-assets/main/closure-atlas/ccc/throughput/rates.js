// Both input tables are copied directly from the offline native reducer.
function records([head, ...lines]) {
  const keys = head.split("\t")
  return lines.map(line => Object.fromEntries(line.split("\t").map((v,i) =>
    [keys[i], ["name","phase","route","kind"].includes(keys[i]) ? v : Number(v)])))
}
const rates = records(ccc_capacity)
const replays = records(ccc_deadlines)
const updates = records(ccc_updates)
const reads = records(ccc_reads)
const sources = new Map([
  ["text","UTF-8 text"], ["llvm-bc","LLVM bitcode"], ["image","Raw RGB"], ["jpeg","JPEG"],
  ["wav","PCM in WAV"], ["motion","Motion"], ["video","Raw video + PCM"], ["mpeg","MPEG-2 + MP2"]
])
const fmt = (n,digits=0) => n.toLocaleString("en-US",{maximumFractionDigits:digits})
const scaled = (n,units) => {
  const power = Math.max(0, Math.min(units.length-1, Math.floor(Math.log10(n)/3)))
  const v = n/1000**power
  return fmt(v,v>=100 ? 1 : v>=10 ? 2 : 3) + units[power]
}
const bytes = n => scaled(n,[" B"," kB"," MB"," GB"," TB"," PB"])
const params = n => scaled(n,["","k","M","B","T"])
const seconds = n => n<1 ? fmt(1000*n,2)+" ms" : fmt(n,2)+" s"
const ratio = x => fmt(x,x<1 ? 3 : 2)+"×"
const scenario = r => [
  params(r.parameters)+(r.active===r.parameters ? " dense" : " / "+params(r.active)+" active"),
  fmt(r.peak_tflops*r.utilization)+" TFLOP/s", ratio(r.batch_scale)+" batch"
].join(" · ")

function selection(name,phase,route,kind) {
  const match = r => r.name===name && r.phase===phase && r.route===route
  const bySource = new Map(rates.filter(match).map(r=>[r.kind,r]))
  const point = bySource.get(kind)
  const schedules = replays.filter(r=>match(r) && r.kind===kind)
  const sizes = [...new Set(schedules.map(r=>r.contexts_per_request))].sort((a,b)=>a-b)
  const reserve = sizes.map(size=>{
    const traces = schedules.filter(r=>r.contexts_per_request===size)
    const max = key => Math.max(...traces.map(t=>t[key]))
    return {size, first:max("starter_ms"), lead:max("min_lead_ms"), slots:max("min_slots"),
      memory:max("max_ring_bytes"), passes:max("trace_passes"), iterations:max("iterations")}
  })
  const observed=updates.filter(t=>route==="delivery" && t.kind===kind && t.budget===point.targets_update)
  const adjacent=reads.filter(t=>t.kind===kind)
  return {point, bySource, reserve, observed, adjacent}
}

// Between operating points required bandwidth varies as 1 / active weights
// when the FLOP/s budget, phase, yield and sampling policy are held fixed.
function chart(r,width) {
  const compact=width<520
  const left=compact?78:91, right=width-24, top=20, bottom=228
  const start = Math.min(1e8,r.active), end=Math.max(1e10,r.active)
  const at = x => r.source_bytes_s*r.active/x
  const min = Math.min(at(end),r.min_supply_bytes_s)
  const max = Math.max(at(start),r.min_supply_bytes_s)
  const low = Math.floor(Math.log10(min)*2-0.1)/2
  const high = Math.ceil(Math.log10(max)*2+0.1)/2
  const x = p => left+(right-left)*Math.log(p/start)/Math.log(end/start)
  const y = b => bottom-(bottom-top)*(Math.log10(b)-low)/(high-low)
  const line = (a,b,c,d,cls) => '<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" class="'+cls+'"/>'
  const label = (a,b,text,anchor="middle") =>
    '<text x="'+a+'" y="'+b+'" text-anchor="'+anchor+'">'+text+'</text>'
  const parts=[]
  for(let exp=Math.ceil(low); exp<=high; ++exp) {
    const v=10**exp
    parts.push(line(left,y(v),right,y(v),"grid"), label(left-9,y(v)+4,bytes(v)+"/s","end"))
  }
  for (const p of compact ? [1e8,1e9,1e10] : [1e8,2e8,5e8,1e9,2e9,5e9,1e10]) {
    parts.push(line(x(p),top,x(p),bottom,"grid"),label(x(p),bottom+21,params(p)))
  }
  const px=x(r.active), sy=y(r.min_supply_bytes_s), dy=y(r.source_bytes_s)
  parts.push(label((left+right)/2,277,"Active parameters"),
    line(px,top,px,bottom,"guide"), line(left,sy,right,sy,"capacity"),
    line(left,y(at(start)),right,y(at(end)),"demand"),
    '<rect x="'+(px-4.5)+'" y="'+(sy-4.5)+'" width="9" height="9"/>',
    '<circle cx="'+px+'" cy="'+dy+'" r="5"/>')
  return parts.join("")
}

function showRates() {
  const el=id=>document.getElementById(id)
  const set=(id,text)=>{el(id).textContent=text}
  const options=new Map(rates.map(r=>[r.name,r]))
  for (const [name,r] of options) el("model").add(new Option(scenario(r),name))
  for (const [key,label] of sources) el("source").add(new Option(label,key))
  el("model").value=options.has("billion") ? "billion" : options.keys().next().value
  el("source").value="mpeg"
  let active
  const draw=()=>{el("curve").innerHTML=chart(active,el("curve").getBoundingClientRect().width)}
  function row(parent,label,cells,selected=false) {
    const tr=document.createElement("tr")
    if (selected) tr.setAttribute("aria-current","true")
    const th=document.createElement("th")
    th.scope="row"
    th.textContent=label
    tr.append(th)
    for(const cell of cells) tr.insertCell().textContent=cell
    parent.append(tr)
    return tr
  }
  function update() {
    const {point:r,bySource,reserve,observed,adjacent}=selection(...["model","phase","route","source"].map(id=>el(id).value))
    active=r
    const rate=fmt(r.targets_s)
    set("batch",fmt(r.contexts)+" × "+fmt(r.length)+" = "+fmt(r.targets_update)+
      " predictions per update. At "+rate+" predictions/s, the reader has "+seconds(r.seconds_update)+" to prepare each update.")
    set("demand",bytes(r.source_bytes_s)+"/s")
    set("supply",bytes(r.min_supply_bytes_s)+"/s")
    set("margin",ratio(r.min_headroom))
    el("margin").classList.toggle("short",r.min_headroom<1)
    draw()
    const finding=r.headroom<1 ? "Even the mean supply falls short. A deeper queue only delays starvation." :
      r.min_headroom<1 ? "Mean supply is sufficient, but at least one observed pass falls short." :
      "All five passes meet the sustained rate."
    set("comparison",sources.get(r.kind)+" at "+params(r.active)+" active parameters. "+finding)
    const k=r.min_windows_slowest
    set("reuse",k ? "Charging the slowest full pass, the smallest adequate cap is "+fmt(k)+" window"+
      (k===1?"":"s")+" of up to "+fmt(r.length)+" targets per document. Shorter tapes contribute only their actual targets." :
      "Even consuming every target from the slowest full pass would supply too few targets per second.")
    el("observed").hidden=!observed.length
    if (observed.length) {
      const times=observed.map(t=>t.first_100_ms)
      set("observed","In the measured runs, the reader delivered the first 100 updates of this size in "+
        seconds(Math.min(...times)/1000)+" to "+seconds(Math.max(...times)/1000)+
        ", including startup. The consumer checked the IDs and scopes immediately, with no model running.")
    }
    el("spans").hidden=adjacent.length<2
    el("adjacent").replaceChildren()
    if (adjacent.length>1) {
      set("span-demand","The current phase needs "+rate+" targets/s. Each longer read supplies successive 1,024-target windows of the same document. Values below come from five timed passes per read size.")
      for (const t of adjacent) {
        const margin=t.min_targets_s/r.targets_s
        const tr=row(el("adjacent"),fmt(t.targets_per_read),[fmt(t.targets_s),fmt(t.min_targets_s),
          fmt(t.max_targets_s),ratio(margin)])
        tr.lastElementChild.classList.toggle("short",margin<1)
      }
    }
    set("cost","The model budget allows "+seconds(r.seconds_update)+". The reader times below average the cost of processing a document across all the targets used from it.")
    el("table").replaceChildren()
    for (const [key,label] of sources) {
      const s=bySource.get(key)
      const tr=row(el("table"),label,[fmt(s.bytes_target,3),bytes(s.source_bytes_update),
        seconds(s.source_ms_update/1000),bytes(s.source_bytes_s)+"/s",bytes(s.supply_bytes_s)+"/s",
        ratio(s.min_headroom)],key===r.kind)
      tr.lastElementChild.classList.toggle("short",s.min_headroom<1)
    }
    el("queue").hidden=!reserve.length
    if (!reserve.length) return
    set("timing","Over "+fmt(reserve[0].iterations)+" projected updates, a single "+fmt(r.length)+
      "-target window is due every "+seconds(r.length/r.targets_s)+". Each column shows its largest value over five replays for "+sources.get(r.kind)+".")
    el("reserve").replaceChildren()
    for (const q of reserve) {
      row(el("reserve"),q.size===r.contexts ? "Whole update" : fmt(q.size)+(q.size===1?" context":" contexts"),
        [seconds(q.first/1000),seconds(q.lead/1000),fmt(q.slots),bytes(q.memory),fmt(q.passes)])
    }
    set("caveat",(r.min_headroom<1 ? "A finite startup reserve cannot cover this deficit indefinitely. " : "")+
      "Additional passes repeat the observed cadence. The slot count covers output windows only. In-flight source files, retained tapes and transform scratch take additional space.")
  }
  el("choices").addEventListener("change",update)
  update()
  new ResizeObserver(draw).observe(el("curve"))
}
