// Observations are exported on the media worker. A local file viewer only
// selects decoded frames, measured differences and actual address traces.
{
  const put = (id, value) => { element(id).textContent = value }
  const level = element("spatialLevel"), ref = element("reference"), term = element("term")
  const picture = (id,name) => { element(id).src = "atoms/"+name+".png" }
  const matches = q => Array.from(document.querySelectorAll(q))
  const sign = x => x>0 ? "+"+x : String(x).replace("-","−")
  function compare() {
    const d = Number(level.value), row = grids[d]
    put("depthNumber",d)
    picture("movieFrame","movie-"+d)
    put("movieSize","Movie L"+d+" · "+dimension(row)+" spatial positions")
    element("refFrame").classList.toggle("reduced",ref.value==="jp2")
    if (ref.value==="jp2") {
      const k = Math.max(4,d)
      picture("refFrame","jp2-"+(k-4))
      put("refSize","OpenJPEG · "+dimension(grids[k])+" pixels")
      put("refNote",(d<4 ? "The coarsest available reduction is 16 × 10. " : "")+
          "OpenJPEG used five decompositions. The reference decoder read the full still file at reduced or native resolution. Reduced images are enlarged here with nearest-neighbor display.")
    } else if (ref.value==="dc") {
      picture("refFrame","dc-only")
      put("refSize","Progressive JPEG · 64 × 40 luma DC")
      put("refNote","The first libjpeg-turbo scan carries DC at reduced precision. Each 8 × 8 luma block has one DC position. Each chroma plane has a 32 × 20 block grid.")
    } else {
      picture("refFrame","source")
      put("refSize","Source · 512 × 320 RGB")
      put("refNote","The source frame was decoded directly from the archived input video. The two still encoders received its exact RGB bytes.")
    }
    for (const b of matches("[data-level]")) {
      b.setAttribute("aria-pressed",b.dataset.level===level.value && (!b.dataset.ref || ref.value===b.dataset.ref))
    }
    const share = 100*row.mBytes/row.stop
    const mark = document.createElement("div")
    mark.style.width = share+"%"
    element("allocation").replaceChildren(mark)
    put("allocationNote",format(row.stop)+" bytes through L"+d+" · "+format(row.mBytes)+
        " motion ("+share.toFixed(1)+"%) · "+format(row.iBytes)+" appearance · "+format(row.aBytes)+
        " audio · "+format(row.controlBytes)+" support and header. Temporal grid "+row.windows+
        " of 9 window coordinates and "+row.bins+" of 16 frequency bins.")
  }
  level.oninput = compare
  ref.onchange = compare
  element("compareLevel").onclick = () => {
    level.value = Math.min(9,movie.selectedIndex)
    compare()
  }
  for (const b of matches("[data-level]")) b.onclick = () => {
    level.value = b.dataset.level
    if (b.dataset.ref) ref.value = b.dataset.ref
    compare()
  }
  compare()

  const responses = tsv(spatialTSV.response), geometry = tsv(spatialTSV.geometry)
  const cells = tsv(spatialTSV.cells), traces = tsv(spatialTSV.traces)
  function svg(tag, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg",tag)
    for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v)
    return node
  }
  function map(id) {
    const chart = element("delta")
    chart.replaceChildren()
    for (const c of cells.filter(v=>v.id===id)) {
      const x=+c.x0, y=+c.y0, w=c.x1-x, h=c.y1-y, v=+c.delta
      const fill = v>0 ? "#026b5e" : v<0 ? "#ae4819" : "#e4e9e5"
      const label = svg("text",{x:x+w/2,y:y+h/2,fill:v ? "#fff" : "#627171"})
      label.textContent=sign(v)
      chart.append(svg("rect",{x,y,width:w,height:h,fill,stroke:"#f7f7f2","stroke-width":1.25}),label)
    }
  }
  function history(r) {
    const plot = element("tracePlot"), obs = traces.find(row=>row.id===r.id)
    const samples = Array.from({length:144},(_,i)=>Number(obs["f"+i]))
    const maximum = Math.max(1,...samples.map(Math.abs))
    const bars = samples.map((z,i)=>{
      const magnitude = 22*Math.abs(z)/maximum
      const h = svg("rect",{x:5*i,width:4,height:magnitude || 1,
        y: z>0 ? 27-magnitude : 27,fill:z ? z>0 ? "#026b5e":"#ae4819" : "#83908b"})
      const title = svg("title",{})
      title.textContent = "Frame "+i+" · "+sign(z)
      h.append(title)
      return h
    })
    plot.replaceChildren(...bars,svg("rect",{x:134.5,y:1,width:5,height:52,fill:"none",stroke:"#172f32"}))
    put("traceCaption","Blue difference at pixel (y, x) = ("+obs.y+", "+obs.x+
        ") across 144 instants. Range "+sign(Math.min(...samples))+" to "+sign(Math.max(...samples))+
        ". The outline marks frame 27.")
  }
  function detail() {
    const r = responses[term.selectedIndex]
    const motion = r.id.startsWith("M")
    for (const b of matches("[data-term]")) b.setAttribute("aria-pressed",b.dataset.term===r.id)
    picture("withTerm","movie-"+r.level)
    picture("withoutTerm",r.id)
    map(r.id)
    const same = geometry.find(v=>v.y===r.y && v.x===r.x)
    const where = "rows ["+r.y0+", "+r.y1+"), columns ["+r.x0+", "+r.x1+")"
    const affected = Number(r.positive)+Number(r.negative)
    const summary = format(affected)+" pixels change within "+where+
      ". "+format(r.positive)+" increase and "+format(r.negative)+" decrease when the term is present."
    put("footprint",summary+" Across all frames, "+format(r.outsideAll)+" changes fall outside the declared spatial support.")
    const meta = [
      ["Original value bytes","["+r.start+", "+r.stop+") · "+r.hex.match(/../g).join(" ")],
      ["Signed integer",format(r.q)+" · blue "+r.part],
      ["Spatial support",format(r.support)+" pixels"]
    ]
    if (motion) {
      meta.push(["Window coordinate and signed bin",r.window+" · "+sign(+r.bin)])
    } else {
      const parent = same.relation==="root" ? "Root" : "("+same.parentY+", "+same.parentX+") at L"+same.parentLevel+
        (same.relation==="equal" ? " · same footprint" : " · larger footprint")
      meta.push(["Enclosing address",parent])
    }
    element("termData").replaceChildren(...meta.flatMap(([k,v])=>{
      const dt = document.createElement("dt"), dd = document.createElement("dd")
      dt.textContent=k
      dd.textContent=v
      return [dt,dd]
    }))
    history(r)
    element("saveTerm").href = "atoms/"+r.id+".cl"
  }
  for (const r of responses) {
    const label = (r.id.startsWith("M") ? "Motion" : "Image")+" · L"+r.level+" · ("+r.y+", "+r.x+")"
    term.add(new Option(label,r.id))
  }
  for (const b of matches("[data-term]")) b.onclick = () => {
    term.value = b.dataset.term
    detail()
  }
  term.value = "I-1-1-1"
  term.onchange = detail
  detail()
}
