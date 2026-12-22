// Display the recorded native reader state. The byte tape is a reference.
const element = id => document.getElementById(id)
function tsv(text) {
  const [keys, ...lines] = text.trim().split("\n").map(line => line.split("\t"))
  return lines.map(line => Object.fromEntries(keys.map((k,i) => [k,line[i]])))
}
const rows = tsv(observationTSV)
const record = element("record"), pos = element("pos")
const tips = {
  "presence-31": "Each occupied port implies +1. At the second staged cut, three values have committed in two bytes. Switch to the shifted pair at this cut. Only the last level changes.",
  "presence-55": "The last pair moved from positions 0 and 1 to 1 and 2. The first two staged cuts stay identical. The whole-support reader sees the change by its first complete level.",
  "measured-214": "Stop after one byte, then two. In the staged record, 01 selects the root and 00 records a measured zero. An absent root would end that level with just 00.",
  "implicit": "At the first whole-support byte, 03 selects all three sections. The root count is then forced. The next question concerns level 1. In the staged stream the root is still optional at the opening question.",
  "shuffled": "The physical program counters moved. Their permutation changes the declaration and the absolute offsets. The instruction bodies and their relative cuts agree with the implicit program."
}
const byMode = mode => rows.filter(r => r.name === record.value && r.mode === mode)
const modes = ["staged","whole"]
const panes = modes.map((mode,i) => {
  const box = element("pane").content.firstElementChild.cloneNode(true)
  box.querySelector("h2").textContent = i ? "Whole support" : "Staged support"
  element("compare").append(box)
  return box
})
function jump(n) {
  pos.value = n
  render()
}
function button(text,n) {
  const b = document.createElement("button")
  b.textContent = text
  b.onclick = () => jump(n)
  return b
}
function load() {
  const staged = byMode("staged")
  pos.max = staged.length-1
  const levels = element("levels")
  levels.replaceChildren()
  for (const r of staged.slice(1)) {
    if (r.stages === staged[r.offset-1].stages) continue
    const b = button("Level " + (r.stages-1),r.offset)
    b.dataset.offset = r.offset
    levels.append(b)
  }
  element("tip").textContent = tips[record.value]
  render()
}
function cell(v) {
  const item = document.createElement("b")
  const [kind,label,title] = ({
    "?":["held","?","Placement group pending"],
    ".":["empty","·","Absent"],
    "*":["placed","◇","Occupied, awaiting value"]
  })[v] || ["value",v,"Committed value " + v]
  item.className = kind
  item.textContent = label
  item.title = title
  item.setAttribute("aria-label",title)
  return item
}
function nextField(r) {
  if (r.scope === "-") return "Complete"
  if (r.scope === "sections") return "Section " + r.operation
  if (r.scope === "value") return "L" + r.owner + " · site " + r.anchor + " · " + r.operation
  return "L" + r.owner + " · site " + r.operation
}
function display(box,r) {
  const pick = selector => box.querySelector(selector)
  pick("a").href = r.name+"-"+r.mode+".cl"
  const n = Number(r.offset)
  const bytes = r.body.split(" ").map((hex,i) => {
    const b = button(hex,i+1)
    b.className = i>=n ? "later" : i===n-1 ? "current" : ""
    b.title = "Body byte " + (i+1) + (i>=n ? " · unread" : " · received")
    b.setAttribute("aria-label",b.title+" · "+hex)
    return b
  })
  pick(".bytes").replaceChildren(...bytes)
  pick(".caption").textContent = r.header+" header + "+n+" body = "+(Number(r.header)+n)+" bytes"
  pick(".cells").replaceChildren(...[r.root,r.middle,r.leaves].map((level,index) => {
    const strip = document.createElement("div")
    strip.className = "level"
    strip.setAttribute("aria-label","Level "+index)
    strip.append(...level.split(",").map(cell))
    return strip
  }))
  pick(".next").textContent = nextField(r)
  pick(".choices").textContent = r.choices === "-" ? "—" : r.choices
  pick(".serial").textContent = r.serial
  pick(".silent").textContent = r.silent
}
function render() {
  const n = Number(pos.value)
  element("counter").textContent = n + " / " + pos.max
  element("back").disabled = n === 0
  element("advance").disabled = n === Number(pos.max)
  for (const b of element("levels").children) b.setAttribute("aria-pressed",b.dataset.offset===pos.value)
  modes.forEach((mode,i) => display(panes[i],byMode(mode)[n]))
}
record.onchange = load
pos.oninput = render
element("back").onclick = () => jump(Number(pos.value)-1)
element("advance").onclick = () => jump(Number(pos.value)+1)
load()

const movie = element("movie"), player = document.querySelector("video")
const format = x => Number(x).toLocaleString("en-US")
const grids = tsv(spatialTSV.grids)
const dimension = row => row.spatialX+" × "+row.spatialY
movie.replaceChildren(...grids.map(row => new Option("Level "+row.level+" · "+dimension(row),"cut"+row.level)),
                      movie.querySelector('[value="time"]'))
movie.value = "cut7"
function movieFacts() {
  const facts = element("facts")
  facts.replaceChildren()
  element("compareLevel").hidden = movie.value==="time"
  if (movie.value === "time") {
    facts.textContent = "The edited wire shares 40,948 initial bytes with the full one. All pixels match inside the interval. There are 1,681,514 changed pixel positions elsewhere across the movie."
  } else {
    const row = grids[movie.selectedIndex]
    const title = document.createElement("strong")
    title.textContent = format(row.stop)+" bytes received"
    const counts = document.createElement("dl")
    for (const [k,v] of [["Image values",row.I],["Motion values",row.M],["Audio values",row.A]]) {
      const key = document.createElement("dt"), value = document.createElement("dd")
      key.textContent = k
      value.textContent = format(v)
      counts.append(key,value)
    }
    facts.append(title,counts)
  }
  element("saveMovie").href = "movie/"+movie.value+".mp4"
}
movie.onchange = () => {
  const t = player.currentTime
  const playing = !player.paused
  movieFacts()
  player.onloadedmetadata = () => {
    player.currentTime = Math.min(t,player.duration)
    if (playing) player.play().catch(() => player.pause())
  }
  player.src = element("saveMovie").href
}
movieFacts()
