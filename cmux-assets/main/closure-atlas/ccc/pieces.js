"use strict"
const cases = {
  payload: ["words","changed","Only the payload changes. Both strings occupy the same 24 of 25 sites. Their literal support bytes are identical."],
  support: ["words","hole","Three more sites become empty. The support describes the larger gap. No value ID stands in for a missing character."],
  label: ["words","octets","The source bytes stay fixed. The type changes in the header. Both declarations induce the same support. Only the text type requests word marking."],
  seam: ["joined","split","Both recover the same ten bytes. The second declaration ends a leaf after byte 5. The dictionary must make both decisions separately."],
  vm: ["add","const","The implicit interpreter calls the same five instructions by path. Its final register after five ticks changes from 13 to 158. The instruction value carries the distinction."],
  width: ["short","long","The same two sites are occupied in a domain of 2⁴⁸. Longer integers take more wire bytes. The first 111 bytes remain identical."],
  blank: ["long","silent","No occupied coefficient remains. Only the support decision and the header travel. The receiver still knows the domain."],
  meta: ["silent","void","Both bodies are empty. The second declaration omits two metadata exceptions as well. The declared extent survives."]
}
const names = {
  words:"Token NASA WiFi␀abc 12345", changed:"Scope VOID CODE␀def 67890",
  hole:"Token NASA WiFi␀␀␀␀ 12345", octets:"Same input as bytes",
  joined:"tokenizers",split:"token | izers",add:"ADD 1",const:"CONST 1",
  short:"Values 1, 2",long:"Values −511, 32767",silent:"Empty body",void:"Empty body and field"
}
const titles = {header_support:"Header and edit locations",header_values:"Header exceptions",support:"Section support"}
const wordCases = new Set(["words","changed","hole","joined","split"])
const pair = document.querySelector("#pair")
const method = document.querySelector("#method")
const rows = cccExamples.map(line=>{
  const [name,m,exact,role,offset,hex,trace] = line.split("\t")
  return {name,m,exact,role,offset,hex,tokens:trace.split(",").map(t=>t.split("="))}
})
function el(tag,text,cls) {
  const node = document.createElement(tag)
  if (text!==undefined) node.textContent = text
  if (cls) node.className = cls
  return node
}
function showWord(hex,marked) {
  return hex.match(/../g).map(h=>{
    const b = parseInt(h,16)
    if (marked && b>=245 && b<=248) return ["^","$","↑","⇪"][b-245]
    return b===32 ? "␠" : String.fromCharCode(b)
  }).join("")
}
function card(target,name,other) {
  const record = rows.filter(r=>r.name===name && r.m===method.value)
  const reference = rows.filter(r=>r.name===other && r.m===method.value)
  const controls = record.filter(r=>!r.role.startsWith("value"))
  const n = controls.reduce((k,r)=>k+r.tokens.length,0)
  const total = record.reduce((k,r)=>k+r.tokens.length,0)
  const exact = record.length && record.every(r=>r.exact==="1")
  const note = n+" control IDs · "+(total-n)+" value IDs · "+(exact?"exact inverse":"incomplete")
  const slide = document.querySelector(target)
  slide.replaceChildren(el("h2",names[name]),el("p",note,"result"))
  for (const [index,r] of record.entries()) {
    const row = el("section",undefined,r.role)
    const label = titles[r.role] || "Value leaf "+r.role.split("-")[1]
    const same = reference[index]?.role===r.role && reference[index].hex===r.hex
    const heading = el("h3",label)
    heading.append(el("span",same?"Same wire bytes":"Different wire bytes",same?"":"changed"))
    row.append(heading)
    if (r.role.startsWith("value")) {
      const tiles = el("div",undefined,"tiles")
      for (const [id,hex] of r.tokens) {
        const word = wordCases.has(name) ? showWord(hex,r.m.startsWith("land")) : hex
        const tile = el("span",word)
        tile.append(el("i",id))
        tiles.append(tile)
      }
      row.append(tiles,el("p","Wire @ "+r.offset+" · "+r.hex.match(/../g).join(" "),"details"))
    } else {
      row.append(el("code",r.hex.match(/../g).join(" "),"raw"))
    }
    slide.append(row)
  }
}
function update(){
  const [a,b,description] = cases[pair.value]
  document.querySelector("#finding").textContent = description
  card("#left",a,b)
  card("#right",b,a)
}
pair.addEventListener("change",update)
method.addEventListener("change",update)
update()
