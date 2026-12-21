/** Capture the interactive receiver in use, including the actual audio and
 * visual clocks. Browser automation is only a consumer of this document. */
import { mkdir, writeFile } from "node:fs/promises"
import { join } from "node:path"
import { pathToFileURL } from "node:url"

const [input, destination]=process.argv.slice(2)
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||"playwright")
const browser=await chromium.launch({channel:"chrome",headless:true})
const page=await browser.newPage({viewport:{width:1440,height:1080}})
const issues=[]
page.on("pageerror",e=>issues.push(e.message))
await mkdir(destination,{recursive:true})
const receipts=[]
async function pose(name){
 await page.screenshot({path:join(destination,name+".png"),fullPage:true})
 const status=await page.evaluate(async()=>{
   const result={clock:document.getElementById("clock").textContent,
     client:[innerWidth,innerHeight], content:[document.documentElement.scrollWidth,document.documentElement.scrollHeight],
     program:example.episode, profile:data.profile, schedule:ui.schedule, cut:ui.cut, path:ui.path,
     tick:ui.t, played:context?.currentTime||0, checkpoint:ui.model,
     perplexity:document.getElementById("ppl").textContent, index:ui.selected,
     receipt:view.proof, overflow:[...document.querySelectorAll("button,output")].filter(el=>el.offsetParent&&el.scrollWidth>el.clientWidth+1).map(el=>el.innerText)}
   if(prism){
     const hash=await crypto.subtle.digest("SHA-256",media.sound[1])
     result.preview_pcm=Array.from(new Uint8Array(hash)).map(v=>v.toString(16).padStart(2,"0")).join("")
     result.browser_graphics=stages.receiver.gl.getParameter(stages.receiver.gl.VERSION)
     result.browser_audio_channels=media.sound[1].length/(example.ticks*ns)
   }
   return result
 })
 receipts.push({name,...status})
 console.log(name,status.client,status.program,status.tick,status.overflow)
}
try{
 await page.goto(input.startsWith("http:")?input:pathToFileURL(input).href)
 await page.waitForSelector("#app:not([hidden])")
 await pose("recording")
 await page.click("#coarse")
 await pose("coarse")
 await page.click("#nextView")
 await page.click("#all")
 await page.selectOption("#machine","1")
 await page.click("[data-k=low]")
 await page.selectOption("#path","coarse")
 await page.click("#play")
 await page.waitForFunction("ui.t>=18")
 await page.click("#play")
 await pose("continuation")
 await page.click("[data-k=legal]")
 await page.click("[data-k=high]")
 await page.selectOption("#machine","2")
 await page.selectOption("#path","partial")
 await page.locator("#cut").evaluate(el=>{el.value=view.cut;el.dispatchEvent(new Event("input"))})
 await pose("fragment")
 await page.setViewportSize({width:390,height:844})
 await page.click("#all")
 await pose("narrow")
 if(input.startsWith("http:")){
   await page.setViewportSize({width:1440,height:1080})
   await page.selectOption("#path","reference")
   await page.click("#coarse")
   await page.click("#pull")
   await page.waitForFunction('ui.path==="custom" || !document.getElementById("error").hidden')
   await pose("live")
 }
}finally{
 await writeFile(join(destination,"playback.json"),JSON.stringify({receipts,issues},null,2)+"\n")
 await browser.close()
}
