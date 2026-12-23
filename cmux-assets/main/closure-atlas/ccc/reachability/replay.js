'use strict'
const el = id => document.getElementById(id)
const number = n => n.toLocaleString('en-US')
const width = 512, height = 320, pitch = width * height * 3
const frames = 7, end = frames * pitch, samples = 6720
const cycle = frames * 20
const full = views.find(v => v[0] === '9')
const cache = new Map()
let original, selected, choice, url, epoch, playing = false, sound = false
let audio, node, voiceEpoch, pending = 0
let tick = 0

async function unpack(v) {
  const packed = atob(v[5])
  const bytes = Uint8Array.from(packed, c => c.charCodeAt(0))
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
  const data = await new Response(stream).arrayBuffer()
  if (data.byteLength !== end + 4 * samples) throw Error('Incomplete audiovisual capture')
  return {rgb:new Uint8Array(data, 0, end), pcm:new Int16Array(data, end), data}
}
function load(v) {
  if (!cache.has(v)) cache.set(v, unpack(v))
  return cache.get(v)
}
function counts() {
  let outside=0, inside=0, pcm=0
  for(let j=0; j<end; ++j) {
    if (original.rgb[j] === selected.rgb[j]) continue
    const px = Math.floor((j%pitch)/3)
    const x=px%width, y=Math.floor(px/width)
    if (x>=128 && x<384 && y>=80 && y<240) inside++
    else outside++
  }
  for (let j=0; j<selected.pcm.length; ++j)
    if (selected.pcm[j] !== original.pcm[j]) pcm++
  return {inside, outside, pcm, placement:choice[2], occupied:choice[3]}
}
function panel(id) {
  const c = el(id).getContext('2d', {alpha:false})
  const pixels = c.createImageData(width,height)
  const dst = pixels.data
  for (let j=3; j<dst.length; j+=4) dst[j]=255
  return (rgb, t) => {
    for (let j=t*pitch, k=0; k<dst.length; k+=4) {
      dst[k]=rgb[j++]
      dst[k+1]=rgb[j++]
      dst[k+2]=rgb[j++]
    }
    c.putImageData(pixels,0,0)
  }
}
const left = panel('source'), right = panel('result')
function wave(id, pcm) {
  const c = el(id).getContext('2d')
  const w=c.canvas.width, h=c.canvas.height
  c.clearRect(0,0,w,h)
  c.fillStyle='#c9d9d1'
  c.fillRect(w*tick/frames,0,w/frames,h)
  c.fillStyle='#7c9c91'
  c.fillRect(0,h/4,w,1)
  c.fillRect(0,3*h/4,w,1)
  c.fillStyle='#006657'
  for (let ch=0; ch<2; ++ch) {
    const center=(2*ch+1)*h/4
    for (let i=0; i<w; ++i) {
      let lo=32768, hi=-32768
      for (let j=Math.floor(i*samples/w); j<Math.floor((i+1)*samples/w); ++j) {
        lo=Math.min(lo,pcm[2*j+ch])
        hi=Math.max(hi,pcm[2*j+ch])
      }
      c.fillRect(i,center-hi*h/131072,1,Math.max(1,(hi-lo)*h/131072))
    }
  }
}
function show(t) {
  tick=t
  el('tick').value=t
  el('poll').textContent=(t+1)+' / 7'
  if (!selected) return
  el('permalink').href='?view='+choice[0]+'&poll='+(t+1)
  left(original.rgb,t)
  right(selected.rgb,t)
  wave('a',original.pcm)
  wave('b',selected.pcm)
}
function silence() {
  if (node) {node.stop();node.disconnect();node=null}
}
function start() {
  silence()
  epoch=performance.now()-20*tick
  if (!sound) return
  const buffer=audio.createBuffer(2,samples,48000)
  for (let ch=0; ch<2; ++ch) {
    const values=buffer.getChannelData(ch)
    for (let i=0; i<samples; ++i) values[i]=selected.pcm[2*i+ch]/32768
  }
  node=audio.createBufferSource()
  node.buffer=buffer
  node.loop=true
  node.connect(audio.destination)
  voiceEpoch=audio.currentTime-tick/50
  node.start(0,tick/50)
}
function animate() {
  if (!playing) return
  const ms=node ? 1000*(audio.currentTime-voiceEpoch) : performance.now()-epoch
  const now=Math.floor((Math.max(0,ms)%cycle)/20)
  if (tick!==now) show(now)
  requestAnimationFrame(animate)
}
function play(on) {
  if (playing===on) return
  playing=on
  if (on) {start(); requestAnimationFrame(animate)}
  else silence()
  el('run').textContent=on?'Pause':'Loop 140 ms'
}
function outline() {
  el('box').hidden=choice?.[0]!=='beam' || !el('edge').checked
}
async function choose(key) {
  const stamp=++pending
  const next=views.find(v=>v[0]===key)
  const [source,cut]=await Promise.all([load(full),load(next)])
  if (stamp!==pending) return
  original=source
  selected=cut
  choice=next
  const beam=key==='beam'
  el('title').textContent=beam?'Protected center':'Depth '+key
  el('count').textContent=number(next[1])+' IDs'
  el('depth').textContent=beam?'5 + region':key
  el('outline').hidden=!beam
  el('region').setAttribute('aria-pressed',String(beam))
  el('uniform').setAttribute('aria-pressed',String(!beam))
  el('wholePath').setAttribute('aria-pressed',String(next===full))
  el('partPath').setAttribute('aria-pressed',String(beam))
  outline()
  show(tick)
  if (playing) start()
  const totals=counts()
  for (const [k,n] of Object.entries(totals)) el(k).textContent=number(n)
  el('run').disabled=el('sound').disabled=false
  el('what').textContent=beam?
    'The center retains every channel at every poll. This tape uses 4,407 fewer IDs than depth 8.':
    next===full?'The complete ID sequence recovers every RGB and PCM byte.':
    'The first '+number(next[1])+' IDs retain all seven polls. '+(totals.pcm?'The waveform still differs.':'The waveform is already exact.')
  if (url) URL.revokeObjectURL(url)
  url=URL.createObjectURL(new Blob([cut.data],{type:'application/octet-stream'}))
  el('save').href=url
  el('save').download='polls-'+key+'.av'
  el('command').textContent=beam||next===full?
    'ccc_codec --u16 live mingram.ccv '+(beam?'selection':'recording')+'.u16 output.av':
    'cp recording.u16 cut.u16\ntruncate -s '+(2*next[1])+' cut.u16\nccc_codec --u16 prefix mingram.ccv cut.u16 output.av'
  el('hash').textContent='Output SHA-256  '+next[4]
  document.body.dataset.view=key
}
function error(e) { el('what').textContent='Unable to open the local replay. '+e.message }
function select(key) { choose(key).catch(error) }
el('cut').oninput=()=>select(el('cut').value)
el('uniform').onclick=()=>select(el('cut').value)
el('region').onclick=()=>select('beam')
function navigate(key) {
  if (key!=='beam') el('cut').value=key
  select(key)
  el('screen').scrollIntoView({block:'center'})
}
el('wholePath').onclick=()=>navigate('9')
el('partPath').onclick=()=>navigate('beam')
el('edge').onchange=outline
el('tick').oninput=()=>{play(false);show(+el('tick').value)}
el('run').onclick=()=>play(!playing)
el('sound').onclick=async ()=>{
  try {
    if (!audio) audio=new AudioContext()
    await audio.resume()
    sound=!sound
    el('sound').setAttribute('aria-pressed',String(sound))
    el('sound').textContent=sound?'Mute':'Listen'
    if (playing) start()
    else if (sound) play(true)
  } catch (e) {error(e)}
}
document.addEventListener('visibilitychange',()=>{if (document.hidden) play(false)})
const options=new URLSearchParams(location.search)
const view=options.get('view')
const initial=views.some(row=>row[0]===view)?view:el('cut').value
if (initial!=='beam') el('cut').value=initial
const poll=Number(options.get('poll'))
if (Number.isInteger(poll) && poll>=1 && poll<=frames) tick=poll-1
select(initial)
