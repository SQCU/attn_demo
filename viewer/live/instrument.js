/* Two renderers share the exact GL instrument. Coarse playback inherits all
   previously committed effects at the opening of the current release. */
let prism=false, synth, gains, chirp, band, fps=50, hz=16000, ns=320
const stages={}
async function openInstrument(asset){
 if(!asset)return
 prism=true
 fps=60
 hz=48000
 ns=800
 document.body.classList.add("rich")
 $("scopeNote").hidden=$("scopeDetail").hidden=false
 const io={fd_close:()=>8,fd_seek:()=>8,fd_write:()=>8}
 const result=await WebAssembly.instantiate(decode(asset.synth),{wasi_snapshot_preview1:io})
 synth=result.instance.exports
 synth._initialize()
 gains=asset.gains
 chirp=new Int16Array(decode(asset.chirp).buffer)
 band=new Int16Array(decode(asset.band).buffer)
 for(const id of ["source","receiver"])stages[id]=new Stage3D($(id),asset.glsl)
 text("intro","The GPT predicts program instructions. The synth and shader turn each score tick into 800 stereo sample pairs and one RGB frame. Neither preview decodes field coefficients. Each completed pass inherits the earlier audio tails and camera motion.")
 text("format","PRISM · IN01 · 60 Hz · 48 kHz stereo · 1080p master")
 text("title","Prism stream inspector")
 document.title="Prism · IN01"
 $("expand").hidden=false
 $("expand").onclick=()=>{
  const canvas=$("receiver")
  if(ui.t>=view.bytes[ui.cut][1])return
  if(canvas.requestFullscreen)canvas.requestFullscreen()
  else canvas.webkitRequestFullscreen?.()
 }
 document.onfullscreenchange=()=>{
  stages.receiver.resize(Boolean(document.fullscreenElement))
  state()
 }
}
function playScore(record){
 const a=synth,n=record.trace.length,stride=2*ns
 const memory=[]
 function alloc(size){
  const p=a.malloc(size)
  if(!p)throw new Error("Audio allocation failed")
  memory.push(p)
  return p
 }
 const ctx=a.prism_create(record.digits[0][5])
 try{
  const complete=alloc(n*16),coarse=alloc(n*16),trace=alloc(n*24),signal=alloc(n*stride*2),blank=alloc(n*stride*2)
  const pcm=[alloc(n*stride*4),alloc(n*stride*4)],motion=[alloc(n*128),alloc(n*128)]
  const b=a.memory.buffer
  const score=new Int8Array(b,complete,n*16)
  score.set(record.events.flat())
  const simple=new Int8Array(b,coarse,n*16)
  simple.set(score)
  const packet=new Int16Array(b,signal,n*stride)
  new Int16Array(b,blank,n*stride).fill(0)
  new Int32Array(b,trace,n*6).set(record.trace.flat())
  for(let t=0;t<n;t++){
   simple.fill(0,t*16+10,t*16+16)
   const gain=gains[record.events[t][14]]
   for(let i=0;i<stride;i++)packet[t*stride+i]=gain*chirp[i]
  }
  let t=0
  for(const length of record.lengths){
   const fork=a.prism_copy(ctx)
   a.prism_render(fork,length,coarse+t*16,trace+t*24,blank+t*stride*2,pcm[0]+t*stride*4,motion[0]+t*128)
   a.prism_destroy(fork)
   a.prism_render(ctx,length,complete+t*16,trace+t*24,signal+t*stride*2,pcm[1]+t*stride*4,motion[1]+t*128)
   t+=length
  }
  return {sound:pcm.map(p=>new Int32Array(a.memory.buffer,p,n*stride).slice()),
          motion:motion.map(p=>new Float32Array(a.memory.buffer,p,n*32).slice()),events:record.events}
 }finally{
  a.prism_destroy(ctx)
  for(const p of memory)a.free(p)
 }
}
class Stage3D{
 constructor(el,source){
  this.el=el
  this.resize(false)
  const gl=this.gl=el.getContext("webgl2",{antialias:false,depth:false,alpha:false,preserveDrawingBuffer:true})
  if(!gl)throw new Error("Prism needs WebGL 2. Open this file in Chrome or Safari with graphics acceleration.")
  const shader=(type,text)=>{
   const obj=gl.createShader(type)
   gl.shaderSource(obj,"#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n"+text)
   gl.compileShader(obj)
   if(!gl.getShaderParameter(obj,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(obj))
   return obj
  }
  const prog=gl.createProgram()
  gl.attachShader(prog,shader(gl.VERTEX_SHADER,"void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));gl_Position=vec4(p*2.-1.,0.,1.);}"))
  gl.attachShader(prog,shader(gl.FRAGMENT_SHADER,source))
  gl.linkProgram(prog)
  if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(prog))
  gl.useProgram(prog)
  this.resolution=gl.getUniformLocation(prog,"resolution")
  this.scene=gl.getUniformLocation(prog,"scene[0]")
  gl.uniform1i(gl.getUniformLocation(prog,"instrument"),0)
  gl.bindTexture(gl.TEXTURE_2D,gl.createTexture())
  gl.texImage2D(gl.TEXTURE_2D,0,gl.R32F,32,32,0,gl.RED,gl.FLOAT,null)
  for(const v of [gl.TEXTURE_MAG_FILTER,gl.TEXTURE_MIN_FILTER])gl.texParameteri(gl.TEXTURE_2D,v,gl.NEAREST)
  for(const v of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,v,gl.CLAMP_TO_EDGE)
  gl.disable(gl.DITHER)
  this.packet=new Float32Array(1024)
 }
 resize(full){
  this.el.width=full?1920:640
  this.el.height=full?1080:360
 }
 draw(media,t,detail){
  const gl=this.gl
  gl.viewport(0,0,this.el.width,this.el.height)
  gl.uniform2f(this.resolution,this.el.width,this.el.height)
  gl.uniform4fv(this.scene,media.motion[detail].subarray(t*32,t*32+32))
  const v=detail?gains[media.events[t][15]]:0
  for(let i=0;i<1024;i++)this.packet[i]=v*band[i]/512
  gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,32,32,gl.RED,gl.FLOAT,this.packet)
  gl.drawArrays(gl.TRIANGLES,0,3)
 }
}
