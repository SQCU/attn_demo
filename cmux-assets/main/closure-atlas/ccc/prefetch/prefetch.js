// The native reducer emits [rate, announced rate, admitted K, margin ms,
// cumulative wait ms] for every page. The chart only selects and formats.
const comparisons = {
  change: {names:["vary","lead"], labels:["No notice","12 pages ahead"], focus:70,
    text:"The faster interval starts at page 64. Advance notice lets the reader build its reserve during the slower interval. Both runs make nearly the same number of reads."},
  depth: {names:["sixteen","thirtytwo","sixtyfour"], labels:["16 pages","32 pages","64 pages"], focus:150,
    text:"With 16 pages the delays continue through the run. At 32 and 64 pages, waits end near the start. Repeated documents can share a read while their requests are still pending."},
  plain: {names:["double","deep"], labels:["2 pages","64 pages"], focus:162,
    text:"A separate read for each draw keeps the tokenizer below sustained demand. The two wait curves almost coincide even though the second queue has 32 times the capacity."},
  burst: {names:["shallow","burst"], labels:["32 pages","Adaptive"], focus:808,
    text:"Each update consumes 829 pages at the forward rate, then pauses through backward. Both runs read a whole file for every draw. The adaptive reader prepares the estimated shortfall before the first burst."},
  long: {names:["continuous"], labels:["Adaptive"], focus:3238,
    text:"A single prefetch stream serves 414,500 draws across 100 projected updates. It starts with eight ready pages and adjusts its lookahead as the measured file rate changes."}
};
const formatTime = ms => ms<1000 ? ms.toFixed(1)+" ms" : (ms/1000).toFixed(2)+" s";
function tracesFor(id) {
  const selection=comparisons[id];
  return selection.names.map((name,i)=>({...prefetchTraces[name],name,label:selection.labels[i]}));
}
function prefetchPlot(id,w) {
  const runs=tracesFor(id), n=runs[0].pages.length;
  const left=45,right=w-12,step=(right-left)/(n-1);
  const x=i=>left+i*step;
  const f=v=>Number(v.toFixed(2));
  const text=(x,y,s,anchor="start",cls="")=>
    '<text x="'+f(x)+'" y="'+y+'" class="'+cls+'" text-anchor="'+anchor+'">'+s+'</text>';
  let svg='<svg width="'+w+'" height="328" role="img" aria-label="Active depth and cumulative input waiting time by page">';
  if (id==="change") {
    svg+='<rect class="band" x="'+x(64)+'" y="22" width="'+(x(208)-x(64))+'" height="270"/>';
    svg+='<path class="rule" d="M'+x(52)+' 22V292"/>';
    svg+=text((x(64)+x(208))/2,18,w<460?"300k":"300k targets/s","middle");
  }
  for (const [top,index,unit] of [[50,2,"Active pages"],[201,4,"Wait so far (s)"]]) {
    const scale=index===4?1000:1;
    const max=Math.max(1,...runs.flatMap(r=>r.pages.map(p=>p[index]/scale)));
    const upper=Math.max(2,2*Math.ceil(max/2));
    const y=v=>top+91-91*v/scale/upper;
    svg+=text(left,top-13,unit,"start","metric");
    for (const value of [0,upper/2,upper]) {
      svg+='<path d="M'+left+' '+y(value*scale)+'H'+right+'" class="grid"/>';
      svg+=text(left-8,y(value*scale)+4,value,"end");
    }
    for (const [j,run] of runs.entries()) {
      let path="M"+left+" "+f(y(run.pages[0][index]));
      for (let i=1;i<n;++i) {
        const v=run.pages[i][index];
        if (v!==run.pages[i-1][index]) path+="H"+f(x(i))+"V"+f(y(v));
      }
      svg+='<path class="line trace'+j+'" d="'+path+'H'+right+'"/>';
    }
  }
  for (const i of [0,Math.floor(n/2),n-1])
    svg+=text(x(i),313,i,i===0?"start":i===n-1?"end":"middle");
  return svg+'<path class="cursor" d="M0 22V292"/></svg>';
}
function readings(id,i) {
  return tracesFor(id).map((r,j)=>{
    const [, ,depth,margin,wait]=r.pages[i];
    const label=i===0?"Initial":(margin<0?"−":"+")+formatTime(Math.abs(margin));
    const path="raw/"+(id==="burst"?"burst":"paced")+"/"+r.host+"/"+r.name+".tsv";
    return '<tr><th scope="row"><a class="trace'+j+'" href="'+path+'">'+r.label+'</a></th>'+
      '<td data-unit="Initial fill">'+formatTime(r.start*1000)+'</td>'+
      '<td data-unit="Depth">'+depth+'</td>'+
      '<td data-unit="Ready margin" class="'+(margin<0?"short":"")+'">'+label+'</td>'+
      '<td data-unit="Wait so far">'+formatTime(wait)+'</td>'+
      '<td data-unit="All reads">'+r.reads.toLocaleString("en-US")+'</td></tr>';
  }).join("");
}
function showPrefetch() {
  const get=id=>document.getElementById(id);
  const selector=get("experiment"), slider=get("page"), plot=get("plot");
  let id,runs,n;
  function inspect() {
    const i=slider.valueAsNumber, page=runs[0].pages[i];
    get("number").value=i+" / "+(n-1);
    get("values").innerHTML=readings(id,i);
    const x=45+(plot.clientWidth-57)*i/(n-1);
    plot.querySelector(".cursor").setAttribute("transform","translate("+x+",0)");
    const note=id==="change" ? " The dashed guide is the notice at page 52. Shading marks the faster interval."
               : id==="burst" ? " The reader replenishes after each 829-page burst." : "";
    get("caption").textContent=runs[0].host+" · "+(id==="burst"?5:64)+" contexts per full page · "+
      (page[0]/1000)+"k targets/s at page "+i+"."+note;
  }
  function draw() {
    plot.innerHTML=prefetchPlot(id,plot.clientWidth);
    inspect();
  }
  function select() {
    id=selector.value;
    runs=tracesFor(id);
    n=runs[0].pages.length;
    get("series").innerHTML=runs.map((r,j)=>'<span class="trace'+j+'">'+r.label+'</span>').join("");
    get("conclusion").textContent=comparisons[id].text;
    slider.max=n-1;
    slider.value=comparisons[id].focus;
    draw();
  }
  slider.oninput=inspect;
  selector.onchange=select;
  plot.onclick=event=>{
    const offset=event.clientX-plot.getBoundingClientRect().left-45;
    slider.value=Math.round((n-1)*offset/(plot.clientWidth-57));
    inspect();
  };
  select();
  new ResizeObserver(draw).observe(plot);
}
