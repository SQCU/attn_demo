"use strict";
const ui = id => document.getElementById(id);
const tapes = (...message) => window.webkit.messageHandlers.tapes.postMessage(message);
const fmt = n => Number(n).toLocaleString("en-US");
const archive = "atlas://library/pack/";
const rewrites = [
    [/^https?:\/\/(?:(?:cdn|www)\.)?mspaintadventures\.com\//i, archive],
    [/^https?:\/\/asset\.uhc\//i, archive],
    [/^https?:\/\/(?:www\.)?sweetcred\.com\//i, archive+"archive/sweetcred/"],
    [/^https?:\/\/(?:www\.)?timelesschaos\.com\/transferFiles\//i, archive+"storyfiles/hs2/03318/"],
    [/^https?:\/\/(?:www\.turner\.com\/planet\/mp3|fozzy42\.com\/SoundClips\/Themes\/Movies|pasko\.webs\.com\/foreign)\//i, archive+"storyfiles/hs2/00338/"],
    [/^atlas:\/\/library\/(storyfiles|archive|images)\//i, archive+"$1/"]
];
let library, current, operation, muted=true, args=[], generation=0;
function message(text, error=false) {
    ui("status").textContent=text;
    ui("status").classList.toggle("error",error);
}
function fail(reason) {
    const text=String(reason?.message ?? reason);
    message(text,true);
    tapes(args.length?"exit":"log",text,1);
}
window.addEventListener("error", e=>fail(e.message));
window.addEventListener("unhandledrejection",e=>fail(e.reason));
function refresh() {
    const q=ui("search").value.toLowerCase();
    const list=ui("movies"), previous=list.value;
    list.replaceChildren();
    for (const [path] of library.movies) if (path.toLowerCase().includes(q)) {
        const label=path.replace(/^pack\/storyfiles\/hs2\/\d+\//,"").replace(/^pack\//,"");
        const item=new Option(label,path);
        item.title=path;
        list.add(item);
    }
    list.value=previous;
    if (list.selectedIndex<0 && list.length) list.selectedIndex=0;
    ui("count").textContent=fmt(list.length);
    ui("play").disabled=ui("record").disabled=!list.length;
    saves();
}
function saves() {
    const saved=ui("saved");
    saved.replaceChildren();
    for (const [key,path,role] of library.saved) {
        if (ui("movies").value!==path) continue;
        const date=new Date(Number(key.split("-")[0]));
        const opt=new Option(role||date.toLocaleString(),key);
        opt.title=path+" · "+date.toLocaleString();
        opt.dataset.root=path;
        saved.add(opt);
    }
    if (saved.length) saved.selectedIndex=0;
    ui("replay").disabled=ui("fork").disabled=!saved.length;
}
async function catalog() {
    library=await tapes("catalog");
    library.saved.sort().reverse();
    args=library.args;
    refresh();
}
function draw(s) {
    ui("frame").textContent=fmt(s.frame);
    for (const k of ["steps","inputs","entries","branches"]) ui(k).textContent=fmt(s[k]);
    ui("mode").textContent=s.replay?"REPLAY  "+fmt(s.n)+" / "+fmt(s.total):s.record?"RECORDING":"LIVE";
    ui("take").disabled=!s.replay;
    ui("finish").disabled=!s.record;
    if (s.record) message(fmt(s.ids)+" saved IDs · Save closes the recording and leaves the player running.");
}
function describe(path) {
    const [,size,ids]=library.movies.find(row=>row[0]===path);
    ui("title").textContent=path.split("/").pop();
    ui("detail").textContent=path+"   ·   "+fmt(size)+" bytes   ·   "+fmt(ids)+" IDs";
}
function stats(s) {
    const {root,n,steps,inputs,entries,branches,frame}=s;
    return {root,n,steps,inputs,entries,branches,loads:s.loads,children:s.children,endFrame:frame};
}
async function close(s) {
    s.record=false;
    s.replay=false;
    const report=await tapes("close");
    draw(s);
    if (report.saved) {
        message("Saved "+fmt(report.ids)+" IDs. Select the recording to replay it.");
        if (!args.length) await catalog();
    }
    return {...stats(s),...report};
}
async function start(root,record=false,session="",exercise=null) {
    if (current) {
        const old=current;
        current=null;
        old.api.suspend();
        old.player.remove();
        await close(old);
    }
    describe(root);
    ui("pause").disabled=ui("sound").disabled=true;
    message("Recovering original bytes from the action tape…");
    const {plan,total}=await tapes("open",root,session,record);
    const url=new URL("/"+root,location.href);
    const response=await fetch(url);
    if (!response.ok) throw Error(root+" returned "+response.status);
    const data=new Uint8Array(await response.arrayBuffer());
    const player=window.RufflePlayer.newest().createPlayer();
    ui("stage").replaceChildren(player);
    const api=player.ruffle();
    ui("jump").hidden=true;
    const s=current={root,player,api,record,exercise,total,plan,replay:!!session,
        cycle:++generation,pending:0,links:[],loads:0,children:0,
        n:0,steps:0,inputs:0,entries:0,branches:0,frame:0,ids:0};
    if (args.length) tapes("log","Loading "+root+" ("+data.length+" bytes)");
    await api.load({data,swfFileName:root.split("/").pop(),base:new URL(".",url).href,
        urlRewriteRules:rewrites,allowScriptAccess:false,allowNetworking:"internal",openUrlMode:"deny",
        autoplay:"on",unmuteOverlay:"hidden",splashScreen:false,logLevel:"error",volume:muted?0:1});
    api.volume=muted?0:1;
    api.resume();
    if (args.length) tapes("log","Ready "+JSON.stringify(api.metadata));
    ui("pause").textContent="Pause";
    ui("pause").disabled=ui("sound").disabled=false;
    message("Click inside the stage to focus it. The player runs until you pause it.");
    draw(s);
    return s;
}
function press(s,n) {
    const {at,key}=s.exercise;
    if (n!==at && n!==at+2) return [];
    const down=n===at;
    if (key==="click") {
        const p={x:s.w/2,y:s.h/2};
        return down?[{MouseMove:p},{MouseDown:{...p,button:"Left",index:0}}]:[{MouseUp:{...p,button:"Left"}}];
    }
    return [{[down?"KeyDown":"KeyUp"]:{key:{physical_key:key,key_location:"Standard",
        logical_key:key==="Space"?{Character:" "}:{Named:key}}}}];
}
// An archive fetch can complete between display refreshes. Hold the recording
// clock across that boundary, including parsing or decode after the HTTP body.
// A completion from an earlier movie can never unlock a later movie.
window.atlasPending=cycle=>{
    const s=current;
    if (!s) return 0;
    if (!cycle) { s.pending++; s.loads++; }
    else if (s.cycle===cycle) s.pending--;
    return s.cycle;
};
window.atlasNavigate=url=>{
    if (!current) return;
    current.links.push(["navigate",url]);
    const button=ui("jump");
    const p=new URL(url).searchParams.get("p");
    button.hidden=false;
    button.textContent=p?"Page "+p:"Link";
    button.title=url;
    button.onclick=()=>destination(url,p);
};
// A link is data until the reader chooses it. Use inert text and local assets
// only. Loading the page panel is separate from an ActionScript loader event.
async function destination(url,p) {
    const page=p?await tapes("page",p):null;
    const panel=ui("destination");
    panel.textContent=page?"Page "+p+" · "+page[0]:"Offline link · "+url;
    function add(tag,title="") {
        const el=document.createElement(tag);
        el.textContent=title;
        panel.append(el);
        return el;
    }
    for (const name of page?page[1]:[url]) {
        const local=name.replace(/^assets:\/\//,archive).replace(/^\/(?!\/)/,archive);
        if (!local.startsWith(archive)) continue;
        const path=decodeURIComponent(new URL(local).pathname.slice(1));
        if (library.movies.some(row=>row[0]===path)) {
            add("button","Play "+path.split("/").pop()).onclick=()=>{
                ui("links").close();
                ui("search").value="";
                refresh();
                ui("movies").value=path;
                saves();
                launch(false,false);
            };
        } else if (/\.(gif|png|jpe?g|mp4|mp3|wav)$/i.test(path)) {
            const el=add(/\.mp4$/i.test(path)?"video":/\.(mp3|wav)$/i.test(path)?"audio":"img");
            el.controls=true;
            el.alt=path;
            el.src="atlas://library/reader/"+path;
        } else add("div",path);
    }
    if (page) for (const next of page[2])
        add("button","Page "+next).onclick=()=>destination(url,next);
    if (!ui("links").open) ui("links").showModal();
}
ui("links").onclose=()=>ui("destination").replaceChildren();
// null selects live event delivery. undefined leaves a replay clock parked until
// its next control arrives. Neither value represents an end-of-movie condition.
window.atlasPlan=()=>{
    const s=current;
    if (!s || s.stopping || (s.pending && (s.replay || s.record))) return undefined;
    if (s.replay) {
        if (!s.plan) return undefined;
        const p=JSON.parse(s.plan);
        s.plan=null;
        if (s.exercise?.fork) p[5]=press(s,s.n+1);
        return [...p.slice(0,6),p[6]||[],true];
    }
    if (s.exercise && !s.exercise.browser) {
        const rate=s.api.metadata?.frameRate || 24;
        return [1000/rate,1,0,0,1,s.exercise.idle?[]:press(s,s.n+1),[],true];
    }
    return null;
};
window.atlasObserve=(control,events,children)=>{
    const s=current;
    if (!s || s.stopping) return;
    s.n++;
    s.children+=children.length;
    s.frame=control.pop() ?? 0;
    if (!control[6].length) control.pop();
    s.steps+=control[1];
    s.w=control[2];s.h=control[3];
    s.inputs+=control[5].length;
    for (let i=0;i<events.length;i+=5) {
        if (events[i]===1 || events[i]===3) s.entries++;
        else if (events[i]!==7) s.branches++;
    }
    if ((s.n%10)===1) draw(s);
    const done=s.exercise && s.n===s.exercise.ticks;
    if (done) s.stopping=true;
    if (s.record || s.replay) {
        const bytes=new Uint8Array(events.buffer,events.byteOffset,events.byteLength);
        const links=s.links.concat(children.map(([id,url])=>["child",id,url]));
        tapes("tick",JSON.stringify(control),s.frame,bytes.toBase64(),links).then(r=>{
            if (current!==s) return;
            s.ids=r.ids;
            if (s.replay && r.plan===null && !done) {
                s.replay=false;
                tapes("live");
                draw(s);
                message("Replay finished. "+fmt(r.mismatches)+" ticks had different AVM events. Live input is enabled.");
            } else s.plan=r.plan;
            if (done) s.exercise.finish();
        });
    } else if (done) setTimeout(s.exercise.finish,0);
    s.links=[];
};
async function run(root,opts,session="") {
    let finish;
    const finished=new Promise(resolve=>finish=resolve);
    const s=await start(root,!session || opts.fork,session,{...opts,finish});
    await finished;
    s.api.suspend();
    const result=await close(s);
    await tapes("log",JSON.stringify(result));
    return result;
}
async function measure(command,root,ticks,at,key) {
    // A headless Mac has no display link. Supply the browser's presentation
    // callbacks from a local message queue. Ruffle still renders the stage.
    const {port1,port2}=new MessageChannel();
    const callbacks=new Map();
    let handle=0;
    window.requestAnimationFrame=f=>{
        callbacks.set(++handle,f);
        port1.postMessage(handle);
        return handle;
    };
    window.cancelAnimationFrame=i=>callbacks.delete(i);
    let stamp=0;
    port2.onmessage=({data})=>{
        const f=callbacks.get(data);
        callbacks.delete(data);
        const s=current;
        if (s?.exercise?.browser && !s.replay && !s.pending && s.n!==s.previous) {
            s.previous=s.n;
            const i=s.n+1;
            if (i===s.exercise.at || i===s.exercise.at+2) {
                const down=i===s.exercise.at;
                s.player.dispatchEvent(new FocusEvent("focusin"));
                if (key==="click") {
                    const el=s.player.shadowRoot.querySelector("canvas");
                    const r=el.getBoundingClientRect();
                    for (const name of down?["pointerenter","pointermove","pointerdown"]:["pointerup","pointerleave"])
                        el.dispatchEvent(new PointerEvent(name,{bubbles:true,button:0,pointerId:1,
                            clientX:r.x+r.width/2,clientY:r.y+r.height/2}));
                } else window.dispatchEvent(new KeyboardEvent(down?"keydown":"keyup",{key,code:key}));
            }
        }
        f?.(stamp+=1000/60);
    };
    const opts={ticks:Number(ticks),at:Number(at),key};
    if (!(opts.ticks>0 && Number.isInteger(opts.ticks))) throw Error("Supply a positive step count");
    if (command==="sweep") {
        const [first,end]=root.split("-").map(Number);
        for (const [path] of library.movies.slice(first,end)) {
            const a=await run(path,{...opts,idle:true});
            const b=await run(path,{...opts,fork:true},a.saved);
            await run(path,opts,a.saved);
            await run(path,opts,b.saved);
        }
        await tapes("exit","Sweep completed",0);
    } else if (command==="compare") {
        const a=await run(root,{...opts,idle:true});
        const b=await run(root,{...opts,fork:true},a.saved);
        await run(root,opts,a.saved);
        await run(root,opts,b.saved);
        await tapes("exit",JSON.stringify({firstChanged:b.first,session:a.saved,fork:b.saved}),0);
    } else if (command==="capture" || command==="browser" || command==="follow") {
        const a=await run(root,{...opts,browser:command==="browser"});
        await run(root,opts,a.saved);
        const result={session:a.saved};
        if (command==="follow" && !ui("jump").hidden) {
            result.link=ui("jump").title;
            await ui("jump").onclick();
            const images=[...ui("destination").querySelectorAll("img")];
            await Promise.all(images.map(el=>el.decode()));
            result.images=images.map(el=>[el.src,el.naturalWidth,el.naturalHeight]);
            result.buttons=ui("destination").querySelectorAll("button").length;
        }
        await tapes("exit",JSON.stringify(result),0);
    } else throw Error("Expected capture, browser, compare, follow or sweep");
}
function launch(saved,record) {
    if (operation) return;
    const option=ui("saved").selectedOptions[0];
    const root=saved?option.dataset.root:ui("movies").value;
    operation=start(root,record,saved?option.value:"").finally(()=>operation=null);
}
ui("search").oninput=refresh;
ui("movies").ondblclick=ui("play").onclick=()=>launch(false,false);
ui("movies").onchange=()=>{ saves(); if (!current) describe(ui("movies").value); };
ui("record").onclick=()=>launch(false,true);
ui("replay").onclick=()=>launch(true,false);
ui("fork").onclick=()=>launch(true,true);
ui("take").onclick=()=>{current.replay=false;tapes("live");draw(current);};
ui("finish").onclick=()=>close(current);
ui("pause").onclick=()=>{
    const api=current.api;
    api.suspended?api.resume():api.suspend();
    ui("pause").textContent=api.suspended?"Resume":"Pause";
};
ui("sound").onclick=()=>{
    muted=!muted;
    current.api.volume=muted?0:1;
    ui("sound").textContent=muted?"Unmute":"Mute";
};
catalog().then(()=>{
    if (args.length) return measure(...args);
    describe(ui("movies").value);
});
