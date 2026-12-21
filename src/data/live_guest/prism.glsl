/* PRISM  /  original audiovisual instrument for the live IN01 score
 * The native stage and interactive player use this same fragment program. */
uniform vec2 resolution;
uniform vec4 scene[8];
uniform sampler2D instrument;
out vec4 color;
const float pi=3.14159265359;
const float tau=6.28318530718;
float now,turn,orbit,lens,hue,travel,punch,high,low,warp,spark,side,pan,phase;
vec3 cold,warm,hot;
float sat(float x){return clamp(x,0.,1.);}
float sq(float x){return x*x;}
mat2 rot(float a){float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}
vec3 rgb(float hue0){
    vec3 c=.5+.5*cos(tau*(hue0+vec3(0.,-.3333333,.3333333)));
    return c*c*.97+.03;
}
float hash(vec2 q){
    vec3 p=fract(q.xyx*vec3(.1031,.1030,.0973));
    p+=dot(p,p.yzx+33.33);
    return fract((p.x+p.y)*p.z);
}
float cloud(vec2 p){
    vec2 i=floor(p),r=fract(p);
    r=r*r*(3.-2.*r);
    return mix(mix(hash(i),hash(i+vec2(1,0)),r.x),
               mix(hash(i+vec2(0,1)),hash(i+1.),r.x),r.y);
}
float nebula(vec2 p){
    float f=0.,a=.6;
    for(int j=0;j<5;j++){
        f+=cloud(p)*a;
        p=mat2(1.72,1.25,-1.25,1.72)*p+vec2(2.1,3.1);
        a*=.49;
    }
    return f;
}
vec3 dust(vec2 p, float seed){
    vec2 i=floor(p), r=fract(p);
    float id=hash(i+seed);
    vec2 o=vec2(hash(i+13.),hash(i-17.))*.76+.12;
    vec2 d=(r-o)*vec2(.86,1.);
    float w=dot(d,d);
    float age=.6+.4*cos(seed+id*91.+now*(.36+id));
    float v=(.006/(w*31.+.003)+.10*exp(-w*90.))*smoothstep(.78,1.,id)*age;
    float glow=.000022/(abs(d.x*d.y)+.00001)*exp(-w*42.)*smoothstep(.988,1.,id);
    return mix(cold,vec3(1.),hash(i-1.))*(v+glow);
}
vec3 sky(vec2 uv){
    vec2 p=rot(.22+now*.025)*uv+vec2(now*.021,.15*sin(turn));
    float v=nebula(p*1.35+vec2(2.,.02*now));
    float w=nebula(p*2.6+v*1.8);
    float arc=exp(-abs(p.y+.18*sin(p.x*2.)+.42*(v-.5))*3.);
    vec3 tint=mix(cold,warm,w*w);
    vec3 background=vec3(.002,.004,.013)+.04*tint*v*v;
    background+=tint*pow(v*w,2.3)*(.26+.66*arc);
    for (int i=0;i<3;i++){
        float f=float(i);
        background+=dust(p*(17.+17.*f)+vec2(phase*f*.09,5.*f),f*23.4);
    }
    return background;
}
vec3 metalSky(vec3 r){
    float a=pow(sat(.5+.5*r.y),3.);
    float k=dot(r,normalize(vec3(-.4,.8,.5)));
    float s=exp(-sq((r.y-.42)*18.))+exp(-sq((r.y+.4)*12.));
    return vec3(.015,.026,.043)+(.02+.47*a)*cold+.18*warm*max(-r.y,0.)
          +s*mix(warm,vec3(1.),a)*1.55+pow(sat(k),42.)*vec3(3.);
}
mat3 axis;
float curve,twist;
vec3 knotCoordinates(vec3 p){
    vec3 z=axis*p;
    float a=atan(z.y,z.x);
    vec2 q=vec2(length(z.xy)-1.19,z.z);
    q=rot(a*twist+curve)*q;
    return vec3(q,a);
}
float rounded(vec2 p,vec2 b,float r){
    vec2 d=abs(p)-b;
    return min(max(d.x,d.y),0.)+length(max(d,vec2(0)))-r;
}
vec2 sculpture(vec3 p){
    vec3 q=knotCoordinates(p);
    // Double braid on a torus with three additional inlaid conductors.
    float y=abs(q.y);
    vec2 j=vec2(abs(q.x)-.39,q.y);
    float band=rounded(j,vec2(.075,.165),.047);
    float wire=length(vec2(abs(q.x)-.39,y-.267))-.019;
    float inner=length(q.xy)-.034;
    vec2 res=vec2(band,q.x>0.?1.:2.);
    if(wire<res.x)res=vec2(wire,3.);
    if(inner<res.x)res=vec2(inner,4.);
    float orb=length(p)-(.362+.056*punch);
    if(orb<res.x)res=vec2(orb,5.);
    return res;
}
vec3 normalAt(vec3 p){
    vec2 e=vec2(.0015,-.0015);
    return normalize(e.xyy*sculpture(p+e.xyy).x+e.yyx*sculpture(p+e.yyx).x+
                     e.yxy*sculpture(p+e.yxy).x+e.xxx*sculpture(p+e.xxx).x);
}
vec3 material(vec3 p,vec3 n,vec3 ray,float id){
    vec3 q=knotCoordinates(p);
    vec3 r=reflect(ray,n);
    float edge=pow(sat(1.+dot(n,ray)),3.);
    vec3 env=metalSky(r);
    float longitudinal=q.z/tau;
    float slider=fract(longitudinal*48.+now*.37);
    float inset=abs(abs(q.x)-.39);
    float vein=abs(q.y);
    float seam=1.-smoothstep(.006,.014,min(abs(inset-.042),abs(vein-.10)));
    vec3 paint=mix(cold,warm,.5+.5*sin(q.z*3.+now*.43+q.x*2.));
    float sun=max(0.,dot(n,normalize(vec3(-.72,.94,.33))));
    float light=sun+.32*sat(dot(n,normalize(vec3(.8,-.5,.62))));
    vec3 base=paint*(.055+.55*light)+(.25+.74*edge)*env;
    float mask=smoothstep(.05,.12,slider);
    base*=.37+.63*mask;
    base+=paint*(.16+edge*.9)*(.4+.6*mask);
    base+=seam*(.40+1.1*mask)*mix(paint,vec3(1.),.25);
    if(id>2.5)base=(.95+spark*.6)*mix(paint,vec3(1),.38)*3.2;
    if(id>3.5)base=cold*1.3+vec3(.55);
    if(id>4.5){
        vec3 w=axis*n;
        float jet=sin(17.*w.y+5.*sin(4.*w.x+phase)+2.*cos(6.*w.z+turn));
        float s=pow(sat(.54+.49*jet),5.);
        base=env*.7+hot*(.32+s*1.6)+edge*(2.+punch)*mix(hot,vec3(1),.5);
    }
    return base;
}
vec3 braid(vec2 uv,vec3 bg){
    float tilt=.55+.36*sin(now*.64)+scene[0].z+.14*warp;
    float va=.4*sin(turn)+.3*orbit;
    float ca=cos(va),sa=sin(va),cb=cos(tilt),sb=sin(tilt);
    axis=mat3(ca,0,sa,0,1,0,-sa,0,ca)*mat3(1,0,0,0,cb,sb,0,-sb,cb);
    curve=phase*.76+.8*warp;
    twist=1.5+floor(scene[5].z*.5)-floor(scene[5].z*.25)*2.;
    vec3 ro=vec3(.23*sin(turn),.12*cos(now*.74),4.35-.52*lens-.14*punch);
    vec3 rd=normalize(vec3(uv,-1.82));
    float dp=dot(ro,rd), disc=dp*dp-dot(ro,ro)+3.60;
    float radial=length(uv);
    bg+=cold*.045/(.19+radial*radial)+hot*.024/(.015+dot(uv,uv));
    float clockR=abs(radial-(1.07+.025*sin(phase)));
    float clockP=atan(uv.y,uv.x);
    float tick=pow(.5+.5*cos(clockP*120.+turn*4.),9.);
    bg+=cold*(.00018/(.002+clockR)+.19*tick*exp(-clockR*44.));
    if(disc<=0.)return bg;
    float t=-dp-sqrt(disc),endT=-dp+sqrt(disc);
    vec3 glow=vec3(0.);
    for(int i=0;i<106;i++){
        vec3 p=ro+t*rd;
        vec2 query=sculpture(p);
        if(query.x<.0017){
            vec3 n=normalAt(p);
            return material(p,n,rd,query.y)+glow;
        }
        float radius=query.y>2.5?.013:.005;
        glow+=mix(cold,warm,.5+.5*sin(p.y*4.+phase))*(radius*exp(-abs(query.x)*19.));
        t+=.53*query.x;
        if(t>endT)break;
    }
    return bg+glow;
}
vec3 corridor(vec2 uv,vec3 bg){
    vec2 c=.12*vec2(sin(turn),cos(turn*.7))+.045*vec2(warp,pan-.5);
    vec3 sum=vec3(0.);
    float visibility=1.;
    // Planar sections at true camera depths, moving into the near plane.
    for(int i=0;i<24;i++){
        float index=floor(travel)+float(i)+1.;
        float z=(index-travel)*.56;
        vec2 shift=vec2(.56*sin(index*.26),.45*cos(index*.31));
        vec2 p=(uv+c)*z*.65+shift;
        p=rot(index*.15+sin(.23*index+.4*turn)+.15*warp)*p;
        float a=atan(p.y,p.x);
        float segment=tau/8.;
        float r=length(p)*cos(mod(a+.5*segment,segment)-.5*segment);
        float band=r-(1.57+.25*sin(index*.35+phase*.21)+.15*punch);
        float w=.0019*(z+.12);
        vec3 tint=mix(cold,warm,.5+.5*sin(index*.62+hue*tau));
        float ridge=abs(band);
        float brightness=.8+.2*sin(a*8.+now*2.+index);
        float stepper=step(.61,fract(index*.4142));
        float ticks=pow(.5+.5*cos(a*104.),4.);
        float rim=exp(-ridge*75./(1.+.07*z));
        float shell=smoothstep(-w,w,ridge-.097);
        float spike=exp(-abs(ridge-.075)*88.)*(ticks+.2);
        float detail=exp(-abs(band+.17)*200.)*(.30+ticks);
        float fog=exp(-z*.156)*smoothstep(.08,.84,z);
        vec3 lit=tint*(.013/(.015+ridge*ridge*7.)+.59*detail+.34*spike);
        lit+=mix(tint,vec3(1.),.46)*rim*(2.+spark)*brightness;
        lit+=(.03+.25*stepper)*metalSky(normalize(vec3(p,-z)))*(1.-shell);
        sum+=visibility*fog*lit;
        visibility*=mix(.04,1.,max(shell,1.-fog*3.));
        if(visibility<.015||band>.35)break;
    }
    float ray=.12+.22*pow(.5+.5*cos(atan(uv.y+c.y,uv.x+c.x)*8.+phase),6.);
    return sum+visibility*(bg+ray*hot*.018/(.006+sq(length(uv+c))));
}
vec3 planet(vec2 uv,vec3 bg){
    // A cutaway orbital engine with a spinning banded atmosphere and
    // depth-sorted luminous rings. A ray intersects each actual plane.
    vec3 ro=vec3(.32*sin(turn),.48+scene[0].z,3.55-.37*lens);
    vec3 rd=normalize(vec3(uv,-1.70));
    float b=dot(ro,rd), d=b*b-dot(ro,ro)+1.;
    vec3 col=bg;
    float limit=50.;
    vec3 light=normalize(vec3(-.57,.59,.32));
    if(d>0.){
        limit=-b-sqrt(d);
        vec3 n=normalize(ro+limit*rd);
        vec3 t=n;
        t.xy=rot(phase*.1)*t.xy;
        float swirl=nebula(vec2(3.*t.y+phase*.08,t.x+t.z*1.3));
        float streak=sin(t.y*64.+swirl*26.+t.x*5.);
        float line=pow(.5+.5*streak,6.);
        float edge=pow(sat(1.+dot(n,rd)),3.);
        vec3 soil=mix(.21*cold,hot,swirl*.91+.09*streak);
        col=(.027+1.6*sat(dot(n,light)))*soil*(.43+.29*streak+.7*swirl);
        col+=line*hot*.145+edge*mix(vec3(.90),cold,.32)*1.6;
        col+=metalSky(reflect(rd,n))*.08;
    }
    col+=mix(cold,hot,.52)*.087/(.11+abs(d));
    for(int i=0;i<7;i++){
        float f=float(i);
        vec3 plane=normalize(vec3(-.28+.20*sin(.8*now+f*.52),1.,.15+.25*cos(turn+f*.35)));
        float t=-dot(ro,plane)/dot(rd,plane);
        if(t<=0.||t>limit)continue;
        vec3 p=ro+t*rd;
        float r=length(p)-(1.26+.153*f+.034*sin(phase+f));
        float a=atan(p.z,p.x)+now*(.37+.024*f);
        float width=.016+f*.004;
        float ticks=pow(.5+.5*cos(144.*a),5.);
        float mask=smoothstep(-.5,.1,sin(4.*a+f*1.35));
        vec3 ink=mix(cold,warm,.5+.5*cos(f*.74+turn*.51));
        float line=exp(-abs(r)*180.)+.2*exp(-abs(r)*23.);
        float mark=(1.-smoothstep(width,width+.006,abs(r)))*(.33+ticks*.46);
        col+=(line*(1.5+punch)+mark)*ink*(.14+.86*mask);
        col+=vec3(.65)*line*mask;
    }
    return col;
}
void main(){
    now=scene[0].x;turn=scene[0].y;travel=scene[1].x;orbit=scene[1].y;
    lens=scene[1].z;hue=scene[1].w;punch=scene[2].x;high=scene[2].y;
    low=scene[2].w;warp=scene[3].x;spark=scene[3].y;side=scene[3].z;
    pan=scene[3].w;phase=scene[4].w;
    vec2 uv=(2.*gl_FragCoord.xy-resolution)/resolution.y;
    uv=rot(scene[0].w+.11*warp)*uv;
    vec2 instrumentUV=vec2(.5)+.59*rot(turn)*uv;
    float packet=texture(instrument,instrumentUV).r;
    uv*=1.+.032*packet+.018*high+.027*scene[4].z;
    float redshift=.07*sin(now*.16+orbit)+.11*side;
    cold=rgb(.54+.18*sin(tau*hue)+redshift);
    warm=rgb(hue*.35+.86+.06*side);
    hot=rgb(.062+.062*cos(tau*hue));
    vec3 bg=sky(uv);
    float part=mod(floor(now/8.)+scene[5].z,3.);
    vec3 sceneColor;
    if (part<.5)sceneColor=braid(uv,bg);
    else if(part<1.5)sceneColor=corridor(uv,bg);
    else sceneColor=planet(uv,bg);
    float glow=.28*spark+.3*high+.22*abs(scene[4].x);
    vec3 exposed=sceneColor*(.94+glow)+.055*abs(packet)*hot;
    exposed*=1.-.43*smoothstep(.2,2.1,length(uv));
    exposed*=1.-.83*smoothstep(3.80,4.,abs(mod(now,8.)-4.))*step(1.,now);
    vec3 mapped=(exposed*(2.51*exposed+.03))/(exposed*(2.43*exposed+.59)+.14);
    color=vec4(pow(clamp(mapped,0.,1.),vec3(.454545)),1.);
}
