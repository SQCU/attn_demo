// Ten deterministic, original RGB and stereo PCM performances. Each unit is
// a real pixel on the 512 x 320 canvas. There is no input from the tokenizer.
#include <CoreGraphics/CoreGraphics.h>
#include <CoreText/CoreText.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>
#include <string>

namespace {
constexpr int W=512,H=320,N=144,rate=48000,step=rate/50;
constexpr double tau=6.283185307179586;
using C = uint32_t;
using P = CGPoint;
using namespace std;
CGContextRef dc;
CGColorSpaceRef rgb;
double t;
constexpr C ink=0x121b37, ivory=0xfff1ce;
constexpr P p(double x,double y) {return {x,y};}
P polar(double x,double y,double r,double a){return {x+r*cos(a),y+r*sin(a)};}
double rand01(uint32_t i){
    i=(i^(i>>16))*0x7feb352du; i=(i^(i>>15))*0x846ca68bu;
    return double(i^(i>>16))/4294967296.;
}
C mix(C a,C b,double q){
    C c=0;
    for(int k: {0,8,16}) c|=C(((a>>k)&255)*(1-q)+((b>>k)&255)*q+.5)<<k;
    return c;
}
double rr(C c) {return ((c>>16)&255)/255.;}
double gg(C c) {return ((c>>8)&255)/255.;}
double bb(C c) {return (c&255)/255.;}
void paint(C c,double a=1){CGContextSetRGBFillColor(dc,rr(c),gg(c),bb(c),a);}
void pen(C c,double w=1,double a=1){
    CGContextSetRGBStrokeColor(dc,rr(c),gg(c),bb(c),a);
    CGContextSetLineWidth(dc,w);
}
void save(){CGContextSaveGState(dc);}
void back(){CGContextRestoreGState(dc);}
void at(double x,double y,double a=0,double s=1){
    save(); CGContextTranslateCTM(dc,x,y); CGContextRotateCTM(dc,a); CGContextScaleCTM(dc,s,s);
}
void box(double x,double y,double w,double h,C c,double a=1){
    paint(c,a); CGContextFillRect(dc,CGRectMake(x,y,w,h));
}
void roundbox(double x,double y,double w,double h,double r,C c,double a=1){
    CGPathRef path=CGPathCreateWithRoundedRect(CGRectMake(x,y,w,h),r,r,nullptr);
    paint(c,a); CGContextAddPath(dc,path); CGContextFillPath(dc); CGPathRelease(path);
}
void oval(double x,double y,double rx,double ry,C c,double a=1){
    paint(c,a); CGContextFillEllipseInRect(dc,CGRectMake(x-rx,y-ry,2*rx,2*ry));
}
void dot(double x,double y,double r,C c,double a=1){oval(x,y,r,r,c,a);}
void clip(double x,double y,double rx,double ry){
    CGContextAddEllipseInRect(dc,CGRectMake(x-rx,y-ry,2*rx,2*ry)); CGContextClip(dc);
}
void ring(double x,double y,double rx,double ry,C c,double w=1,double a=1){
    pen(c,w,a); CGContextStrokeEllipseInRect(dc,CGRectMake(x-rx,y-ry,2*rx,2*ry));
}
void rim(double x,double y,double r,C c,double w=1,double a=1){ring(x,y,r,r,c,w,a);}
void line(double x,double y,double X,double Y,C c,double w=1,double a=1){
    pen(c,w,a); CGContextMoveToPoint(dc,x,y); CGContextAddLineToPoint(dc,X,Y); CGContextStrokePath(dc);
}
void line(P a,P b,C c,double w=1,double alpha=1){line(a.x,a.y,b.x,b.y,c,w,alpha);}
void path(initializer_list<P> pts){
    auto i=pts.begin(); CGContextMoveToPoint(dc,i->x,i->y);
    while(++i!=pts.end()) CGContextAddLineToPoint(dc,i->x,i->y);
}
void poly(initializer_list<P> pts,C c,double a=1){
    path(pts); paint(c,a); CGContextFillPath(dc);
}
void curve(double x,double y,double a,double b,double f,double g,double X,double Y,C c,double w=1,double alpha=1){
    pen(c,w,alpha); CGContextMoveToPoint(dc,x,y);
    CGContextAddCurveToPoint(dc,a,b,f,g,X,Y); CGContextStrokePath(dc);
}
void gradient(C c,C d,double y0=0,double y1=H){
    CGFloat colors[]={rr(c),gg(c),bb(c),1,rr(d),gg(d),bb(d),1};
    CGGradientRef gr=CGGradientCreateWithColorComponents(rgb,colors,nullptr,2);
    CGContextDrawLinearGradient(dc,gr,{0,y0},{0,y1},kCGGradientDrawsBeforeStartLocation|kCGGradientDrawsAfterEndLocation);
    CGGradientRelease(gr);
}
void glow(double x,double y,double r,C c,double a=.5){
    CGFloat colors[]={rr(c),gg(c),bb(c),a,rr(c),gg(c),bb(c),0};
    auto gr=CGGradientCreateWithColorComponents(rgb,colors,nullptr,2);
    CGContextDrawRadialGradient(dc,gr,{x,y},0,{x,y},r,0); CGGradientRelease(gr);
}
void text(double x,double y,const char *s,double size,C color){
    auto str=CFStringCreateWithCString(nullptr,s,kCFStringEncodingUTF8);
    auto font=CTFontCreateWithName(CFSTR("HelveticaNeue-Bold"),size,nullptr);
    const void *keys[]={kCTFontAttributeName,kCTForegroundColorFromContextAttributeName};
    const void *vals[]={font,kCFBooleanTrue};
    auto attrs=CFDictionaryCreate(nullptr,keys,vals,2,&kCFTypeDictionaryKeyCallBacks,&kCFTypeDictionaryValueCallBacks);
    auto as=CFAttributedStringCreate(nullptr,str,attrs);
    auto ln=CTLineCreateWithAttributedString(as);
    double w=CTLineGetTypographicBounds(ln,nullptr,nullptr,nullptr);
    at(x,y); CGContextScaleCTM(dc,1,-1); CGContextSetTextMatrix(dc,CGAffineTransformIdentity);
    CGContextSetTextPosition(dc,-w/2,0);paint(color); CTLineDraw(ln,dc); back();
    CFRelease(ln);CFRelease(as);CFRelease(attrs);CFRelease(font);CFRelease(str);
}
void star(double x,double y,double r,C c){
    poly({{x-r,y},{x-.18*r,y-.18*r},{x,y-1.4*r},{x+.18*r,y-.18*r},
          {x+r,y},{x+.18*r,y+.18*r},{x,y+1.4*r},{x-.18*r,y+.18*r}},c);
}
void stars(int count,int h,C c){
    for(int i=0;i<count;i++){
        double x=W*rand01(700+i),y=h*rand01(1700+i),k=.68+.31*sin(2*t+i);
        if(i%29) dot(x,y,.35+rand01(i)*.85,c,k); else star(x,y,3+2*k,c);
    }
}
void aphelion(){
    gradient(0x090d32,0x332c72);
    glow(80,136,222,0x2456a4,.8); glow(513,320,210,0xa0489c,.75);
    stars(310,H,0xffebbe);
    at(145,148,-.32);
    for(int j=0;j<4;j++) ring(0,0,168+j*56,78+22*j,0x98d6fc,.7,.4);
    dot(-68,-81,8,0xbe91eb);dot(-70,-83,6,0xf6d7ff);
    auto rings=[](){
        ring(0,0,116,32,0xff9265,10);
        for(int i=0;i<18;i++) ring(0,0,98+i*1.8,26+i*.55,i%3==0?0xfff2b7:0xf89d6c,i%5==0?2.3:.8);
    };
    rings();
    save(); clip(0,0,78,78);
    gradient(0xffd36b,0xc94f7e,-78,78);
    for(int k=0;k<62;k++){
        double y=-78+k*2.65, d=20*cos(.03*y)+4*sin(2*t+k*.23);
        curve(-90,y-15,-40,y+d,45,y+d,90,y-14,k%6?0xffefa5:0x9a3568,.4+3*rand01(k),.3+.45*rand01(k+12));
    }
    oval(36*cos(t),22,13,5,0xb34f65);ring(36*cos(t),22,16,7,0xf8d491,2);
    dot(58,51,72,0x281852,.35);glow(-32,-56,105,0xffeb99,.55);back();
    rim(0,0,78,0xffdea7,1.4);
    save();CGContextClipToRect(dc,CGRectMake(-140,0,280,65));rings();back();back();
    at(378+5*sin(t),141+10*cos(t),.32+.18*sin(t));
    line(-85,0,85,0,0x94b4ed,5);
    for(int s:{-1,1}){
        at(52*s,0);roundbox(-32,-23,64,46,3,0xf4bd72);
        for(int j=0;j<7;j++)for(int k=0;k<5;k++)
            box(-30+j*8.7,-21+k*8.55,7.65,7.55,mix(0x153b81,0x80cffa,.48+.45*cos(t+j*.5+k*.7)));
        back();
    }
    line(0,-47,0,35,ivory,3);dot(0,-47,4,0xff693d);glow(0,-47,14,0xff673a,.7);
    roundbox(-18,-27,36,57,6,ivory);box(-17,-16,34,26,0xe5933b);
    for(int i=0;i<8;i++) line(-15+i*4,-16,-15+i*4,9,0xffde89);
    dot(0,-4,13,0x49355b);rim(0,-4,10,0x59b4d2,2);dot(-3,-7,4,0xc3f5ff);
    line(-2,34,18,58,ivory,2);oval(5,37,25,8,0x94b1db);oval(5,35,25,6,ivory);dot(18,58,3,ivory);back();
    at(416,375,-.17);dot(0,130,255,0x481f67);rim(0,130,255,0xff887c,6);rim(0,130,261,0xffbc86,1.2);back();
}

void market(){
    gradient(0x170e33,0x184566);
    for(int k=0;k<14;k++){
        double y=5+110*rand01(k+116);
        box(k*39-6,y,37,275,0x130f32);
        for(int j=0;j<11;j++)for(int i=0;i<3;i++) if(rand01(k*86+j*4+i)>.38)
            box(k*39+i*11,y+6+13*j,6,6,(j+k)%4?0x336b85:0xff9062,.65);
    }
    for(int k=0;k<4;k++){
        double x=50+134*k; box(x,0,4,275,0x171032); box(x+4,0,1,275,0x9c4476);
    }
    box(0,242,W,78,0x180e30);
    for(int i=0;i<65;i++)box(W*rand01(i),245+rand01(i+232)*75,8+35*rand01(i+77),1+rand01(i+9)*2,i%2?0x4788a8:0xb73767,.7);
    for(int i=0;i<130;i++){
        double x=rand01(i+333)*550,y=fmod(550*rand01(i+999)+320*t/tau,320);
        line(x,y,x-3,y+12,0x7adcf0,.8,.45);
    }
    at(132,154);
    glow(0,-2,154,0x29e4ff,.7);roundbox(-79,-108,158,225,7,0x100f32);
    roundbox(-74,-105,148,218,5,0xd33165);box(-70,88,140,24,0x951f4a);
    roundbox(-65,-94,130,30,4,ivory);text(0,-71,"SODA",24,0xdd274f);
    box(-65,-56,130,100,0x161534);
    const C colors[]={0xfa607d,0x2ac4c6,0xfeaa43,0x6579de};
    for(int j=0;j<3;j++) {
        double y=-54+j*33;
        box(-62,y,124,24,0x7beedb);
        for(int k=0;k<7;k++){
            double x=-54+18*k;
            roundbox(x-6,y+3,12,21,2,colors[(k+j)%4]);box(x-5,y+4,10,1,ivory);box(x-5,y+22,10,1,ivory);
            dot(x,y+12,4,ivory);line(x-4,y+20,x-4,y+6,0xffffff,1,.7);
            dot(x,y+28,2.2,k==int(7*t/tau)?0xff4a75:0xffff7d);
        }
    }
    roundbox(-44,57,68,20,4,0x211532);box(-39,60,59,5,0x79335a);dot(50,66,10,0xffc74c);dot(50,66,6,ink);back();
    for(int k=0;k<5;k++){
        double x=267+55*k,y=18+10*sin(k*1.2);
        glow(x,y,50,0xff802f,.6);oval(x,y,18,25,0xff613f);
        for(int j=-3;j<=3;j++)line(x-14,y+j*5,x+14,y+j*5,0xffdd77,1.8);
        box(x-10,y+23,20,5,ink);line(x,y+27,x,y+39,0xfc4458,3);
    }
    box(243,226,270,35,0x401839);box(243,226,270,6,0xf87844);box(243,239,270,3,0xcf3556);
    at(375,164);
    for(int j=0;j<5;j++){
        double x=-52+j*24,a=sin(2*t+j);
        curve(x,0,x+32*a,-31,x-26*a,-46,x+6,-80+14*a,0xffe4ce,3,.55);
    }
    save();CGContextClipToRect(dc,CGRectMake(-95,0,190,65));
    oval(0,2,94,62,0xd93a52);clip(0,2,94,62);
    for(int j=-7;j<8;j++)poly({{j*14.,23},{j*14.+7,39},{j*14.+14,23}},ivory);back();
    roundbox(-36,49,72,10,4,0x80244a);oval(0,0,97,28,ivory);oval(0,1,89,22,0xe76825);
    for(int i=0;i<8;i++)curve(-68+i*4,0,-60+5*i,20,25+i,-20,45+i*4,1,0xffdb62,2);
    for(int i=0;i<24;i++)dot(-62+120*rand01(i+46),-10+20*rand01(i+90),3,0x539453);
    oval(-32,-3,22,14,0xfff9d7);oval(-32,-3,11,8,0xffae11);
    line(21,-6,81,-90+3*sin(t),0xfdd28d,4);line(27,-4,98,-82+4*sin(t),0xff905b,4);back();
}

void tide(){
    gradient(0x20cbb9,0x10326b);
    for(int i=-1;i<7;i++){
        double x=90*i+14*sin(t+i);
        poly({{x,0},{x+24,0},{x-40,245},{x-110,245}},0xbcfff6,.10);
        curve(x-20,8,x,-3,x+40,18,x+92,9,0xc8ffff,3,.41);
    }
    for(int i=0;i<70;i++){
        double x=rand01(i+792)*W+6*sin(t+i), y=fmod(rand01(i+183)*H+H-320*t/tau,320);
        double r=1+5*rand01(i+25);
        rim(x,y,r,0x9ee9e5,.8,.65);dot(x-r*.3,y-r*.4,r*.26,0xffffff,.75);
    }
    for(int i=0;i<30;i++){
        double x=20*i, y=208+80*rand01(i+45);
        oval(x,H,40,H-y,0x15517a);
        curve(x,H,x+34,258,x-14,260,x+14*sin(t+i),y-20,i%2?0x127679:0x043c58,8);
    }
    at(135+12*sin(t),145+12*cos(t),.08*sin(t));
    const C black=0x1b2644, orange=0xff7139;
    for(int s:{-1,1}){
        at(-20,0);CGContextScaleCTM(dc,1,s);
        oval(-6,35,49,24,black);oval(-6,33,46,22,orange);
        for(int k=0;k<11;k++)line(-39+k*6,35,-45+k*7,54-abs(k-5),0xc43547,1.2);
        back();
    }
    at(-65,0,.35*sin(3*t));oval(-22,0,26,36,black);oval(-20,0,22,31,orange);
    for(int i=-3;i<=3;i++)line(-10,0,-36,i*7,0xffb633,2);back();
    oval(0,0,78,49,black);oval(0,0,74,45,orange);
    save();clip(0,0,74,45);
    for(int i=-1;i<=1;i++){
        double x=i*40-6;
        for(int k=0;k<2;k++)curve(x,-52,x-19,-11,x+22,24,x-10,56,k?ivory:black,k?14:23);
    }
    glow(10,-35,87,0xffdc54,.44);back();
    at(-3,8,.36*sin(3*t));oval(-7,10,25,14,black);oval(-6,9,22,11,0xfc8d26);
    for(int i=-1;i<=1;i++)line(9,9,-21,9+5*i,0xffc46c,1.6);back();
    dot(49,-10,11,0xffecd1);dot(51,-10,8,black);dot(54,-13,3,0xffffff);
    curve(55,11,59,16,65,16,70,13,black,2);back();
    at(379+10*cos(t),139+15*sin(t));
    glow(0,0,125,0xff7aaa,.55);
    for(int k=-5;k<=5;k++){
        double x=k*10, w=sin(2*t+k*.45);
        curve(x,2,x-35*w,49,x+31*w,60,x-15*w,90+21*cos(t+k),k%2?0xff80c9:0xffd4c3,k%2?3.2:4.5,.9);
    }
    double r=65+5*cos(2*t);
    save();CGContextClipToRect(dc,CGRectMake(-80,-90,160,99));
    oval(0,6,r,69,0xff8fb9);
    for(int i=-4;i<=4;i++)ring(0,8,r*(.14+.21*abs(i)),67,i%2?0xffcbcf:0xf760ad,2,.8);
    glow(-24,-47,47,0xffffe7,.8);back();
    for(int k=-4;k<=4;k++)oval(k*r*.22,6,r*.12,9+3*cos(t+k),k%2?0xf070b3:0xffbad1);
    for(int i=0;i<25;i++){
        double x=100*rand01(i+29)-50, y=-44+39*rand01(i+121);
        dot(x,y,1.2+2*rand01(i+300),ivory,.85);
    }
    back();
    for(int i=0;i<22;i++){
        double x=i*25,y=243+rand01(112+i)*58;
        C c=i%3?0x052948:0xf26565;
        curve(x,335,x+16,300,x-16,286,x+10*sin(t+i),y,c,8);
        curve(x,318,x-4,290,x-20,310,x-17,y+11,c,5);
    }
}
void cloud(double x,double y,double s,C c){
    at(x,y,0,s);
    oval(-5,0,66,11,c);dot(-31,-7,16,c);dot(-7,-16,24,c);dot(19,-7,16,c);oval(42,-1,22,8,c);
    back();
}
void hills(double y,double a,double phase,C c){
    paint(c);CGContextMoveToPoint(dc,-4,H);
    for(int j=-4;j<W+5;j+=3) CGContextAddLineToPoint(dc,j,y+a*(.64*sin(j*.018+phase)+.28*cos(j*.035+phase)+.09*sin(j*.115)));
    CGContextAddLineToPoint(dc,W+4,H);CGContextFillPath(dc);
}
void local(){
    gradient(0x59b9e7,0xfff3ac,0,206);
    dot(376,76,45,0xffe887);
    for(int i=0;i<4;i++)cloud(i*160+30+20*sin(t),56+24*cos(2*i),.65+.17*(i%3),0xfff6e0);
    hills(135,35,4,0x538ab1);hills(161,31,1,0x427986);
    for(int j=0;j<3;j++){
        double x=41+j*61.,y=99-10*sin(j);
        poly({{x-54,150},{x,y},{x+58,150}},0x6f9fb6);
        poly({{x-20,y+19},{x,y},{x+24,y+21},{x+8,y+15},{x,y+20},{x-8,y+12}},ivory);
    }
    hills(192,37,2,0x3d9363);
    at(379,134);
    poly({{-20,-2},{20,-2},{36,91},{-38,91}},ivory);
    poly({{10,0},{20,0},{36,91},{21,91}},0xe1b777);
    poly({{-30,0},{0,-29},{30,0}},0xb33234);
    for(int i=0;i<3;i++)roundbox(-5,11+26*i,10,15,4,0x396677);
    box(-40,47,80,4,0x642b2c);
    for(int i=0;i<11;i++)line(-38+7.5*i,37,-38+7.5*i,48,0x642b2c,1.4);
    line(-40,37,40,37,0x642b2c,2);
    for(int j=0;j<4;j++){
        at(0,0,t+j*tau/4+.46);
        box(0,-2,78,4,0x603036);box(21,-18,54,16,0xfff4c6);
        for(int i=0;i<8;i++)box(21+i*7.4,-18,1.6,18,0x9f5436);
        box(20,-18,56,2,0x8e4136);box(20,-10,56,1,0x8e4136);back();
    }
    dot(0,0,8,0x943d38);dot(0,0,4,ivory);back();
    hills(224,12,3,0x8abd3f);
    for(int i=0;i<48;i++){
        double x=rand01(i+412)*W,y=221+rand01(i+38)*26;
        dot(x,y,3,0xffc634);dot(x,y,1.1,0xfffaab);
    }
    box(0,251,W,80,0x3288a0);
    for(int i=0;i<99;i++)box(W*rand01(i+386)+6*cos(i+3*t),253+65*rand01(i+99),18*rand01(i+79),1.5,0x93d4c6);
    box(0,231,512,22,0x563e42);box(0,231,512,5,0xd3894f);
    for(int k=0;k<7;k++){
        box(90*k-4,249,12,76,0x614c42);
        line(90*k,311,90*k+46,249,0x784537,6);
        line(90*k,249,90*k+45,311,0x784537,6);
    }
    at(115+15*sin(t),176+sin(4*t));
    for(int i=0;i<3;i++){
        at(-185*i,0);
        for(int j=-2;j<3;j++){dot(j*33,44,12,ink);rim(j*33,44,7,0xb5bec3,2);dot(j*33,44,3,0x687282);}
        roundbox(-102,-43,191,86,13,0xef4531);
        roundbox(-101,-33,189,49,7,ivory);box(-101,22,189,4,0xffc647);
        for(int j=0;j<6;j++){
            double x=-94+30*j;
            roundbox(x,-26,25,32,4,0x153856);
            poly({{x,-22},{x+10,-22},{x+23,4},{x+14,4}},0x3b7796);
            line(x+13,-26,x+13,5,ivory,1.8);
        }
        box(-70,-48,103,5,0x5d4950);
        for(int s:{-1,1})dot(80,s*5+32,3,0xffed7b);
        text(-12,39,"08   •   LOCAL",10,ivory);back();
    }back();
    for(int j=0;j<3;j++){
        double x=12+j*232; box(x,89,5,140,0x433841);box(x-8,96,24,4,0x433841);
        curve(x,99,x+50,121,x+180,118,x+232,99,0x433841,1.3);
    }
    hills(320,23,1,0x184d4a);
}
void gear(double x,double y,double r,int n,double a,C c){
    at(x,y,a);
    for(int k=0;k<n;k++){
        at(0,0,tau*k/n);
        double d=r*1.6/n;poly({{r-5,-d},{r+5,-d*.8},{r+5,d*.8},{r-5,d}},c);back();
    }
    dot(0,0,r,c);dot(0,0,r*.80,0x28152d);rim(0,0,r*.88,0xffeca3,1.3);
    for(int k=0;k<6;k++)line(p(0,0),polar(0,0,r*.84,k*tau/6),c,r*.13);
    dot(0,0,r*.31,c);dot(0,0,r*.18,0x673039);dot(0,0,r*.08,0xffdda0);back();
}
void clockwork(){
    gradient(0x150e2e,0x541d33);
    for(int j=0;j<24;j++)line(j*36,-8,j*36-350,340,0xb36742,.8,.3);
    for(int j=0;j<3;j++){
        double u=9+j*5;
        line(u,u,W-u,u,0xb77546,1);line(W-u,u,W-u,H-u,0xb77546,1);
        line(W-u,H-u,u,H-u,0xb77546,1);line(u,H-u,u,u,0xb77546,1);
    }
    for(int s:{-1,1})for(int q:{-1,1}){int x=256+s*216,y=160+q*122;rim(x,y,18,0xeaa659,2);star(x,y,10,0xffdea3);}
    for(int x:{133,376})for(int r:{105,111,119})rim(x,160,r,0xca7545,1);
    gear(369,149,51,24,t,0xef9c3e);gear(439,104,29,12,-2*t,0xffcc73);
    gear(319,216,31,12,-2*t+.5,0xc16347);gear(413,224,35,16,-t*1.5,0xf3904a);
    gear(306,88,30,12,-2*t,0xe6c68d);
    at(133,160);
    dot(0,0,101,0x9c5032);dot(0,0,97,0xffcd72);dot(0,0,91,0x102340);rim(0,0,64,0xa37d54);
    for(int k=0;k<60;k++){
        double a=tau*k/60;
        line(polar(0,0,88,a),polar(0,0,k%5?83:79,a),0xf9cf75,k%5?1:3);
        if(k%5==0){
            P xy=polar(0,0,71,a-tau/4);
            text(xy.x,xy.y+5,k?to_string(k/5).c_str():"12",13,ivory);
        }
    }
    text(0,-36,"SOLAR",9,0xe4bd8d);
    rim(0,35,19,0xe9c47f,1.6);for(int i=0;i<12;i++)dot(15*cos(i*tau/12),35+15*sin(i*tau/12),1,ivory);
    line(p(0,35),polar(0,35,15,4*t),0xe35b31,2.5);
    line(p(0,0),polar(0,0,56,t+.35),0xffd68b,5);
    line(p(0,0),polar(0,0,40,-2.45+.38*sin(t)),ivory,7);
    line(polar(0,0,-16,t*3),polar(0,0,75,t*3),0xff623e,2);
    dot(0,0,7,0xf0a135);dot(0,0,3,ivory);back();
}

void leaf(double x,double y,double a,double l,double r,C c,C vein){
    at(x,y,a);
    paint(c);CGContextMoveToPoint(dc,0,0);CGContextAddCurveToPoint(dc,-r,-l*.35,-r,-l*.79,0,-l);
    CGContextAddCurveToPoint(dc,r,-l*.79,r,-l*.35,0,0);CGContextFillPath(dc);
    line(0,0,0,-l*.93,vein,1.35,.75);
    for(int k=1;k<7;k++)for(int s:{-1,1})line(0,-l*k/9,s*r*.61*sin(k*.37),-l*(k+1.24)/9,vein,1,.63);
    back();
}
void flower(double x,double y,double rad,C c){
    at(x,y,.055*sin(2*t));
    for(int j=0;j<3;j++) for(int k=0;k<18;k++){
        double q=rad*(1.-.25*j);
        at(0,0,(k+.5*j)*tau/18);
        oval(0,-q*.55,q*.15,q*.48,mix(c,0xffbe5a,j*.22));
        curve(-2,-q*.25,0,-q*.6,1,-q*.75,1,-q*.88,0x8b2049,1.65,.53);back();
    }
    dot(0,0,rad*.25,0x652841);
    for(int i=0;i<78;i++){
        double r=rad*.22*sqrt(i/78.);
        dot(r*cos(i*2.4),r*sin(i*2.4),rad*.022,i%3?0xffdf6e:0xff8d26);
    }back();
}
void garden(){
    gradient(0xfff1d2,0xe9c99f);
    for(int k=0;k<9;k++) {
        double x=k*72-35;
        leaf(x,365,.45*cos(k)+.06*sin(t),130+42*sin(k*3.55),67,0x86ad76,0xffdd91);
        leaf(x,-32,3.5+.55*sin(k),93+23*cos(k*3.17),45,0x5a9d72,0xffefa8);
    }
    curve(466,340,347,277,380,162,355,102,0x20604f,8);
    leaf(410,312,-.85,159,50,0x286b57,0x95c071);
    leaf(383,239,1.,120,47,0x40895f,0xd2d778);
    flower(471,217,49,0xe47134);flower(361+4*sin(t),136,75,0xde3042);
    flower(270,224+5*sin(2*t),41,0xff852d);
    at(122+10*cos(t),161+10*sin(2*t),-.17);
    for(int i=0;i<7;i++){
        at(-25,16,.75+i*.09);
        oval(0,40,6,50,i%2?0x154869:0x234c51);oval(0,77,4,6,ivory);back();
    }
    for(int j=0;j<2;j++){
        if(j){
            at(0,0,-.36);oval(0,0,61,29,0x14575b);
            oval(9,11,42,18,0x2ba18c);oval(40,5,23,20,0xed5839);back();
            poly({{57,-20},{156,-9},{61,-14}},0x182f39);
            dot(47,-21,23,0x007462);oval(51,-30,13,9,0x30a588);
            dot(55,-21,6,ivory);dot(56,-21,4,ink);dot(58,-23,1.4,ivory);
            for(int i=0;i<23;i++)dot(25*rand01(i),19*rand01(i+97)-1,1.4,0xb9dfa7);
        }
        for(int k=0;k<11;k++){
            at(0,-8,(-.24-.067*k-.23*j)+.61*sin(t*7+j*.5));
            double len=90-3.8*k;
            oval(0,-len*.48,8,len*.58,mix(0x133654,0x18b99e,(k+1)*.074));
            line(0,-10,0,-len,0x88d6af,1.15);back();
        }
    }
    back();
    for(int k=0;k<42;k++)dot(W*rand01(k+96)+9*sin(t+k),H*rand01(k+15)+4*cos(t+k),1.6,0xffbd24);
}
void studio(){
    gradient(0xff9d52,0xe64c40);
    for(int k=0;k<21;k++)line(-20,k*20,560,-190+k*20,0xffcb70,1,.48);
    roundbox(16,43,480,248,16,0x913740);
    roundbox(16,35,480,248,16,0xf4dfb3);
    roundbox(23,41,468,232,12,0x1b293e);
    for(int x:{34,478})for(int y:{53,261}){dot(x,y,4,ivory);line(x-2,y+2,x+2,y-2,ink,1.6);}
    at(134,156);
    dot(0,0,103,0xe47d4c);dot(0,0,97,0x0d1020);
    for(int i=0;i<38;i++)rim(0,0,36+1.57*i,i%4?0x293452:0x3f4961,.8);
    for(int j=0;j<2;j++){
        at(0,0,-.82+tau/2*j);poly({{0,0},{-24,-91},{24,-91}},ivory,.15);back();
    }
    for(int i=0;i<92;i++)dot(100*cos(i*tau/92+t),100*sin(i*tau/92+t),1.65,ivory);
    at(0,0,t);dot(0,0,35,0x1db7b1);rim(0,0,30,0x144564,1.2);
    text(0,-9,"SIDE",10,ink);text(0,19,"A",15,ivory);dot(0,0,4,ivory);back();back();
    dot(241,76,15,0x0d1121);dot(241,76,10,0xa8cccb);
    line(241,76,224,172,ivory,5);line(224,172,202,198,ivory,5);
    line(211,189,196,206,0xff7a49,11);
    at(376,145);
    roundbox(-93,-73,186,146,7,0x050f23);
    for(int j=0;j<8;j++)line(-87,-68+j*12,87,-68+j*12,0x264455);
    for(int i=0;i<16;i++)line(-84+11*i,-64,-84+11*i,-4,0x264455);
    for(int i=-84;i<84;i++){
        auto wave=[](double x){return -35+14*sin(3*t+x*.16)+10*cos(x*.055-2*t)+3*sin(x*.43+5*t);};
        line(i,wave(i),i+1,wave(i+1),0x39f0c0,2.0);
    }
    for(int i=0;i<22;i++){
        int count=2+int(3*(1+sin(i*.68-3*t))+2*(1+sin(i*.94+6*t)));
        for(int k=0;k<count;k++)box(-86+i*7.9,62-k*5,6.3,3.7,k<5?0x54dcaf:k<8?0xffcc64:0xf25349);
    }
    text(0,-81,"W A V E     /     0 7",9,ivory);
    for(int i=0;i<4;i++){
        at(-68+i*45,97,.5*sin(t*2+i)-.65);
        dot(1,1,18,0x0b162b);dot(0,0,15,i==0?0xf96540:0xe5d9ac);
        rim(0,0,12,0x678489);line(0,-5,0,-14,0x192b3d,2.7);back();
    }back();
}
void swell(double y,double amp,double phase,C c){
    paint(c);CGContextMoveToPoint(dc,-4,H+1);
    for(int j=-4;j<W+5;j+=3)
        CGContextAddLineToPoint(dc,j,y+amp*(sin(.055*j+phase)+.38*sin(.11*j+phase*2)));
    CGContextAddLineToPoint(dc,W+4,H+1);CGContextFillPath(dc);
}
void beacon(){
    gradient(0x101941,0x247d92,0,230);stars(180,205,0xffedbd);
    glow(392,76,121,0x9bd4ef,.3);dot(392,76,37,0xffe3a6);
    for(int i=0;i<10;i++)dot(396+25*cos(i),74+18*sin(i*2.3),4*rand01(i),0xeeb673,.65);
    hills(220,27,.6,0x1b415f);
    for(int i=0;i<4;i++)swell(227+i*6,4,2*t+i,mix(0x227e93,0x133456,i*.25));
    at(121,97);
    double q=sin(t)*.44;
    at(0,0,q);poly({{0,-4},{423,-48},{423,38},{0,4}},0xffd48a,.3);back();
    glow(0,0,77,0xffb846,.6);
    poly({{-16,14},{17,14},{33,140},{-34,140}},ivory);
    for(int k=0;k<3;k++){
        double y=30+k*38,r=18+5*k;
        poly({{-r,y},{r,y},{r+3,y+19},{-r-3,y+19}},0xd84b3a);
        roundbox(-4,y-1,9,14,4,0x172d47);
    }
    poly({{6,14},{17,14},{33,140},{14,140}},ink,.28);
    box(-26,11,52,6,ink);box(-16,-14,32,25,0xffc53b);
    for(int s:{-1,1})line(s*15,-14,s*15,12,ink,3);
    box(-20,-18,40,6,ink);poly({{-22,-18},{0,-32},{23,-18}},0xea5d3d);
    line(0,-29,0,-41,ink,3);dot(0,-40,3,0xff8b4e);dot(0,0,9,0xfff4c4);
    roundbox(-10,115,20,32,9,ink);back();
    poly({{0,223},{61,201},{73,222},{141,221},{190,237},{224,280},{0,296}},0x0d243f);
    for(int i=0;i<16;i++){
        double x=rand01(i+812)*163,y=230+rand01(i+86)*35;
        poly({{x-20,y+10},{x,y-12},{x+22,y+4}},i%2?0x1f445d:0x152f4c);
    }
    at(375+10*sin(t),211+5*sin(t*3),.11*sin(3*t));
    poly({{-94,-2},{89,-2},{64,26},{-65,26}},0x101e3c);
    line(-88,2,83,2,0xf29f48,4);
    line(-6,-120,-6,0,0xa46c4d,4);
    poly({{-10,-116},{-10,-10},{-89,-10}},ivory);
    poly({{-1,-99},{0,-12},{74,-12}},0xff9d50);
    for(int i=0;i<3;i++)line(-13,-95+i*29,-28-i*21,-14,0xd9a86e,1.4);
    line(0,-95,74,-12,ivory,1.5);poly({{-6,-120},{31,-111},{-6,-103}},0xe15543);
    for(int i=0;i<7;i++)dot(-55+i*18,13,3,0xffcd62);
    back();
    for(int i=0;i<9;i++){
        double y=242+i*11;
        swell(y,7,3*t+i*1.8,i%2?0x154369:0x16768d);
        for(int j=0;j<11;j++){
            double x=j*50+12*cos(t*3+j);
            line(x,y,x+24,y-2,0xb2ecd8,1.4,.65);
        }
    }
}

struct Vec {
    double x,y,z;
    Vec turn(double a,double b)const{
        double u=x*cos(a)-z*sin(a),v=x*sin(a)+z*cos(a);
        return {u,y*cos(b)-v*sin(b),v*cos(b)+y*sin(b)};
    }
    P project()const{return {x*320/(320-z),y*320/(320-z)};}
};
struct Face {Vec a,b,c;C fill;double depth()const{return a.z+b.z+c.z;}};
void neon(){
    gradient(0x100f39,0x8e266c,0,205);stars(213,133,0xffa8ef);
    glow(260,96,119,0xff5a8a,.8);
    save();clip(256,90,68,68);gradient(0xffde5d,0xfa3094,32,154);
    for(int i=1;i<9;i++)box(170,74+i*10,170,i*.78,0x692369);back();
    for(int i=0;i<19;i++){
        double x=i*31-12,y=135+52*rand01(i+37);
        poly({{x-76,214},{x,y},{x+103,214}},0x30134d);
        line(x,y,x-76,214,0xe34aec,1.1);
    }
    box(0,208,W,112,0x180d42);line(0,208,W,208,0xff52de,2);
    for(int i=-15;i<=15;i++)line(256+i*8,208,256+i*47,320,0x964cd9,1.1);
    for(int i=0;i<10;i++){
        double q=fmod(i+2*t/tau,10.)/10;
        box(0,209+111*q*q,W,1+q,0xc44ae9);
    }
    for(int side=0;side<2;side++){
        at(side?380:127,153+9*sin(2*t+side));
        glow(0,0,119,side?0xfc7df4:0x3fb2ff,.57);
        vector<Face> tris;
        if(!side){
            auto torus=[](int i,int j) {
                double a=tau*i/30,b=tau*j/14,r=60+23*cos(b);
                return Vec{r*cos(a),r*sin(a),23*sin(b)}.turn(.83+.37*sin(t),t);
            };
            for(int i=0;i<30;i++)for(int j=0;j<14;j++){
                Vec a=torus(i,j),b=torus(i+1,j),c=torus(i+1,j+1),d=torus(i,j+1);
                C col=mix(0x132269,0x78ffe7,.5+.47*cos(j*.449+t));
                tris.push_back({a,b,c,col});tris.push_back({c,d,a,mix(col,0xa632d0,.22)});
            }
        }else{
            auto cut=[](int i,int j){
                double a=tau*(i+(j%2)*.5)/9,r=j==0||j==4?0:j==2?73:53;
                return Vec{r*cos(a),(j-2)*44.,r*sin(a)}.turn(t,.44*sin(2*t));
            };
            for(int i=0;i<9;i++)for(int j=0;j<4;j++){
                Vec a=cut(i,j),b=cut(i+1,j),c=cut(i+1,j+1),d=cut(i,j+1);
                C col=mix(0x6e117f,0xffb96d,.48+.4*cos(i+3*t+j*.66));
                tris.push_back({a,b,c,col});tris.push_back({c,d,a,mix(col,0xf734b8,.76)});
            }
        }
        sort(tris.begin(),tris.end(),[](auto &a,auto &b){return a.depth()<b.depth();});
        for(auto &tri:tris){
            P a=tri.a.project(),b=tri.b.project(),c=tri.c.project();
            poly({a,b,c},tri.fill);pen(side?0xffb4f2:0x69fafa,.75,.85);path({a,b,c,a});CGContextStrokePath(dc);
        }
        back();
    }
}
void air(){
    gradient(0x6887c5,0xffba9d,0,215);
    dot(249,93,58,0xffdf9c);
    for(int j=0;j<5;j++)cloud(145*j+15*sin(t+j),64+40*sin(j*3.81),.58+.24*cos(j),0xffeac7);
    hills(194,58,.8,0xaf718b);hills(230,56,4.8,0x885f88);hills(272,76,2.2,0x5e4f7c);
    for(int i=0;i<8;i++)cloud(i*79+17*sin(t+i),225+17*cos(i),.5+.27*rand01(i),0xffc598);
    for(int i=0;i<4;i++){
        at(i?154+i*96:117+9*cos(t),i?139+40*cos(t+i):121+10*sin(t),.06*sin(2*t+i),i?.17:1);
        for(int k=-2;k<3;k++)line(k*16,45,k*6,105,0x4e3551,1.5);
        for(int k=9;k>=1;k--){
            double r=77*k/9.;
            C c=k%2?0xe34c39:0xffcd64;
            paint(c);CGContextMoveToPoint(dc,0,77);
            CGContextAddCurveToPoint(dc,-r*.58,62,-r,13,-r,-14);
            CGContextAddCurveToPoint(dc,-r,-104,r,-104,r,-14);
            CGContextAddCurveToPoint(dc,r,13,r*.58,62,0,77);CGContextFillPath(dc);
        }
        for(int j=0;j<7;j++){
            double x=-70+j*20;
            curve(x,-9,x+4,10,x+14,10,x+20,-9,0xfff6c3,2);dot(x,-9,3,ivory);
        }
        roundbox(-16,68,32,8,2,0x63324a);
        poly({{-19,99},{19,99},{14,121},{-14,121}},0x763e42);
        box(-20,99,40,5,0xcb7139);
        for(int j=-2;j<=2;j++)line(j*6,106,j*6,118,0xf29f5c);back();
    }
    at(382+9*cos(t),151+19*sin(t),.17*cos(t));
    for(int k=0;k<3;k++)curve(82,5*k,125,7*k+7*cos(t),152,-5,176,4*k,ivory,2,.7);
    line(4,6,31,48,ink,4);line(-40,5,31,48,ink,3);dot(31,48,13,ink);dot(31,48,6,0xeac56f);
    roundbox(54,-19,21,34,8,0x164364);oval(62,4,32,6,0x0d6075);
    oval(0,4,77,22,0xe24030);poly({{-48,2},{66,2},{-48,13}},0xffecb7);
    dot(25,3,14,ivory);dot(25,3,9,0x17768a);star(25,3,7,ivory);
    oval(0,-15,16,6,0x5b2c3c);dot(6,-24,12,0x7a3c3b);oval(-1,-25,8,5,0xffdf80);
    for(int s:{-1,1})line(-32+30*s,-47,-30+30*s,24,ink,3);
    roundbox(-82,-51,121,11,5,0x006477);box(-75,-51,111,3,0x69cac5);
    roundbox(-67,21,122,13,6,0x0a8490);box(-62,22,109,3,0x8fe0cb);
    oval(-69,4,9,18,0x175375);oval(-81,4,4,46*abs(cos(14*t))+3,ivory);
    dot(-81,4,7,0x19668d);back();
    for(int j=0;j<7;j++)cloud(j*99+16*sin(t),304+12*cos(j),1.23,j%2?0xffe4b7:0xffedd5);
}

using Draw=void (*)();
constexpr Draw compositions[]={aphelion,market,tide,local,clockwork,garden,studio,beacon,neon,air};

void draw(int scene,int tick,FILE *image){
    t=tau*tick/N;
    static array<uint8_t,W*H*4> buf;
    static array<uint8_t,W*H*3> pixels;
    auto layout=CGBitmapInfo(kCGBitmapByteOrder32Big)|CGBitmapInfo(kCGImageAlphaNoneSkipLast);
    dc=CGBitmapContextCreate(buf.data(),W,H,8,W*4,rgb,layout);
    CGContextTranslateCTM(dc,0,H);CGContextScaleCTM(dc,1,-1);
    CGContextSetLineCap(dc,kCGLineCapRound);CGContextSetLineJoin(dc,kCGLineJoinRound);
    compositions[scene]();
    CGContextRelease(dc);
    for(int i=0;i<W*H;i++) for(int j=0;j<3;j++) pixels[i*3+j]=buf[i*4+j];
    fwrite(pixels.data(),1,pixels.size(),image);
}
void sound(int scene,int tick,FILE *pcm){
    // A sixteen-step phrase, FM plucks, bass, resonant drum and bright
    // stereo noise transients. Each scene uses a distinct key and score.
    constexpr int scale[]={0,2,3,5,7,10,12,14,15,17,19,22};
    constexpr int key[]={48,53,51,57,43,55,50,45,41,46};
    constexpr int phrase[][8]={{0,2,4,6,5,4,2,1},{4,6,0,5,2,7,3,4},{0,4,6,7,9,4,2,4},{2,0,3,4,7,4,5,6},
      {6,2,0,4,1,5,6,2},{7,6,4,2,3,5,4,6},{4,4,2,1,0,3,4,5},{0,2,0,4,6,7,6,4},{0,7,4,7,0,9,6,4},{3,6,4,7,2,5,3,4}};
    constexpr int dur=N*step/16;
    int16_t samples[step*2];
    for(int i=0;i<step;i++){
        int now=tick*step+i, k=now/dur;
        double x=double(now%dur)/dur, a=(now%dur)/double(rate);
        double env=(1-exp(-110*x))*exp(-3.3*x)*min(1.,(1-x)*45);
        int note=phrase[scene][k%8]+(k>=8?2:0);
        double f=440*exp2((key[scene]+scale[note]-69)/12.);
        double bass=440*exp2((key[scene]+scale[(k/4+scene)%5]-81)/12.);
        double y=tau*f*a;
        double lead=.25*sin(y+1.55*exp(-9*x)*sin(y*(2+scene%3)))+.09*sin(2*y)+.06*sin(4*y);
        double kick=k%4==0?.32*sin(tau*(58*a-1.1*exp(-80*a)))*exp(-4*x):0;
        double body=.19*sin(tau*bass*a)+.06*sin(2*tau*bass*a);
        for(int ch:{0,1}){
            double pan=.75+.2*sin(k*.79+ch*tau/2);
            double noise=(rand01(now+ch*879+scene*14)-rand01(now+ch*879+scene*14+1))*exp(-15*x);
            double v=env*(pan*lead+kick+body+noise*(k%4==2?.45:.16)+.05*sin((8+ch*2)*y));
            samples[2*i+ch]=int16_t(clamp(int(lrint(v*27500)),-32767,32767));
        }
    }
    fwrite(samples,sizeof(samples),1,pcm);
}
} // namespace

int main(int argc,char **argv){
    if(argc!=6){fprintf(stderr,"scene NUMBER START COUNT RGB PCM\n");return 2;}
    int scene=atoi(argv[1])-1,begin=atoi(argv[2]),n=atoi(argv[3]);
    if(scene<0||scene>=10||n<1||begin<0||begin+n>N) return 2;
    FILE *img=fopen(argv[4],"wb"),*pcm=fopen(argv[5],"wb");
    if(!img||!pcm)return 2;
    rgb=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    for(int i=begin;i<begin+n;i++){draw(scene,i,img);sound(scene,i,pcm);}
    CGColorSpaceRelease(rgb);
    return fclose(img)||fclose(pcm);
}
