/* Stereo tracker and continuous scene integrator for an IN01 performance.
 * One call renders only its supplied span. No seek into an unreleased buffer.
 * The state is copyable so a coarse view can be committed at each boundary. */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
constexpr int sr=48000, ns=800, table_size=32768;
constexpr double tau=6.283185307179586;
const auto wave=[] {
    std::array<float,table_size> a{};
    for(int i=0;i<table_size;i++) a[i]=std::sin(tau*i/table_size);
    return a;
}();
float sine(double x) { return wave[uint32_t(int64_t(x*table_size)) & (table_size-1)]; }
float Hz(int midi) {return 440.f*std::exp2((midi-69)/12.f);}
float saturate(float x) { return x*std::sqrt(1.f/(1.f+x*x)); }
float onepole(float &v,float target,float mix) {return v+=(target-v)*mix;}
float oscillator(double &phase,float freq) {
    phase+=freq/sr;
    if(phase>=1) phase-=1;
    return sine(phase);
}

struct String {
    double phase=0, second=0;
    float speed=0, target=0, gain=0, wanted=0;
    void key(int midi) {target=Hz(midi);wanted=1;if (!speed) speed=target;}
    float play(float detune,float lfo){
        onepole(gain,wanted,.00022f);
        float f=onepole(speed,target,.001f);
        float p=oscillator(phase,f*(1.f+detune+.0009f*lfo));
        float q=oscillator(second,f*(1.003f-detune));
        return gain*(.52f*p+.36f*q+.20f*sine(2*phase+.06f*p)+.085f*sine(3*second));
    }
};

struct Bell {
    double phase=0;
    float hz=0, env=0, attack=0, decay=.99987f, fm=.25f;
    void key(int note, float timbre, float amp, float fall) {
        phase=0; hz=Hz(note); env=amp; attack=0; decay=fall; fm=timbre;
    }
    float play(float lfo){
        attack+=.018f*(1-attack);
        env*=decay;
        phase+=hz*(1.f+lfo*.0025f)/sr;
        if(phase>=1)phase-=1;
        float mod=sine(2*phase+.04f*sine(4*phase));
        return env*attack*(.78f*sine(phase+fm*env*mod)+.22f*sine(phase*3+fm*.39f*mod));
    }
};

struct Delay {
    std::array<float,32768> data{};
    int head=0;
    float damp=0;
    float read(int distance){return onepole(damp,data[(head-distance)&32767],.46f);}
    void put(float x) {data[head]=x;head=(head+1)&32767;}
};

struct Prism {
    int tonic, tick=0, chord=1, tone=1, camera=1, lastNote=1, palette=0, lens=4;
    uint32_t noise=19260107;
    String strings[8];
    Bell bells[8];
    int voice=0;
    Delay left, right, room[4];
    double carrier=0,bassP=0,kickP=0,snareP=0;
    float bassFreq=0,bassEnv=0,bassGain=0,bassLP=0,kick=0,knock=0,hat=0,snare=0,air=0,clap=0;
    float lastNoise=0,lastL=0,lastR=0,hpL=0,hpR=0;
    float yaw=0,pitch=.18f,roll=0,drive=0,sweep=0,hue=.53f,warp=0,bloom=0;
    float visualHit=0,light=0,melody=0,attack=0,low=0,cut=0,stretch=0;
    float pan=0,travel=0,arc=0,orbit=0,depth=0;
    explicit Prism(int seed) : tonic(33+seed%6) {}
    int degree(int d,int octave=0) const {
        constexpr int scale[]={0,2,3,5,7,8,10};
        int n=d-1;
        return tonic+scale[n%7]+12*(octave+n/7);
    }
    void event(const int8_t *v,const int32_t *trace) {
        if(v[3]){
            chord=v[3];
            const int offsets[]={0,2,4,8};
            for(int j=0;j<4;j++){
                int pitch=degree(chord+offsets[j],1);
                strings[2*j].key(pitch); strings[2*j+1].key(pitch);
            }
        }
        if(v[4]){
            bassFreq=Hz(degree(v[4]));
            while (bassFreq>106)bassFreq*=.5f;
            bassEnv=1;low=1;
        }
        if(v[10])tone=v[10];
        if(v[5]){
            lastNote=v[5];melody=1;
            bells[voice++%6].key(degree(lastNote,2),.07f+.025f*tone,1.f,.999874f);
        }
        if(v[11]){
            bells[6+(voice&1)].key(degree(v[11],3),.125f,.64f,.99978f);
        }
        int drum=v[6];
        if(drum&1){kick=knock=visualHit=1;kickP=0;}
        if(drum&2){snare=air=light=1;snareP=0;}
        if(drum&4)hat=1;
        if(drum&8)clap=1;
        if(v[7])camera=v[7];
        if(v[8])palette=v[8]-1;
        if(v[9])lens=v[9];
        if(v[12])bloom=.4f+.11f*v[12];
        if(v[13])sweep=(v[13]-4.5f)*.28f;
        if(v[2])attack=v[2];
        if(v[0])cut=1;
        if(v[15])stretch=(v[15]-4.5f)/4;
        float x=trace[4]/255.f, g=float(trace[5]);
        float target=palette/16.f;
        hue+=.045f*(target-hue-std::round(target-hue));
        yaw+=.0065f+.001f*camera+.004f*attack;
        roll+=.002f+.004f*sweep+.003f*sine(tick/358.);
        onepole(pitch,(camera%4-1.5f)*.24f+(x-.5f)*.18f,.035f);
        onepole(warp,sweep,.09f);
        onepole(orbit,(camera-1)/11.f,.046f);
        onepole(pan,x,.04f);
        onepole(depth,lens/8.f,.055f);
        onepole(arc,g,.055f);
        travel+=.045f+.055f*visualHit+.009f*low+.006f*depth;
        drive+=.012f+.003f*lastNote+.006f*warp;
    }
    void controls(const int8_t *v,const int32_t *trace,float *out) {
        const float frame[]={
            tick/60.f, yaw, pitch, roll,
            travel, orbit, depth, hue,
            visualHit, light, melody, low,
            warp, bloom, arc, pan,
            attack, cut, stretch, drive,
            float(chord),float(lastNote),float(tonic),float(tone),
            float(trace[4]),float(trace[5]),float(camera),float(lens),
            float(v[14]),float(v[15]),float(trace[2]),float(v[6])
        };
        std::copy_n(frame,32,out);
        visualHit*=.78f; light*=.85f; melody*=.90f; low*=.88f; attack*=.80f;
        cut*=.85f; bloom*=.89f; stretch*=.84f; sweep*=.977f;
        ++tick;
    }
    void audio(const int16_t *packet,int32_t *out) {
        for(int j=0;j<ns;++j,packet+=2,out+=2){
            noise^=noise<<13;noise^=noise>>17;noise^=noise<<5;
            float white=noise*(2.f/4294967296.f)-1.f;
            float high=white-lastNoise; lastNoise=white;
            float lfo=oscillator(carrier,4.53f);
            float detune=.001f+.00032f*sine(carrier);
            float padL=0,padR=0,pluckL=0,pluckR=0;
            for(int i=0;i<8;++i){
                float s=strings[i].play(i%2?detune:-detune,.7f*lfo);
                float b=bells[i].play(lfo);
                float p=i%2?.28f:.72f;
                padL+=s*p;padR+=s*(1-p);pluckL+=b*p;pluckR+=b*(1-p);
            }
            float kickNote=oscillator(kickP,48.f+132.f*knock);
            float thump=kick*(.76f*kickNote+.11f*knock*white);
            kick*=.999674f;knock*=.9982f;
            float punch=oscillator(snareP,172.f+75.f*snare)*snare;
            float snap=.29f*punch+.23f*air*white;
            float metal=high*.079f*hat+clap*(.115f*white+.05f*high);
            snare*=.99923f;air*=.99962f;hat*=.99831f;clap*=.99951f;
            float osc=oscillator(bassP,bassFreq);
            float buzz=.61f*osc+.34f*sine(bassP*2+.09f*osc)+.14f*sine(bassP*3);
            float bass=onepole(bassLP,buzz,.016f+.22f*bassEnv)*onepole(bassGain,bassEnv,.01f);
            bassEnv*=.999918f;
            float duck=1.f-.83f*kick;
            float center=thump+snap+.53f*bass*duck;
            float dl=left.read(17147),dr=right.read(11731);
            float dryL=.076f*padL+.29f*pluckL;
            float dryR=.076f*padR+.29f*pluckR;
            left.put(dryL+.33f*dr);right.put(dryR+.33f*dl);
            float a=room[0].read(4127),b=room[1].read(6173);
            float c=room[2].read(7789),d=room[3].read(9103);
            room[0].put(.28f*dryL+.39f*(a+b+c+d));
            room[1].put(.28f*dryR+.39f*(a-b+c-d));
            room[2].put(.12f*snap+.39f*(a+b-c-d));
            room[3].put(.1f*(dryL+dryR)+.39f*(a-b-c+d));
            float l=center+.8f*metal+duck*(dryL+.29f*dr+.25f*(a+c))+.000010f*packet[0];
            float r=center+metal+duck*(dryR+.29f*dl+.25f*(b+d))+.000010f*packet[1];
            hpL=l-lastL+.9985f*hpL; hpR=r-lastR+.9985f*hpR;
            lastL=l;lastR=r;
            out[0]=int32_t(8053063.f*saturate(1.45f*hpL));
            out[1]=int32_t(8053063.f*saturate(1.45f*hpR));
        }
    }
};
}
extern "C" {
void *prism_create(int seed){ return new Prism(seed); }
void *prism_copy(const void *ctx){ return new Prism(*static_cast<const Prism *>(ctx)); }
void prism_destroy(void *ctx){delete static_cast<Prism *>(ctx);}
void prism_render(void *ctx,int n,const int8_t *events,const int32_t *trace,
                  const int16_t *packet,int32_t *pcm,float *frames){
    auto &p=*static_cast<Prism *>(ctx);
    for(int i=0;i<n;++i,events+=16,trace+=6,packet+=ns*2,pcm+=ns*2,frames+=32){
        p.event(events,trace);
        p.audio(packet,pcm);
        p.controls(events,trace,frames);
    }
}
}
