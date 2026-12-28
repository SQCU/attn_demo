// Read the controller at the two edges of the entire admitted stream.
// The state histogram bounds traffic, not attribution to a process.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

// Elapsed time, aggregate scheduled CPU cycles, retired instructions, and
// edge controller counters. Core cycles and interconnect transfers differ.
namespace field_counters {
struct Sample {
    using Clock=std::chrono::steady_clock;
    Clock::time_point at;
    uint64_t cycles=0,instructions=0,pcycles=0;
    static Sample now() {
        Sample s;
#ifdef __APPLE__
        rusage_info_v6 v{};
        if (!proc_pid_rusage(getpid(),RUSAGE_INFO_V6,reinterpret_cast<rusage_info_t*>(&v))) {
            s.cycles=v.ri_cycles;s.instructions=v.ri_instructions;s.pcycles=v.ri_pcycles;
        }
#endif
        s.at=Clock::now();
        return s;
    }
};
struct Bounds {
    double low=NAN,high=NAN;
};
struct Traffic {
    enum Channel { Total,Read,Write,Agx,Ane0,Ane1,Macc0,Macc1,Pacc,Count };
    Bounds bw[Count];
    double gpu_active=NAN,gpu_top=NAN;
    template<class F> void report(F field) const {
        static const char* labels[]={"controller","controller_read","controller_write",
            "agx","ane_l0","ane_l1","macc0","macc1","pacc"};
        for(unsigned i=0;i<Count;++i) {
            if(!std::isfinite(bw[i].low)) continue;
            field(std::string(labels[i])+"_GB_s_low",bw[i].low);
            field(std::string(labels[i])+"_GB_s_high",bw[i].high);
        }
        field("gpu_active_fraction",gpu_active);field("gpu_top_state_fraction",gpu_top);
    }
};
struct Roof {
    double memory,ane_bw,ane_t,air_bw,air_g;
    static Roof profile() {
        auto get=[](const char* name){
            auto s=std::getenv(name);
            return s?std::strtod(s,nullptr):0.;
        };
        return {get("CCCTOK_DRAM_GB_S"),get("CCCTOK_ANE_GB_S"),get("CCCTOK_ANE_TFLOPS"),
                get("CCCTOK_Q32_GB_S"),get("CCCTOK_Q32_GOPS")};
    }
    // Logical, once per distinct table item in a release, with shared
    // filter coefficients treated as resident. Neither this measure nor
    // the dense sweep measures physical DRAM traffic due to one kernel.
    template<class F> void integer(F field,uint64_t ops,uint64_t bytes,double wall,double tokens_s) const {
        if(!bytes) return;
        double i=double(ops)/bytes;
        field("air_q32_ops_B",i);
        field("air_q32_logical_GB_s",bytes/wall*1e-9);
        if(air_bw>0 && air_g>0) {
            double roof=std::min(air_g,air_bw*i);
            field("air_q32_reference_Gop_s",air_g);
            field("air_q32_reference_GB_s",air_bw);
            field("air_q32_ridge_ops_B",air_g/air_bw);
            field("air_q32_Gop_s_roof",roof);
            field("air_q32_roof_fraction",ops/wall*1e-9/roof);
            if(ops) field("air_q32_roof_tokens_s",tokens_s*roof*1e9/(ops/wall));
        }
    }
    template<class F> void report(F field,const Traffic& t,double flops,double interface_GB_s,double tokens_s) const {
        if(memory>0) {
            auto b=t.bw[Traffic::Total];
            field("dram_GB_s_peak",memory);
            field("controller_peak_fraction_low",b.low/memory);
            field("controller_peak_fraction_high",b.high/memory);
            field("id_bytes_peak_fraction",tokens_s*2e-9/memory);
        }
        if(ane_t>0 && ane_bw>0 && interface_GB_s>0) {
            // The same occupied sites contribute work and interface bytes.
            const double intensity=flops*1e-9/interface_GB_s;
            auto ceiling=std::min(ane_t*1000.,intensity*ane_bw);
            field("ane_reference_TFLOP_s",ane_t);
            field("ane_reference_GB_s",ane_bw);
            field("ane_ridge_FLOP_B",ane_t*1000./ane_bw);
            field("ane_basis_FLOP_B",intensity);
            field("ane_basis_GFlop_s_roof",ceiling);
            field("ane_basis_roof_fraction",flops*1e-9/ceiling);
            field("ane_basis_roof_tokens_s",tokens_s*ceiling*1e9/flops);
            field("ane_basis_compute_fraction",flops*1e-12/ane_t);
        }
    }
};

#ifdef __APPLE__
class Controller {
    using Dict=CFDictionaryRef;
    using Subscription=CFTypeRef;
    void* lib=dlopen("/usr/lib/libIOReport.dylib",RTLD_LOCAL|RTLD_LAZY);
    template<class F> F sym(const char* name) {
        return reinterpret_cast<F>(lib?dlsym(lib,name):nullptr);
    }
    using Name=CFStringRef(*)(Dict);
    Name name=sym<Name>("IOReportChannelGetChannelName");
    Name group=sym<Name>("IOReportChannelGetGroup");
    Name subgroup=sym<Name>("IOReportChannelGetSubGroup");
    int (*states)(Dict)=sym<decltype(states)>("IOReportStateGetCount");
    CFStringRef (*label)(Dict,int)=sym<decltype(label)>("IOReportStateGetNameForIndex");
    uint64_t (*residency)(Dict,int)=sym<decltype(residency)>("IOReportStateGetResidency");
    Dict (*sample)(Subscription,Dict,CFTypeRef)=sym<decltype(sample)>("IOReportCreateSamples");
    Dict (*change)(Dict,Dict,CFTypeRef)=sym<decltype(change)>("IOReportCreateSamplesDelta");
    CFMutableDictionaryRef subscribed=nullptr;
    Subscription connection=nullptr;
    Dict first=nullptr;
    static bool is(CFStringRef a,CFStringRef b) {return a && CFEqual(a,b);}
    template<class F> static void each(Dict d,F f) {
        if(!d) return;
        auto a=static_cast<CFArrayRef>(CFDictionaryGetValue(d,CFSTR("IOReportChannels")));
        for(CFIndex j=0;a && j<CFArrayGetCount(a);++j)
            f(static_cast<Dict>(CFArrayGetValueAtIndex(a,j)));
    }
    static unsigned channel(CFStringRef key) {
        const CFStringRef names[]={CFSTR("AMCC RD+WR"),CFSTR("AMCC RD"),CFSTR("AMCC WR"),
            CFSTR("AGX RD+WR"),CFSTR("ANE L0 RD+WR"),CFSTR("ANE L1 RD+WR"),
            CFSTR("MACC0 RD+WR"),CFSTR("MACC1 RD+WR"),CFSTR("PACC RD+WR")};
        for(unsigned i=0;i<Traffic::Count;++i) if(is(key,names[i])) return i;
        return Traffic::Count;
    }
    void bandwidth(Dict d,Bounds& out) {
        double n=0,lo=0,hi=0,prev=0;
        for(int k=0;k<states(d);++k) {
            auto bound=label(d,k);
            if(!bound) continue;
            double w=residency(d,k),b=CFStringGetDoubleValue(bound);
            lo+=w*prev;hi+=w*b;n+=w;prev=b;
        }
        if(n) {out.low=lo/n;out.high=hi/n;}
    }
    void gpu(Dict d,Traffic& out) {
        double total=0,active=0,top=0;
        long highest=-1;
        for(int k=0;k<states(d);++k) {
            char text[24]{};
            auto tag=label(d,k);
            if(!tag || !CFStringGetCString(tag,text,sizeof(text),kCFStringEncodingUTF8)) continue;
            double t=residency(d,k);
            total+=t;
            if(text[0]!='P') continue;
            active+=t;
            long current=std::strtol(text+1,nullptr,10);
            if(current>highest) {highest=current;top=t;}
        }
        if(total) {out.gpu_active=active/total;out.gpu_top=top/total;}
    }
public:
    Controller() {
        auto copy=sym<Dict(*)(uint64_t,uint64_t)>("IOReportCopyAllChannels");
        auto create=sym<Subscription(*)(CFTypeRef,CFMutableDictionaryRef,CFMutableDictionaryRef*,
                                          uint64_t,CFTypeRef)>("IOReportCreateSubscription");
        if(!copy || !create || !name || !group || !subgroup || !states ||
           !label || !residency || !sample || !change) return;
        auto all=copy(0,0);
        if(!all) return;
        auto selected=CFDictionaryCreateMutableCopy(nullptr,0,all);
        auto channels=CFArrayCreateMutable(nullptr,0,&kCFTypeArrayCallBacks);
        each(all,[&](Dict d){
            const auto n=name(d),s=subgroup(d);
            bool select=(is(s,CFSTR("DCS BW")) && channel(n)<Traffic::Count) ||
                        (is(s,CFSTR("GPU Performance States")) && is(group(d),CFSTR("GPU Stats")));
            if(select) CFArrayAppendValue(channels,d);
        });
        CFDictionarySetValue(selected,CFSTR("IOReportChannels"),channels);
        if(CFArrayGetCount(channels)) connection=create(nullptr,selected,&subscribed,0,nullptr);
        CFRelease(channels);CFRelease(selected);CFRelease(all);
    }
    Controller(const Controller&)=delete;
    ~Controller(){
        if(first) CFRelease(first);
        if(connection) CFRelease(connection);
        if(subscribed) CFRelease(subscribed);
        if(lib) dlclose(lib);
    }
    void begin(){if(connection) first=sample(connection,subscribed,nullptr);}
    Traffic end() {
        Traffic out{};
        if(!first) return out;
        auto last=sample(connection,subscribed,nullptr);
        auto delta=last?change(first,last,nullptr):nullptr;
        each(delta,[&](Dict d){
            if(is(subgroup(d),CFSTR("DCS BW"))) {
                unsigned i=channel(name(d));
                if(i<Traffic::Count) bandwidth(d,out.bw[i]);
            } else if(is(subgroup(d),CFSTR("GPU Performance States"))) gpu(d,out);
        });
        if(delta) CFRelease(delta);
        if(last) CFRelease(last);
        CFRelease(first);first=nullptr;
        return out;
    }
};
#else
struct Controller {void begin(){} Traffic end(){return {};}};
#endif
} // namespace field_counters
