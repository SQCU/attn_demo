// Read the controller at the two edges of the entire admitted stream.
// The state histogram bounds traffic, not attribution to a process.
#pragma once
#include <cmath>
#include <ostream>
#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#endif

namespace tile_cost {
struct Traffic {
    double low=NAN,high=NAN;
    double gpu_active=NAN,gpu_top=NAN;
    // Keep integer IOReport counters in their own units. Do not turn
    // unlabelled events into an assumed number of bytes per event.
    struct Count {char name[64],unit[48];int64_t delta;};
    Count raw[16];
    unsigned count=0;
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
    Name unit=sym<Name>("IOReportChannelGetUnitLabel");
    int (*states)(Dict)=sym<decltype(states)>("IOReportStateGetCount");
    CFStringRef (*label)(Dict,int)=sym<decltype(label)>("IOReportStateGetNameForIndex");
    uint64_t (*residency)(Dict,int)=sym<decltype(residency)>("IOReportStateGetResidency");
    int64_t (*value)(Dict,int)=sym<decltype(value)>("IOReportSimpleGetIntegerValue");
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
    void bandwidth(Dict d,Traffic& out) {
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
            bool select=(is(s,CFSTR("DCS BW")) && is(n,CFSTR("AMCC RD+WR"))) ||
                        (is(s,CFSTR("GPU Performance States")) && is(group(d),CFSTR("GPU Stats")));
            if(value && is(group(d),CFSTR("AMC Stats")) && is(s,CFSTR("Perf Counters"))) {
                for(auto key:{CFSTR("TOTAL DCS RD"),CFSTR("TOTAL DCS WR"),
                              CFSTR("PRIM GFX DCS RD"),CFSTR("PRIM GFX DCS WR"),
                              CFSTR("PRIM ANE DCS RD"),CFSTR("PRIM ANE DCS WR")})
                    select|=is(n,key);
            }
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
            if(is(subgroup(d),CFSTR("DCS BW"))) bandwidth(d,out);
            else if(is(subgroup(d),CFSTR("GPU Performance States"))) gpu(d,out);
            else if(value && out.count<16) {
                auto& c=out.raw[out.count++];
                auto u=unit?unit(d):nullptr;
                CFStringGetCString(name(d),c.name,sizeof(c.name),kCFStringEncodingUTF8);
                if(u) CFStringGetCString(u,c.unit,sizeof(c.unit),kCFStringEncodingUTF8);
                c.delta=value(d,0);
            }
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
} // namespace tile_cost
