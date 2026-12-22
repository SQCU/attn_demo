#include "ccc_config.h"
#import <Foundation/Foundation.h>
#include <stdexcept>

namespace training {
namespace {
void overlay(NSMutableDictionary* dst,NSDictionary* src) {
    for (NSString* k in src) {
        if ([k isEqualToString:@"imports"]) continue;
        if ([src[k] isKindOfClass:NSDictionary.class]) {
            if (!dst[k]) dst[k]=[NSMutableDictionary dictionary];
            overlay(dst[k],src[k]);
        } else dst[k]=src[k];
    }
}
NSDictionary* resolve(NSString* path) {
    NSData* data=[NSData dataWithContentsOfFile:path];
    NSDictionary* obj=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr]:nil;
    if (!obj) throw std::runtime_error(std::string("cannot read ")+path.UTF8String);
    auto* out=[NSMutableDictionary dictionary];
    for (NSDictionary* node in obj[@"imports"]) overlay(out,resolve(node[@"merge"]));
    overlay(out,obj);
    return out;
}
}
Config configure(const std::string& path) {
    @autoreleasepool {
        NSDictionary* root=resolve([NSString stringWithUTF8String:path.c_str()]);
        NSDictionary *model=root[@"decoder"],*source=root[@"input"],*links=root[@"fabric"],
                     *opt=root[@"optimizer"];
        auto m=[&](NSString* key){return [model[key] intValue];};
        auto s=[&](NSString* key){return [source[key] intValue];};
        Config cfg{
            {m(@"width"),m(@"head_dim"),m(@"layers"),m(@"intermediate"),m(@"vocabulary"),
             m(@"memory_rows"),m(@"memory_width"),[model[@"rotary_base"] floatValue],
             [model[@"gradient_gain"] floatValue],[model[@"seed"] unsignedLongLongValue]},
            {},[links[@"port"] intValue],[links[@"memory_mib"] intValue],[links[@"cache_mib"] intValue],
            [opt[@"learning_rate"] floatValue],[opt[@"accumulate"] intValue],
            s(@"predictions"),s(@"contexts"),s(@"documents"),s(@"warm_files"),
            s(@"active_batches"),s(@"threads"),s(@"ahead"),
            [source[@"seed"] unsignedLongLongValue],[source[@"vocabulary"] UTF8String],{},[links[@"feature_cycle"] boolValue]
        };
        for (NSArray* r in links[@"rows"]) {
            auto& row=cfg.grid.emplace_back();
            for (NSNumber* v in r) row.push_back(v.intValue);
        }
        for (NSDictionary* src in source[@"sources"])
            cfg.sources.push_back({[src[@"kind"] UTF8String],[src[@"pack"] UTF8String],
                                   [src[@"owner"] intValue],[src[@"offset"] intValue]});
        return cfg;
    }
}
} // namespace training
