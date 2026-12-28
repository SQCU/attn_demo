// macOS shell. The player and its runtime dependencies can only read bundled
// UI files or an exact match in the original-action index. No listening socket.
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>
#include "session.h"

namespace {
using namespace hs;
using namespace hs::flash;
NSString *str(const std::string& s) { return @(s.c_str()); }
std::string bytes(NSString *s) { return s.UTF8String; }

struct Controller {
    Archive source;
    fs::path sessions;
    NSArray *options;
    std::unique_ptr<Writer> writer;
    std::unique_ptr<tape::Library> replay;
    Comparison comparison;
    Tick expected;
    NSMutableArray *access=[NSMutableArray array];

    Controller(const fs::path& dir,NSArray *args):source(dir),sessions(dir/"flash"/"sessions"),options(args) {
        fs::create_directories(sessions);
    }

    NSDictionary *catalog() const {
        NSMutableArray *movies=[NSMutableArray array],*saved=[NSMutableArray array];
        std::map<std::string,std::string> labels;
        std::ifstream comparisons(sessions.parent_path()/"comparison.tsv");
        std::string row;
        std::getline(comparisons,row);
        while (std::getline(comparisons,row)) {
            auto cells=hs::cells(row);
            if (cells.size()<5) continue;
            labels[cells[2]]="Idle";
            labels[cells[3]]=cells[4]=="0"?"Click · Same trace":"Click · Changed trace";
        }
        for (auto& path:source.movies) {
            const auto& e=source.entry(path);
            [movies addObject:@[str(path),@(e.source_bytes),@(e.total)]];
        }
        for (auto& session:fs::directory_iterator(sessions)) {
            if (!session.is_directory() || session.is_symlink()) continue;
            std::ifstream in(session.path()/"actions.tsv");
            std::string line;
            if (std::getline(in,line) && std::getline(in,line)) {
                auto key=session.path().filename().string();
                [saved addObject:@[str(key),str(cells(line).at(1)),str(labels[key])]];
            }
        }
        return @{@"movies":movies,@"saved":saved,@"args":options};
    }

    id plan() {
        if (!replay || comparison.ticks>=replay->rows.size()) return NSNull.null;
        expected=Tick::read(*replay,comparison.ticks);
        return str(expected.control);
    }
    void close() {
        if (writer) writer->finish();
        replay.reset();
        writer.reset();
    }
    id command(NSArray *a) {
        NSString *op=a[0];
        if ([op isEqual:@"catalog"]) return catalog();
        if ([op isEqual:@"page"]) {
            auto bytes=hs::flash::recover(source,source.entry("pack/archive/data/mspa.json"));
            NSData *data=[NSData dataWithBytesNoCopy:bytes.data() length:bytes.size() freeWhenDone:NO];
            NSDictionary *pages=[NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            NSDictionary *page=pages[@"story"][a[1]];
            return page?@[page[@"title"]?:@"",page[@"media"]?:@[],page[@"next"]?:@[]]:NSNull.null;
        }
        if ([op isEqual:@"open"]) {
            close();
            [access removeAllObjects];
            comparison={};
            auto path=bytes(a[1]);
            source.entry(path);
            if ([a[2] length]) {
                auto name=bytes(a[2]);
                if (name.starts_with(".") || name.find('/')!=std::string::npos || fs::is_symlink(sessions/name))
                    throw std::runtime_error("Unknown session");
                auto dir=sessions/name;
                replay=std::make_unique<tape::Library>(dir,book_name,"",dir/"actions.tsv","interaction");
                if (replay->rows.front().parent!=path) throw std::runtime_error("Different root");
            }
            if ([a[3] boolValue]) {
                auto dir=sessions/bytes([NSString stringWithFormat:@"%.0f-%@",
                    NSDate.date.timeIntervalSince1970*1000,NSUUID.UUID.UUIDString]);
                fs::create_directory(dir);
                writer=std::make_unique<Writer>(source,dir,path);
            }
            return @{@"plan":plan(),@"total":@(replay?replay->rows.size():0)};
        }
        if ([op isEqual:@"live"]) {
            replay.reset();
            return @YES;
        }
        if ([op isEqual:@"tick"]) {
            Tick t;
            t.control=bytes(a[1]);
            t.frame=[a[2] unsignedIntValue];
            NSData *events=[[NSData alloc] initWithBase64EncodedString:a[3] options:0];
            if (!events || events.length%20) throw std::runtime_error("Incomplete AVM event");
            if (events.length) {
                auto p=static_cast<const U8*>(events.bytes);
                t.avm.assign(p,p+events.length);
            }
            if ([a[4] count]) [access addObjectsFromArray:a[4]];
            if (access.count) {
                NSData *d=[NSJSONSerialization dataWithJSONObject:access options:0 error:nil];
                t.links.assign((const char*)d.bytes,d.length);
                [access removeAllObjects];
            }
            if (writer) writer->append(t);
            if (replay) comparison.compare(expected,t);
            return @{@"plan":plan(),@"ids":@(writer?writer->offset:0),@"mismatches":@(comparison.avm)};
        }
        if ([op isEqual:@"close"]) {
            auto c=comparison;
            NSDictionary *summary=@{@"compared":@(c.ticks),@"control":@(c.control),
                @"frame":@(c.frame),@"avm":@(c.avm),@"assets":@(c.asset),@"first":@(c.first),
                @"saved":writer?str(writer->dir.filename()):@"",@"ids":@(writer?writer->offset:0),
                @"wire":@(writer?writer->wire:0),@"bytes":@(writer?writer->bytes:0)};
            auto dir=writer?writer->dir:fs::path{};
            const bool inspect=options.count && writer && writer->ticks;
            close();
            if (inspect) hs::windows(dir,dir/"windows.tsv",16384);
            return summary;
        }
        throw std::runtime_error("Unknown player command");
    }

    NSData *asset(NSString *name,NSURL *url) {
        const auto path=bytes(name);
        bool log=(writer || replay) && [url.path hasPrefix:@"/pack/"];
        if (!source.files.contains(path)) {
            if (log) [access addObject:@[name,@0,@0,url.query?:@""]];
            throw std::runtime_error("Unavailable local asset "+path);
        }
        const auto& e=source.entry(path);
        auto data=hs::flash::recover(source,e);
        if (log) [access addObject:@[name,@(e.source_bytes),@(e.total),url.query?:@""]];
        return [NSData dataWithBytes:data.data() length:data.size()];
    }
};
}

@interface Atlas : NSObject<NSApplicationDelegate,WKURLSchemeHandler,WKScriptMessageHandlerWithReply,WKNavigationDelegate>
- (instancetype)initWithDirectory:(NSString *)dir options:(NSArray *)args;
@end

@implementation Atlas {
    NSWindow *_window;
    WKWebView *_view;
    dispatch_queue_t _io;
    NSMutableSet *_tasks;
    std::unique_ptr<Controller> _state;
    BOOL _measuring;
}
- (instancetype)initWithDirectory:(NSString *)dir options:(NSArray *)args {
    if ((self=[super init])) {
        _state=std::make_unique<Controller>(dir.fileSystemRepresentation,args);
        _io=dispatch_queue_create("org.attn-demo.flash-tapes",DISPATCH_QUEUE_SERIAL);
        _tasks=[NSMutableSet set];
        _measuring=args.count>0;
    }
    return self;
}
- (void)applicationDidFinishLaunching:(NSNotification *)note {
    [self start];
}
- (void)start {
    if (_view) return;
    WKWebViewConfiguration *c=[WKWebViewConfiguration new];
    [c setURLSchemeHandler:self forURLScheme:@"atlas"];
    c.websiteDataStore=WKWebsiteDataStore.nonPersistentDataStore;
    c.mediaTypesRequiringUserActionForPlayback=WKAudiovisualMediaTypeNone;
    c.preferences.inactiveSchedulingPolicy=WKInactiveSchedulingPolicyNone;
    [c.userContentController addScriptMessageHandlerWithReply:self contentWorld:WKContentWorld.pageWorld name:@"tapes"];
    _window=[[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,1190,785)
        styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable|NSWindowStyleMaskResizable
        backing:NSBackingStoreBuffered defer:NO];
    _window.minSize=NSMakeSize(860,580);
    _window.title=@"Closure Atlas    /    Flash";
    _window.releasedWhenClosed=NO;
    _view=[[WKWebView alloc] initWithFrame:_window.contentView.bounds configuration:c];
    _view.navigationDelegate=self;
    _window.contentView=_view;
    if (_measuring) {
        [_window setFrameOrigin:NSMakePoint(-2400,-2400)];
        [_window orderBack:nil];
    } else {
        auto menu=[[NSMenu alloc] initWithTitle:@""];
        auto item=[menu addItemWithTitle:@"Flash Atlas" action:nullptr keyEquivalent:@""];
        item.submenu=[[NSMenu alloc] initWithTitle:@"Flash Atlas"];
        [item.submenu addItemWithTitle:@"Quit Flash Atlas" action:@selector(terminate:) keyEquivalent:@"q"];
        NSApp.mainMenu=menu;
        [_window center];
        [_window makeKeyAndOrderFront:nil];
        [NSApp activate];
    }
    [_view loadRequest:[NSURLRequest requestWithURL:[NSURL URLWithString:@"atlas://library/index.html"]]];
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)app { return YES; }
- (void)applicationWillTerminate:(NSNotification*)note {
    dispatch_sync(_io,^{try {self->_state->close();} catch (std::exception& ex) {fprintf(stderr,"%s\n",ex.what());}});
}
- (void)webView:(WKWebView *)web decidePolicyForNavigationAction:(WKNavigationAction *)action
        decisionHandler:(void (^)(WKNavigationActionPolicy))reply {
    reply([action.request.URL.absoluteString isEqual:@"atlas://library/index.html"] ?
          WKNavigationActionPolicyAllow : WKNavigationActionPolicyCancel);
}
- (void)webViewWebContentProcessDidTerminate:(WKWebView *)web {
    fprintf(stderr,"WebKit process stopped\n");
    if (_measuring) exit(2);
    [web reload];
}
- (void)webView:(WKWebView *)web startURLSchemeTask:(id<WKURLSchemeTask>)task {
    [_tasks addObject:task];
    NSURL *url=task.request.URL;
    if (_measuring) fprintf(stderr,"Read %s\n",url.absoluteString.UTF8String);
    NSString *name=url.path.lastPathComponent;
    NSString *path=[url.path substringFromIndex:1];
    dispatch_async(_io,^{ @autoreleasepool {
        NSString *mime=@"application/octet-stream";
        NSData *data=nil;
        if ([path isEqual:name] && [@[@"index.html",@"stage.js",@"ruffle.js",@"style.css"] containsObject:name]) {
            mime=@{@"html":@"text/html",@"css":@"text/css",@"js":@"application/javascript"}[name.pathExtension];
            data=[NSData dataWithContentsOfFile:[NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:name]];
        } else if ([path isEqual:name] && [name hasPrefix:@"ruffle_web_bg."] && [name hasSuffix:@".wasm"]) {
            mime=@"application/wasm";
            data=[NSData dataWithContentsOfFile:[NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:name]];
        } else if ([path hasPrefix:@"pack/"] || [path hasPrefix:@"reader/pack/"]) {
            auto asset=[path hasPrefix:@"reader/"]?[path substringFromIndex:7]:path;
            try { data=self->_state->asset(asset,url); }
            catch (std::exception& ex) {fprintf(stderr,"%s\n",ex.what());}
            mime=@{@"swf":@"application/x-shockwave-flash",@"mp3":@"audio/mpeg",@"xml":@"text/xml",
                   @"png":@"image/png",@"jpg":@"image/jpeg",@"jpeg":@"image/jpeg",@"gif":@"image/gif",
                   @"mp4":@"video/mp4",@"wav":@"audio/wav"}[name.pathExtension.lowercaseString] ?: mime;
        }
        NSInteger status=data?200:404;
        NSHTTPURLResponse *response=[[NSHTTPURLResponse alloc] initWithURL:url statusCode:status HTTPVersion:@"HTTP/1.1"
            headerFields:@{@"Content-Type":mime,@"Content-Length":@(data.length).stringValue,
                           @"Access-Control-Allow-Origin":@"*",@"Cache-Control":@"no-store"}];
        dispatch_async(dispatch_get_main_queue(),^{
            if (![self->_tasks containsObject:task]) return;
            [self->_tasks removeObject:task];
            [task didReceiveResponse:response];
            if (data.length) [task didReceiveData:data];
            [task didFinish];
        });
    }});
}
- (void)webView:(WKWebView *)web stopURLSchemeTask:(id<WKURLSchemeTask>)task {
    [_tasks removeObject:task];
}
- (void)userContentController:(WKUserContentController *)c didReceiveScriptMessage:(WKScriptMessage *)m
        replyHandler:(void (^)(id,NSString *))reply {
    NSArray *a=m.body;
    if (!m.frameInfo.mainFrame || ![a isKindOfClass:NSArray.class] || !a.count) {reply(nil,@"Unknown caller");return;}
    if ([a[0] isEqual:@"log"] || [a[0] isEqual:@"exit"]) {
        puts([a[1] UTF8String]);fflush(stdout);
        reply(@YES,nil);
        if (_measuring && [a[0] isEqual:@"exit"]) exit([a[2] intValue]);
        return;
    }
    dispatch_async(_io,^{ @autoreleasepool {
        try {
            id result=self->_state->command(a);
            dispatch_async(dispatch_get_main_queue(),^{reply(result,nil);});
        } catch (std::exception& ex) {
            NSString *error=@(ex.what());
            dispatch_async(dispatch_get_main_queue(),^{reply(nil,error);});
        }
    }});
}
@end

int main(int argc,const char **argv) {
    @autoreleasepool {
        try {
            NSArray *args=NSProcessInfo.processInfo.arguments;
            NSString *dir=NSBundle.mainBundle.bundlePath.stringByDeletingLastPathComponent.stringByDeletingLastPathComponent;
            if (argc>1 && !strcmp(argv[1],"--root")) {
                if (argc<=2 || args.count<3) throw std::runtime_error("--root requires a directory argument");
                dir=args[2];
                args=[args subarrayWithRange:NSMakeRange(3,args.count-3)];
            } else args=@[];
            if ([args.firstObject isEqual:@"trace"]) {
                if (args.count<2) throw std::runtime_error("trace requires a session name");
                auto path=fs::path(dir.fileSystemRepresentation)/"flash"/"sessions"/bytes(args[1]);
                tape::Library src(path,book_name,"",path/"actions.tsv","interaction");
                std::cout<<"tick\tcontrol\tframe\tavm_records\tids\tresources\n";
                for (U64 i=0;i<src.rows.size();++i) {
                    auto t=Tick::read(src,i);
                    std::cout<<i+1<<'\t'<<t.control<<'\t'<<t.frame<<'\t'<<t.avm.size()/20<<'\t'
                             <<src.rows[i].total<<'\t'<<t.links<<'\n';
                }
                return 0;
            }
            if ([args.firstObject isEqual:@"windows"]) {
                if (args.count<2) throw std::runtime_error("windows requires a session name");
                auto path=fs::path(dir.fileSystemRepresentation)/"flash"/"sessions"/bytes(args[1]);
                hs::windows(path,path/"windows.tsv",16384);
                return 0;
            }
            [NSApplication sharedApplication];
            [NSApp setActivationPolicy:args.count?NSApplicationActivationPolicyAccessory:NSApplicationActivationPolicyRegular];
            __attribute__((objc_precise_lifetime)) Atlas *delegate=[[Atlas alloc] initWithDirectory:dir options:args];
            NSApp.delegate=delegate;
            if (args.count) [delegate start];
            [NSApp run];
            (void)delegate;
        } catch (std::exception& ex) {
            fprintf(stderr,"%s\n",ex.what());return 1;
        }
    }
    return 0;
}
