// Offline macOS inspector. Only saved actions, the public spelling table
// and the prefix offsets are needed. No original picture or GIF library.
#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#include "homestuck_tape.h"
#include "cca/field_wire.h"
#include <sstream>

namespace {
using namespace hs;
using namespace cca::field;

struct Cut {U stage,wire,ids;};
struct Entry {
    std::string path;
    U frames;
    std::vector<Cut> cuts;
};
static std::vector<Entry> catalog(const fs::path& root) {
    std::ifstream index(root/"fields/motion.tsv");
    std::string line;
    std::getline(index,line);
    std::vector<Entry> rows;
    while (std::getline(index,line)) {
        std::istringstream in(line);
        Entry e{};
        std::string status;
        std::getline(in,e.path,'\t');
        std::getline(in,status,'\t');
        U w,h;
        if (status!="ok" || !(in>>w>>h>>e.frames)) continue;
        std::istringstream tail(line.substr(line.rfind('\t')+1));
        Cut c;
        char sep;
        while (tail>>c.stage>>sep>>c.wire>>sep>>c.ids>>sep) e.cuts.push_back(c);
        rows.push_back(std::move(e));
    }
    std::sort(rows.begin(),rows.end(),[](const Entry& a,const Entry& b){return a.path<b.path;});
    if (rows.empty()) throw std::runtime_error("No field records in fields/motion.tsv");
    return rows;
}

struct Session {
    fs::path root;
    Vocab book;
    std::vector<Entry> rows;
    std::unique_ptr<Field> field;
    std::unique_ptr<Displays> player;
    U next=0,used=0,wire=0;
    explicit Session(fs::path dir):root(std::move(dir)),rows(catalog(root)) {
        if (!book.load_ccv1(read(root/"clodtok-768.ccv"))) throw std::runtime_error("Missing vocabulary");
    }
    void open(const Entry& entry,U cut,bool key) {
        auto ids=recover(root/"fields"/(entry.path+".u16.zst"),
            cut<entry.cuts.size()?entry.cuts[cut].ids:UINT64_MAX);
        used=ids.size();
        const auto forest=detokenize_ids(ids,book,false);
        wire=forest.wire.size();
        player.reset();
        field=std::make_unique<Field>(detokenize(forest,UINT64_MAX,key));
        next=0;
    }
    CGImageRef image(U tick) {
        if (!player || tick+1<next) {
            player=std::make_unique<Displays>(*field);
            next=0;
        }
        while (next<=tick && player->next()) ++next;
        auto& pixels=player->pixels;
        const auto& c=field->clock;
        auto bytes=CFDataCreate(nullptr,pixels.data(),pixels.size());
        auto provider=CGDataProviderCreateWithCFData(bytes);
        auto colors=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        auto image=CGImageCreate(c.width,c.height,8,32,c.width*4,colors,
            CGBitmapInfo(kCGBitmapByteOrder32Little)|kCGImageAlphaFirst,provider,nullptr,false,
            kCGRenderingIntentDefault);
        CGColorSpaceRelease(colors);
        CGDataProviderRelease(provider);
        CFRelease(bytes);
        return image;
    }
};

NSTextField* label(CGRect box,CGFloat pt,NSFontWeight weight=NSFontWeightRegular) {
    auto text=[NSTextField labelWithString:@""];
    text.frame=box;
    text.font=[NSFont systemFontOfSize:pt weight:weight];
    text.lineBreakMode=NSLineBreakByTruncatingMiddle;
    return text;
}
}

@interface Backdrop : NSView
@end
@implementation Backdrop
- (BOOL)isOpaque {return YES;}
- (void)drawRect:(NSRect)rect {
    [[NSColor windowBackgroundColor] setFill];
    NSRectFill(rect);
}
@end

@interface Inspector : NSObject <NSApplicationDelegate,NSTableViewDataSource,NSTableViewDelegate,NSSearchFieldDelegate>
- (instancetype)initWithDirectory:(NSString*)dir;
- (void)createWindow;
- (void)capture:(NSString*)path;
@end

@implementation Inspector {
    std::unique_ptr<Session> _s;
    std::vector<size_t> _filtered;
    size_t _item;
    NSWindow *_window;
    NSTableView *_table;
    NSSearchField *_search;
    NSTextField *_title,*_detail,*_stage,*_size,*_clock,*_body,*_total;
    NSImageView *_image;
    NSButton *_play,*_hold,*_movies;
    NSSlider *_position,*_depth;
    NSTimer *_timer;
    NSUInteger _cycle;
}
- (instancetype)initWithDirectory:(NSString*)dir {
    if ((self=[super init])) _s=std::make_unique<Session>(dir.fileSystemRepresentation);
    return self;
}
- (void)applicationDidFinishLaunching:(NSNotification*)note {
    [self createWindow];
    [_window center];
    [_window makeKeyAndOrderFront:nil];
    [NSApp activate];
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)app {return YES;}
- (void)createWindow {
    _window=[[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,1160,790)
        styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable
        backing:NSBackingStoreBuffered defer:NO];
    _window.title=@"Closure Atlas    /    Image and motion";
    _window.releasedWhenClosed=NO;
    auto content=[[Backdrop alloc] initWithFrame:_window.contentView.bounds];
    _window.contentView=content;
    auto add=^(NSView* v){[content addSubview:v];};
    NSTextField* name=label(NSMakeRect(20,746,235,30),23,NSFontWeightSemibold);
    name.stringValue=@"Field library";add(name);
    _search=[[NSSearchField alloc] initWithFrame:NSMakeRect(20,708,236,26)];
    _search.placeholderString=@"Filter archive paths";
    _search.delegate=self;add(_search);
    _movies=[NSButton checkboxWithTitle:@"Animations only" target:self action:@selector(filter:)];
    _movies.frame=NSMakeRect(20,676,204,24);_movies.state=NSControlStateValueOn;add(_movies);
    auto scroller=[[NSScrollView alloc] initWithFrame:NSMakeRect(18,49,241,612)];
    scroller.hasVerticalScroller=YES;
    _table=[[NSTableView alloc] initWithFrame:scroller.contentView.bounds];
    _table.headerView=nil;
    _table.rowHeight=28;
    _table.usesAlternatingRowBackgroundColors=YES;
    _table.style=NSTableViewStylePlain;
    _table.columnAutoresizingStyle=NSTableViewFirstColumnOnlyAutoresizingStyle;
    auto col=[[NSTableColumn alloc] initWithIdentifier:@"fields"];
    col.width=220;
    [_table addTableColumn:col];
    _table.delegate=self;_table.dataSource=self;
    [_table sizeLastColumnToFit];
    scroller.documentView=_table;add(scroller);
    _total=label(NSMakeRect(20,14,240,22),13);add(_total);
    _title=label(NSMakeRect(287,744,840,29),22,NSFontWeightMedium);add(_title);
    _detail=label(NSMakeRect(287,716,840,22),14);add(_detail);
    auto stage=[[NSView alloc] initWithFrame:NSMakeRect(288,202,844,498)];
    stage.wantsLayer=YES;
    stage.layer.backgroundColor=[NSColor colorWithWhite:0.12 alpha:1].CGColor;
    stage.layer.cornerRadius=8;
    add(stage);
    _image=[[NSImageView alloc] initWithFrame:NSMakeRect(12,12,820,474)];
    _image.imageScaling=NSImageScaleProportionallyUpOrDown;
    [stage addSubview:_image];
    _play=[NSButton buttonWithTitle:@"Play" target:self action:@selector(play:)];
    _play.frame=NSMakeRect(282,152,91,34);add(_play);
    _position=[NSSlider sliderWithValue:0 minValue:0 maxValue:1 target:self action:@selector(scrub:)];
    _position.frame=NSMakeRect(385,156,448,24);add(_position);
    _clock=label(NSMakeRect(850,155,282,22),14);_clock.alignment=NSTextAlignmentRight;add(_clock);
    _stage=label(NSMakeRect(287,105,130,24),15,NSFontWeightMedium);add(_stage);
    _depth=[NSSlider sliderWithValue:0 minValue:0 maxValue:1 target:self action:@selector(selectCut:)];
    _depth.frame=NSMakeRect(420,97,465,36);_depth.allowsTickMarkValuesOnly=YES;
    _depth.continuous=NO;add(_depth);
    _hold=[NSButton checkboxWithTitle:@"Hold keyframe" target:self action:@selector(selectCut:)];
    _hold.frame=NSMakeRect(945,104,180,25);add(_hold);
    _size=label(NSMakeRect(287,59,844,22),15,NSFontWeightMedium);add(_size);
    _body=label(NSMakeRect(287,25,844,22),14);add(_body);
    _body.textColor=[NSColor secondaryLabelColor];_detail.textColor=_body.textColor;
    [self filter:nil];
}

- (NSInteger)numberOfRowsInTableView:(NSTableView*)table {return _filtered.size();}
- (NSView*)tableView:(NSTableView*)table viewForTableColumn:(NSTableColumn*)column row:(NSInteger)row {
    auto text=(NSTextField*)[table makeViewWithIdentifier:@"path" owner:nil];
    if (!text) {
        text=label(NSMakeRect(0,0,column.width,21),13);
        text.identifier=@"path";
    }
    auto& e=_s->rows[_filtered.at(row)];
    NSString* path=[NSString stringWithUTF8String:e.path.c_str()];
    text.stringValue=[path stringByReplacingOccurrencesOfString:@"pack/" withString:@""];
    text.toolTip=path;
    return text;
}
- (void)controlTextDidChange:(NSNotification*)note {[self filter:_search];}
- (void)filter:(id)sender {
    _filtered.clear();
    NSInteger selected=0;
    NSString* needle=_search.stringValue;
    for (size_t i=0;i<_s->rows.size();++i) {
        const auto& e=_s->rows[i];
        if (_movies.state && e.frames==1) continue;
        if (needle.length && ![[NSString stringWithUTF8String:e.path.c_str()] localizedCaseInsensitiveContainsString:needle])
            continue;
        if (sender?i==_item:e.path=="pack/advimgs/ps/autoparry.gif") selected=_filtered.size();
        _filtered.push_back(i);
    }
    [_table deselectAll:nil];
    [_table reloadData];
    _total.stringValue=[NSString stringWithFormat:@"%zu records",_filtered.size()];
    if (_filtered.empty()) {
        [self stop];
        _title.stringValue=@"No matching records";
        _size.stringValue=_detail.stringValue=_body.stringValue=_clock.stringValue=_stage.stringValue=@"";
        _depth.enabled=_position.enabled=_play.enabled=_hold.enabled=NO;
        _image.image=nil;
        return;
    }
    [_table selectRowIndexes:[NSIndexSet indexSetWithIndex:selected] byExtendingSelection:NO];
    [_table scrollRowToVisible:selected];
}
- (void)tableViewSelectionDidChange:(NSNotification*)n {
    auto row=_table.selectedRow;
    if (row<0 || size_t(row)>=_filtered.size()) return;
    _item=_filtered[row];
    auto& e=_s->rows[_item];
    _title.stringValue=[NSString stringWithUTF8String:e.path.c_str()];
    _depth.maxValue=std::max<size_t>(e.cuts.size(),1);
    _depth.numberOfTickMarks=e.cuts.size()+1;
    _depth.doubleValue=_depth.maxValue;
    _depth.enabled=!e.cuts.empty();
    _position.minValue=0;_position.maxValue=std::max<U>(1,e.frames-1);
    _position.integerValue=0;
    _hold.state=NSControlStateValueOff;
    _cycle=0;
    [self selectCut:nil];
}
- (void)stop {
    [_timer invalidate];_timer=nil;_play.title=@"Play";
}
- (void)selectCut:(id)sender {
    [self stop];
    const auto& e=_s->rows[_item];
    U cut=std::llround(_depth.doubleValue);
    try {
        _s->open(e,cut,_hold.state==NSControlStateValueOn);
    } catch (const std::exception& why) {
        _image.image=nil;
        _clock.stringValue=_stage.stringValue=@"";
        _detail.stringValue=[NSString stringWithUTF8String:why.what()];
        _size.stringValue=@"";
        _body.stringValue=@"";
        _play.enabled=_position.enabled=NO;
        return;
    }
    auto& f=*_s->field;
    auto& c=f.clock;
    _stage.stringValue=cut<e.cuts.size()?[NSString stringWithFormat:@"Stage %llu",e.cuts[cut].stage]:@"Complete";
    _size.stringValue=[NSString stringWithFormat:@"%llu IDs    ·    %llu CCC bytes    ·    %llu image coefficients    ·    %llu motion coefficients",
                       _s->used,_s->wire,f.image,f.motion];
    _detail.stringValue=[NSString stringWithFormat:@"%llu × %llu   /   %zu displays   /   BGRA8   /   clodtok 768",
                         c.width,c.height,c.delay.size()];
    _body.stringValue=_hold.state?@"Motion omitted after reading the selected prefix. The display clock is preserved.":
        cut<e.cuts.size()?@"Only the selected prefix was decoded. Unread detail inherits its enclosing color.":
        @"All saved coefficients decoded. The source file is not used for playback.";
    _hold.enabled=c.delay.size()>1;
    _position.enabled=_play.enabled=c.delay.size()>1;
    [self display];
}
- (void)display {
    auto& c=_s->field->clock;
    const auto t=U(std::llround(_position.doubleValue));
    auto frame=_s->image(t);
    _image.image=[[NSImage alloc] initWithCGImage:frame size:NSMakeSize(c.width,c.height)];
    CGImageRelease(frame);
    const double ms=1000.*c.delay[t]*c.unit_num/c.unit_den;
    _clock.stringValue=[NSString stringWithFormat:@"Display %llu of %zu    ·    %.0f ms",t+1,c.delay.size(),ms];
}
- (void)scrub:(id)sender {
    [self stop];_cycle=0;
    _position.integerValue=std::llround(_position.doubleValue);
    [self display];
}
- (void)scheduleNext {
    auto& c=_s->field->clock;
    auto d=c.delay[_position.integerValue];
    if (d==0) {[self stop];_clock.stringValue=@"Zero delay    ·    scrub to advance";return;}
    _timer=[NSTimer scheduledTimerWithTimeInterval:double(d)*c.unit_num/c.unit_den
                                           target:self selector:@selector(advance:) userInfo:nil repeats:NO];
}
- (void)advance:(NSTimer*)timer {
    auto& c=_s->field->clock;
    auto next=size_t(_position.integerValue)+1;
    if (next==c.delay.size()) {
        if (c.loops<0 || (c.loops>0 && ++_cycle>NSUInteger(c.loops))) {[self stop];return;}
        next=0;
    }
    _position.integerValue=next;
    [self display];[self scheduleNext];
}
- (void)play:(id)sender {
    if (_timer) {[self stop];return;}
    _cycle=0;_play.title=@"Pause";
    if (_position.integerValue==_position.maxValue) {
        _position.integerValue=0;
        [self display];
    }
    [self scheduleNext];
}
- (void)capture:(NSString*)path {
    [self createWindow];
    [self display];
    auto view=_window.contentView;
    [view layoutSubtreeIfNeeded];
    auto output=[view bitmapImageRepForCachingDisplayInRect:view.bounds];
    [view cacheDisplayInRect:view.bounds toBitmapImageRep:output];
    NSData* png=[output representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
    if (![png writeToFile:path atomically:YES]) throw std::runtime_error("Cannot write preview");
    std::cerr<<_s->rows.size()<<" records, "<<_s->used<<" IDs\n";
}
@end

int main(int argc,char** argv) {
    @autoreleasepool {
        try {
            [NSApplication sharedApplication];
            NSString* root=argc>1 && strncmp(argv[1],"-psn",4)!=0 ? [NSString stringWithUTF8String:argv[1]]
                : NSBundle.mainBundle.bundlePath.stringByDeletingLastPathComponent;
            auto app=[[Inspector alloc] initWithDirectory:root];
            if (argc==3) {
                [app capture:[NSString stringWithUTF8String:argv[2]]];
                return 0;
            }
            NSApp.delegate=app;
            [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
            [NSApp run];
            return 0;
        } catch (const std::exception& e) {
            std::cerr<<e.what()<<"\n";return 1;
        }
    }
}
