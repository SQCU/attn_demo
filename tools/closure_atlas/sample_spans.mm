// Export the sample ranges that AVFoundation gives us as an explicit byte DAG.
// This describes the container observation only. Pixel and PCM observations
// enter via the sampled field source, with their own coefficient declarations.
#import <AVFoundation/AVFoundation.h>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <vector>

struct Span {
  int64_t first,stop;
};
struct Track {
  const char *label;
  std::vector<Span> samples;
};

static void read(AVURLAsset *asset, AVMediaType type, const char *label,
                 std::vector<Track>& result) {
  dispatch_semaphore_t done = dispatch_semaphore_create(0);
  __block NSArray<AVAssetTrack *> *tracks;
  __block NSError *problem;
  [asset loadTracksWithMediaType:type completionHandler:^(NSArray<AVAssetTrack *> *list, NSError *error) {
    tracks=list;
    problem=error;
    dispatch_semaphore_signal(done);
  }];
  dispatch_semaphore_wait(done,DISPATCH_TIME_FOREVER);
  if (problem) throw std::runtime_error(problem.localizedDescription.UTF8String);
  for (AVAssetTrack *track in tracks) {
    AVSampleCursor *cursor=[track makeSampleCursorAtFirstSampleInDecodeOrder];
    if (!cursor) throw std::runtime_error("missing sample cursor");
    Track t{label,{}};
    do {
      NSURL *url=cursor.currentChunkStorageURL;
      if (url && ![url.URLByStandardizingPath isEqual:asset.URL.URLByStandardizingPath])
        throw std::runtime_error("sample outside the declared file");
      auto [start,length]=cursor.currentSampleStorageRange;
      if (start<0 || length<=0 || length>INT64_MAX-start)
        throw std::runtime_error("expected a contiguous sample range");
      t.samples.push_back({start,start+length});
    } while ([cursor stepInDecodeOrderByCount:1]==1);
    result.push_back(std::move(t));
  }
}

static void emit(const std::vector<Track>& tracks,int64_t extent) {
  // The complementary bytes are explicitly owned, even in a file whose
  // tables come last. Preserve them without guessing their interpretation.
  std::vector<Span> physical;
  for (const auto& t:tracks)
    physical.insert(physical.end(),t.samples.begin(),t.samples.end());
  std::sort(physical.begin(),physical.end(),[](Span a,Span b){return a.first<b.first;});
  if (physical.empty()) throw std::runtime_error("no audio or video samples");
  std::vector<Span> outside;
  int64_t next=0;
  for (auto [a,b]:physical) {
    if (a<next || b>extent) throw std::runtime_error("overlap or extent mismatch");
    if (next<a) outside.push_back({next,a});
    next=b;
  }
  if (next<extent) outside.push_back({next,extent});
  for (auto [a,b]:outside) printf("outside-av\t%lld\t%lld\n",a,b);
  fprintf(stderr,"%lld bytes, %zu outside spans\n",extent,outside.size());
  size_t ordinal=outside.size();
  for (const auto& t:tracks) {
    // Preserve the parser's decode order within each track. Only the
    // first sample needs explicit edges to the outside spans.
    bool first=true;
    for (auto [a,b]:t.samples) {
      printf("%s\t%lld\t%lld",t.label,a,b);
      if (first) {
        for (size_t i=0;i<outside.size();++i) printf("\t%zu",i);
      } else printf("\t%zu",ordinal-1);
      printf("\n");
      ++ordinal;
      first=false;
    }
    fprintf(stderr,"%s %zu samples\n",t.label,t.samples.size());
  }
}

int main(int argc,char **argv) {
  @autoreleasepool {
    if (argc!=2) { fprintf(stderr,"sample-spans source.mp4 > spans.tsv\n"); return 2; }
    try {
      NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
      AVURLAsset *asset=[AVURLAsset URLAssetWithURL:url options:nil];
      std::vector<Track> tracks;
      read(asset,AVMediaTypeVideo,"video-sample",tracks);
      read(asset,AVMediaTypeAudio,"audio-sample",tracks);
      emit(tracks,std::filesystem::file_size(argv[1]));
    } catch (const std::exception& e) {
      fprintf(stderr,"%s\n",e.what());
      return 1;
    }
    return ferror(stdout)!=0;
  }
}
