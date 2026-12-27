// Only linked to the offline measurement listing. One worker per process.
#include <cstdio>
#include <cstdint>
extern "C" uint64_t tile_start[],tile_stop[];
__attribute__((destructor)) static void visits() {
    const auto n=(uintptr_t(tile_stop)-uintptr_t(tile_start))/sizeof(uint64_t);
    for(size_t i=0;i<n;++i) if(tile_start[i])
        std::fprintf(stderr,"block %zu %llu\n",i+1,(unsigned long long)tile_start[i]);
}
