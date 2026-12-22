#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string>
#include <stdexcept>

namespace enclosure {
struct MetalFile {
    id<MTLDevice> device=nil;
    id<MTLIOFileHandle> file=nil;
    id<MTLIOCommandQueue> queue=nil;

    explicit MetalFile(const std::string& path) {
        @autoreleasepool {
            device=MTLCreateSystemDefaultDevice();
            if (!device) throw std::runtime_error("Metal device unavailable");
            NSError* error=nil;
            auto location=[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
            file=[device newIOFileHandleWithURL:location error:&error];
            if (!file) throw std::runtime_error(error.localizedDescription.UTF8String);
            auto desc=[MTLIOCommandQueueDescriptor new];
            desc.type=MTLIOCommandQueueTypeConcurrent;
            desc.priority=MTLIOPriorityHigh;
            queue=[device newIOCommandQueueWithDescriptor:desc error:&error];
            if (!queue) throw std::runtime_error(error.localizedDescription.UTF8String);
        }
    }

    id<MTLIOCommandBuffer> command(id<MTLBuffer> buffer,uint64_t start,uint64_t size) const {
        auto cmd=[queue commandBuffer];
        [cmd loadBuffer:buffer offset:0 size:size sourceHandle:file sourceHandleOffset:start];
        return cmd;
    }
};
} // namespace enclosure
