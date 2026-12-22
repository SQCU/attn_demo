// File and fabric ingress terminate in the same read-only byte buffer.
// The view owns the backing allocation for as long as a parser needs it.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "enclosure_source.h"

namespace py=pybind11;
namespace {
using Unlock=py::gil_scoped_release;
using U=uint64_t;

struct Slab : enclosure::ImmutableSource {
    id<MTLBuffer> memory=nil;
    id<MTLIOCommandBuffer> pending=nil;
    size_t bytes;
    explicit Slab(id<MTLDevice> device,size_t size):bytes(size) {
        memory=[device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!memory) throw std::bad_alloc();
    }
    void wait() const {
        @autoreleasepool {
            if (!pending) return;
            [pending waitUntilCompleted];
            if (pending.status!=MTLIOStatusComplete) {
                auto error=pending.error;
                throw std::runtime_error(error?error.localizedDescription.UTF8String:"cancelled Metal IO");
            }
        }
    }
    py::buffer_info view() {
        { Unlock unlocked; wait(); }
        return py::buffer_info(memory.contents,1,"B",1,{bytes},{1},true);
    }
};
using Source=std::shared_ptr<Slab>;

struct FileInput {
    id<MTLDevice> device=nil;
    id<MTLIOFileHandle> file=nil;
    id<MTLIOCommandQueue> queue=nil;

    explicit FileInput(const std::string& path) {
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

    Source submit(U start,U size) const {
        @autoreleasepool {
            auto output=std::make_shared<Slab>(device,size);
            auto cmd=[queue commandBuffer];
            [cmd loadBuffer:output->memory offset:0 size:size sourceHandle:file sourceHandleOffset:start];
            output->pending=cmd;
            [cmd commit];
            return output;
        }
    }
};
#ifdef CCC_FABRIC
#include "enclosure_fabric.h"
#endif
} // namespace

PYBIND11_MODULE(_enclosure_ingress,m) {
    py::class_<enclosure::ImmutableSource,std::shared_ptr<enclosure::ImmutableSource>>(m,"_ImmutableSource");
    py::class_<Slab,Source,enclosure::ImmutableSource>(m,"Slab",py::buffer_protocol())
        .def_buffer(&Slab::view)
        .def("wait",&Slab::wait,py::call_guard<Unlock>());
    py::class_<FileInput>(m,"FileInput")
        .def(py::init<const std::string&>(),py::call_guard<Unlock>())
        .def("submit",&FileInput::submit,py::call_guard<Unlock>());
#ifdef CCC_FABRIC
    py::class_<Fabric>(m,"FabricInput")
        .def(py::init<bool,unsigned,unsigned>(),py::call_guard<Unlock>())
        .def("ticket",&Fabric::ticket)
        .def("connect",&Fabric::connect)
        .def("ready",&Fabric::ready,py::call_guard<Unlock>())
        .def("pump",&Fabric::pump,py::call_guard<Unlock>())
        .def("take",&Fabric::take)
        .def("counters",&Fabric::counters);
#endif
}
