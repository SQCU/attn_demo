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
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include "enclosure_source.h"

namespace py=pybind11;
namespace {
using Unlock=py::gil_scoped_release;
using U=uint64_t;

// A returned allocation becomes available only after completion and the
// final parser alias have both gone away. Never stall another submitter
// waiting for a specifically numbered buffer. Cache capacity counts only
// idle bytes, separately from the producer's bounded in-flight window.
struct Pages {
    using Buffer=id<MTLBuffer>;
    std::mutex mutex;
    std::vector<Buffer> idle;
    U limit,bytes=0,fresh=0,reused=0;
    explicit Pages(U capacity):limit(capacity) {}

    Buffer take(id<MTLDevice> device,size_t n) {
        {
            std::lock_guard lock(mutex);
            auto best=idle.end();
            for (auto p=idle.begin();p!=idle.end();++p) {
                size_t size=[*p length];
                if (size>=n && (best==idle.end() || [*best length]>size)) best=p;
            }
            if (best!=idle.end()) {
                Buffer b=*best;
                bytes-=b.length;
                *best=idle.back();
                idle.pop_back();
                ++reused;
                return b;
            }
            ++fresh;
        }
        // Bucket reusable regions, never the byte extent of a view or IO.
        size_t size=limit && n<=limit && n<=SIZE_MAX-65535 ? (n+65535)&~size_t(65535) : n;
        return [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    }
    void put(Buffer b) {
        std::lock_guard lock(mutex);
        if (b.length<=limit-bytes) {
            idle.push_back(b);
            bytes+=b.length;
        }
    }
};

struct Slab : enclosure::ImmutableSource {
    std::shared_ptr<Pages> pages;
    id<MTLBuffer> memory=nil;
    id<MTLIOCommandBuffer> pending=nil;
    size_t bytes;
    Slab(id<MTLDevice> device,size_t size,const std::shared_ptr<Pages>& cache):pages(cache),bytes(size) {
        memory=pages->take(device,size);
        if (!memory) throw std::bad_alloc();
    }
    ~Slab() override {
        @autoreleasepool {
            if (pages->limit && (!pending || pending.status==MTLIOStatusComplete)) {
                // Failure to grow the idle list just drops this allocation.
                try { pages->put(memory); } catch (const std::bad_alloc&) {}
            }
        }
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
    std::shared_ptr<Pages> pages;
    id<MTLDevice> device=nil;
    id<MTLIOFileHandle> file=nil;
    id<MTLIOCommandQueue> queue=nil;

    FileInput(const std::string& path,U cache):pages(std::make_shared<Pages>(cache)) {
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
            auto output=std::make_shared<Slab>(device,size,pages);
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
        .def(py::init<const std::string&,U>(),py::arg("path"),py::arg("cache_bytes")=0,
             py::call_guard<Unlock>())
        .def_property_readonly("allocations",[](const FileInput& f) {
            std::lock_guard lock(f.pages->mutex);
            return std::make_tuple(f.pages->fresh,f.pages->reused,f.pages->bytes);
        })
        .def("submit",&FileInput::submit,py::call_guard<Unlock>());
    m.def("same_bytes",[](py::buffer a,py::buffer b) {
        auto x=a.request(),y=b.request();
        for (auto p:{&x,&y})
            if (p->ndim!=1 || p->itemsize!=1 || (p->size && p->strides[0]!=1))
                throw std::invalid_argument("expected contiguous bytes");
        Unlock unlock;
        return x.size==y.size && (!x.size || !std::memcmp(x.ptr,y.ptr,x.size));
    });
#ifdef CCC_FABRIC
    py::class_<Fabric>(m,"FabricInput")
        .def(py::init<bool,unsigned,unsigned>(),py::call_guard<Unlock>())
        .def("ticket",&Fabric::ticket)
        .def("connect",&Fabric::connect)
        .def("ready",&Fabric::ready,py::call_guard<Unlock>())
        .def("pump",&Fabric::pump,py::call_guard<Unlock>())
        .def("take",&Fabric::take,py::call_guard<Unlock>())
        .def("counters",&Fabric::counters);
#endif
}
