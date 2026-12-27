// Apple Silicon physical lowering for the two exact tile operations.
// Compile the AIR library at build time. Buffers, command allocators,
// argument tables and mapped MIL requests survive document boundaries.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#include <dlfcn.h>
#include <chrono>
#include <string>
#include <string_view>
#include "tile_device.h"
#include "tile_projection.inc"

namespace cca::tiles {
namespace {
void require(bool ok,NSString* where,NSError* error=nil) {
    if(!ok) {
        std::string what=[where UTF8String];
        if(error) what+=" "+std::string([[error localizedDescription] UTF8String]);
        throw std::runtime_error(what);
    }
}

struct GPURequest {
    id<MTL4CommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTL4CommandAllocator> allocator;
    id<MTL4CommandBuffer> command;
    id<MTL4ArgumentTable> table;
    MTL4CommitFeedbackHandler complete;
    MTL4CommitOptions* registration;
    id<MTLBuffer> allocation;
    id<MTLResidencySet> pages;
    void open(id<MTLDevice> d,id<MTL4CommandQueue> q,id<MTLComputePipelineState> p,ProjectionSlot* slot,
              id<MTLBuffer> output,OutputDeck* deck,Size hint) {
        queue=q;pipeline=p;
        command=[d newCommandBuffer];
        allocator=[d newCommandAllocator];
        auto desc=[MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount=6;
        NSError* error=nil;
        table=[d newArgumentTableWithDescriptor:desc error:&error];
        require(command && allocator && table,@"Metal 4 tile arguments",error);
        constexpr Size a=ProjectionSlot::sites*sizeof(I16x4);
        constexpr Size b=a+ProjectionSlot::taps*sizeof(Incidence);
        constexpr Size c=b+ProjectionSlot::rows*sizeof(Measurement);
        constexpr Size e=c+ProjectionSlot::rows*sizeof(uint32_t);
        constexpr Size bytes=e+ProjectionSlot::directory*sizeof(uint32_t);
        allocation=[d newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        require(allocation!=nil,@"shared projection pages");
        auto* base=static_cast<Byte*>(allocation.contents);
        slot->values=reinterpret_cast<I16x4*>(base);
        slot->factors=reinterpret_cast<Incidence*>(base+a);
        slot->row=reinterpret_cast<Measurement*>(base+b);
        slot->result=reinterpret_cast<decltype(slot->result)>(base+c);
        slot->payload=reinterpret_cast<uint32_t*>(base+e);
        slot->deck=deck;slot->hint=hint;
        NSUInteger i=0;
        for(Size offset:{Size(0),a,b,c,e}) [table setAddress:allocation.gpuAddress+offset atIndex:i++];
        [table setAddress:output.gpuAddress atIndex:5];
        pages=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        require(pages!=nil,@"projection residency set",error);
        [pages addAllocation:allocation];[pages commit];[queue addResidencySet:pages];
        registration=[MTL4CommitOptions new];
        complete=^(id<MTL4CommitFeedback> info) {
            auto t=info.GPUEndTime-info.GPUStartTime;
            if(info.error) NSLog(@"tile projection %@",info.error);
            slot->finish(!info.error,uint64_t(t>0?t*1e9:0));
        };
        slot->backend=this;
    }
    void submit(Size n) {
        @autoreleasepool {
            [allocator reset];
            [command beginCommandBufferWithAllocator:allocator];
            id<MTL4ComputeCommandEncoder> encoder=[command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setArgumentTable:table];
            [encoder dispatchThreads:MTLSizeMake(n*16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [encoder endEncoding];
            [command endCommandBuffer];
            id<MTL4CommandBuffer> list[1]={command};
            // Feedback registration is consumed by the commit.
            [registration addFeedbackHandler:complete];
            [queue commit:list count:1 options:registration];
        }
    }
};

struct GPU {
    id<MTLBuffer> output;
    id<MTLResidencySet> residency;
    OutputDeck deck;
    std::unique_ptr<GPURequest[]> queue;
    std::unique_ptr<ProjectionSlot[]> slots;
    void open(Devices& engines,Size depth) {
        auto d=MTLCreateSystemDefaultDevice();
        require(d!=nil,@"Metal device");
        NSError* error=nil;
        auto data=dispatch_data_create(tile_projection_metallib,tile_projection_metallib_len,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{});
        auto library=[d newLibraryWithData:data error:&error];
        require(library!=nil,@"AIR tile library",error);
        auto f=[library newFunctionWithName:@"sparse_q32"];
        auto p=[d newComputePipelineStateWithFunction:f error:&error];
        require(p!=nil,@"sparse_q32 pipeline",error);
        auto q=[d newMTL4CommandQueue];
        require(q!=nil,@"Metal 4 queue");
        require(p.threadExecutionWidth==32,@"32-lane Metal rank contraction");
        const Size maximum=std::min<Size>(UINT32_MAX,d.maxBufferLength)/CCC_PAGE_BYTES;
        const Size pages=std::min(maximum,option("CCCTOK_GPU_PAGES",
                 std::max<Size>(depth*CCC_SLOT_PAGES,d.recommendedMaxWorkingSetSize/32/CCC_PAGE_BYTES)));
        output=[d newBufferWithLength:pages*CCC_PAGE_BYTES options:MTLResourceStorageModeShared];
        require(output!=nil,@"shared rank pages");
        deck.bind(static_cast<Byte*>(output.contents),pages);
        residency=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        require(residency!=nil,@"rank page residency",error);
        [residency addAllocation:output];[residency commit];[q addResidencySet:residency];
        slots.reset(new ProjectionSlot[depth]);queue.reset(new GPURequest[depth]);
        for(Size i=0;i<depth;++i) queue[i].open(d,q,p,slots.get()+i,output,&deck,i*deck.words/depth);
        engines.projections=slots.get();engines.projection_count=depth;
    }
};

// The MIL program is a 4x4 integer change of basis. h18g operates on
// four planar f16 channel strips. All live operands and results are exact.
template<class Result=id,class... A>
Result message(id object,const char* selector,A... args) {
    return reinterpret_cast<Result(*)(id,SEL,A...)>(objc_msgSend)
        (object,sel_registerName(selector),args...);
}
IOSurfaceRef surface(Size bytes) {
    auto n=align(bytes,16384);
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth:@(n),(id)kIOSurfaceHeight:@1,
        (id)kIOSurfaceBytesPerElement:@1,(id)kIOSurfaceBytesPerRow:@(n),
        (id)kIOSurfaceAllocSize:@(n),(id)kIOSurfacePixelFormat:@0});
}
struct ColorRequest {
    dispatch_queue_t queue;
    IOSurfaceRef input=nullptr,output=nullptr;
    id model,request;
    ColorSlot* slot=nullptr;
    void open(id compiled,dispatch_queue_t lane,ColorSlot* s) {
        queue=lane;model=compiled;slot=s;
        const Size size=4*ColorSlot::span*sizeof(_Float16);
        input=surface(size);output=surface(size);
        require(input && output,@"ANE colour pages");
        slot->x=static_cast<_Float16*>(IOSurfaceGetBaseAddress(input));
        slot->y=static_cast<_Float16*>(IOSurfaceGetBaseAddress(output));
        auto wrap=[](IOSurfaceRef memory) {
            return message(NSClassFromString(@"_ANEIOSurfaceObject"),"objectWithIOSurface:",memory);
        };
        request=message(NSClassFromString(@"_ANERequest"),
          "requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:",
          @[wrap(input)],@[@0],@[wrap(output)],@[@0],@0);
        NSError* error=nil;
        const BOOL ok=message<BOOL>(model,"mapIOSurfacesWithRequest:cacheInference:error:",request,YES,&error);
        require(ok,@"map colour request",error);
        slot->backend=this;
    }
    static void execute(void* ptr) {
        @autoreleasepool {
            auto& s=*static_cast<ColorRequest*>(ptr);
            using C=std::chrono::steady_clock;
            NSError* error=nil;
            auto t=C::now();
            auto ok=message<BOOL>(s.model,"evaluateWithQoS:options:request:error:",21u,@{},s.request,&error);
            const auto dt=std::chrono::duration_cast<std::chrono::nanoseconds>(C::now()-t).count();
            if(!ok) NSLog(@"tile colour %@",error);
            s.slot->finish(ok,dt);
        }
    }
    ~ColorRequest() {
        if(request && model) message<void>(model,"unmapIOSurfacesWithRequest:",request);
        if(input) CFRelease(input);
        if(output) CFRelease(output);
    }
};

struct ANE {
    std::unique_ptr<ColorSlot[]> slots;
    std::unique_ptr<ColorRequest[]> requests;
    NSMutableArray* models;
    void open(Devices& d,Size depth) {
        auto lib=dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",RTLD_NOW);
        require(lib && NSClassFromString(@"_ANEInMemoryModel"),@"Apple Neural Engine runtime");
        auto program=[NSString stringWithFormat:
          @"program(1.3)\n"
           "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n"
           "{\n"
           "  func main<ios18>(tensor<fp16, [1, 4, 1, %zu]> x) {\n"
           "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
           "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
           "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
           "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
           "    tensor<fp16, [4, 4, 1, 1]> w = const()[name=string(\"w\"), val=tensor<fp16, [4, 4, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/c.bin\"), offset=uint64(64)))];\n"
           "    tensor<fp16, [1, 4, 1, %zu]> y = conv(dilations=st, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string(\"opponent\")];\n"
           "  } -> (y);\n}\n",ColorSlot::span,ColorSlot::span];
        auto text=[program dataUsingEncoding:NSUTF8StringEncoding];
        constexpr _Float16 matrix[16]={0,1,0,0, 1,-1,0,0, 0,-1,1,0, 0,0,0,1};
        Byte blob[128+sizeof(matrix)]{};
        blob[0]=1;blob[4]=2;blob[64]=0xef;blob[65]=0xbe;blob[66]=0xad;blob[67]=0xde;blob[68]=1;
        blob[72]=sizeof(matrix);blob[80]=128;
        std::memcpy(blob+128,matrix,sizeof(matrix));
        auto coefficients=[NSData dataWithBytes:blob length:sizeof(blob)];
        auto weights=@{@"@model_path/weights/c.bin":@{@"offset":@0,@"data":coefficients}};
        requests.reset(new ColorRequest[depth]);slots.reset(new ColorSlot[depth]);
        // Each slot owns its mapped request and model handle. An
        // independent request must never queue behind another handle.
        auto lane=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
        models=[NSMutableArray new];
        for(Size i=0;i<depth;++i) {
            id desc=message(NSClassFromString(@"_ANEInMemoryModelDescriptor"),
                            "modelWithMILText:weights:optionsPlist:",text,weights,nil);
            id model=message(NSClassFromString(@"_ANEInMemoryModel"),
                             "inMemoryModelWithDescriptor:",desc);
            NSString* name=message(model,"hexStringIdentifier");
            require(name!=nil,@"MIL colour descriptor");
            auto root=[NSTemporaryDirectory() stringByAppendingPathComponent:name];
            auto dir=[root stringByAppendingPathComponent:@"weights"];
            NSError* error=nil;
            if(i==0) {
                auto ok=[[NSFileManager defaultManager] createDirectoryAtPath:dir
                        withIntermediateDirectories:YES attributes:nil error:&error];
                require(ok,@"MIL weight directory",error);
                require([text writeToFile:[root stringByAppendingPathComponent:@"model.mil"] atomically:YES],
                        @"write colour program");
                require([coefficients writeToFile:[dir stringByAppendingPathComponent:@"c.bin"] atomically:YES],
                        @"write colour coefficients");
            }
            auto ok=message<BOOL>(model,"compileWithQoS:options:error:",21u,@{},&error);
            require(ok,@"compile colour transform",error);
            ok=message<BOOL>(model,"loadWithQoS:options:error:",21u,@{},&error);
            require(ok,@"load colour transform",error);
            [models addObject:model];
            requests[i].open(model,lane,&slots[i]);
        }
        d.colors=slots.get();d.color_count=depth;
    }
    ~ANE() {
        @autoreleasepool {
            requests.reset();
            for(id model in models) {
                NSError* error=nil;
                message<BOOL>(model,"unloadWithQoS:error:",21u,&error);
            }
        }
    }
};

struct Machine {
    Devices product;
    GPU gpu;
    ANE ane;
    Machine() {
        @autoreleasepool {
            const char* env=std::getenv("CCCTOK_ENGINES");
            std::string_view mode=env?env:"cpu,gpu,ane";
            if(mode.find("gpu")!=mode.npos) gpu.open(product,option("CCCTOK_GPU_SLOTS",6));
            if(mode.find("ane")!=mode.npos) ane.open(product,option("CCCTOK_ANE_SLOTS",4));
        }
    }
};
} // namespace

Devices& devices(){static Machine machine;return machine.product;}
void ColorSlot::send(Ticket ticket) {
    arm(ticket,this);
    auto* p=static_cast<ColorRequest*>(backend);
    dispatch_async_f(p->queue,p,ColorRequest::execute);
}
void ProjectionSlot::send(Ticket ticket) {
    arm(ticket,this);
    static_cast<GPURequest*>(backend)->submit(outputs);
}
} // namespace cca::tiles
