// One Metal 4 command buffer, allocator, binding table, completion
// notification and set of resident resources per independent dispatch.
// Re-encode only the work extent. Completed packets are always recycled
// by their owner, never by an unrelated channel or the Python runtime.
struct Packet {
    id<MTL4CommandBuffer> command=nil;
    id<MTL4CommandAllocator> arena=nil;
    id<MTL4ArgumentTable> table=nil;
    id<MTLResidencySet> residents=nil;
    MTL4CommitFeedbackHandler signal=nil;
    dispatch_semaphore_t ready=nullptr;
    std::array<Buffer,8> bound{};
    size_t input_offset=0;
    size_t submitted=0,rebounds=0;
    Clock begin=0,end=0;
    NSError* error=nil;
    bool pending=false;

    Packet()=default;
    Packet(const Packet&)=delete;
    Packet& operator=(const Packet&)=delete;
    void open(id<MTLDevice> device) {
        NSError* err=nil;
        command=[device newCommandBuffer];
        arena=[device newCommandAllocator];
        auto spec=[MTL4ArgumentTableDescriptor new];
        spec.maxBufferBindCount=bound.size();
        table=[device newArgumentTableWithDescriptor:spec error:&err];
        if (!table) throw std::runtime_error(err.localizedDescription.UTF8String);
        residents=[device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        if (!residents) throw std::runtime_error(err.localizedDescription.UTF8String);
        if (!command || !arena) throw std::runtime_error("cannot allocate Metal 4 command storage");
        ready=dispatch_semaphore_create(0);
        Packet* owner=this;
        signal=^(id<MTL4CommitFeedback> result) {
            owner->begin=Clock(1e9*result.GPUStartTime);
            owner->end=Clock(1e9*result.GPUEndTime);
            owner->error=result.error;
            dispatch_semaphore_signal(owner->ready);
        };
    }

    void bind(std::initializer_list<Buffer> inputs,size_t offset) {
        size_t i=0;
        bool changed=false;
        for (auto input:inputs) {
            const bool update=bound[i]!=input;
            if (update) {
                if (bound[i]) [residents removeAllocation:bound[i]];
                bound[i]=input;
                [residents addAllocation:input];
                changed=true;
            }
            if (update || (!i && input_offset!=offset))
                [table setAddress:input.gpuAddress+(i ? 0 : offset) atIndex:i];
            ++i;
        }
        if (changed || input_offset!=offset) ++rebounds;
        input_offset=offset;
        if (changed) [residents commit];
    }

    Packet* issue(id<MTL4CommandQueue> queue,Pipeline pipeline,
                  std::initializer_list<Buffer> args,size_t n,size_t width=256,size_t offset=0) {
        if (!command) open(queue.device);
        bind(args,offset);
        [arena reset];
        [command beginCommandBufferWithAllocator:arena];
        [command useResidencySet:residents];
        auto enc=[command computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setArgumentTable:table];
        [enc dispatchThreads:MTLSizeMake(n,1,1)
             threadsPerThreadgroup:MTLSizeMake(std::min(width,pipeline.maxTotalThreadsPerThreadgroup),1,1)];
        [enc endEncoding];
        [command endCommandBuffer];
        ++submitted;
        pending=true;
        id<MTL4CommandBuffer> list[]={command};
        // The notification must be armed on every commit. Its handler
        // and semaphore live as long as the packet.
        auto options=[MTL4CommitOptions new];
        [options addFeedbackHandler:signal];
        [queue commit:list count:1 options:options];
        return this;
    }
    void finish() {
        if (!pending) return;
        dispatch_semaphore_wait(ready,DISPATCH_TIME_FOREVER);
        pending=false;
        if (error) throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    ~Packet() {
        if (pending) dispatch_semaphore_wait(ready,DISPATCH_TIME_FOREVER);
    }
};

using Command=Packet*;
inline void completed(Command cmd) {cmd->finish();}
