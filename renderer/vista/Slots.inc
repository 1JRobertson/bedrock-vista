// A single tracked private arena serves all frames on the world queue.
// The span table is different for each in-flight update. Its state on
// the host records only where the next section would prefer to land.
static id<MTLBuffer> vistaPlace(VistaState* v,id<MTLComputeCommandEncoder> encoder,
                               id<MTLBuffer> records,NSUInteger* count,
                               const VistaRayBatch* batches,unsigned draws){
    if(!v->fillSlots||!encoder||!records||!*count||!batches||
       !v->refittable||v->compactTree||v->sourceOrder)return nil;
    if(!v->layout)v->layout=[NSMutableData dataWithLength:sizeof(VistaSlots)];
    VistaSlots* s=v->layout.mutableBytes;
    if(!s)return nil;
    BOOL keep=s->prior.capacity&&v->paged&&v->builtVertices==s->prior.capacity*3*VSlotTris&&
              v->frame.options.w>0.f&&v->refits<240;
    uint32_t capacity=vistaScheduleSlots(s,batches,draws,(uint32_t)*count,keep);
    if(!capacity){s->prior.capacity=0;return nil;}
    if(s->reset)v->refits=240;
    id<MTLDevice> dev=records.device;
    NSUInteger slotCount=capacity*3*VSlotTris;
    NSUInteger bytes=slotCount*sizeof(VistaVertex);
    if(v->paged.length<bytes){
        NSUInteger length=MIN(VMaxRecords*sizeof(VistaVertex),bytes+bytes/8);
        id<MTLBuffer> pages=[dev newBufferWithLength:length options:MTLResourceStorageModePrivate];
        if(!pages){s->prior.capacity=0;return nil;}
        v->paged=pages;
    }
    id<MTLBuffer> ranges=[dev newBufferWithBytes:s->spans length:sizeof(*s->spans)*capacity
                                         options:MTLResourceStorageModeShared];
    if(!ranges){s->prior.capacity=0;return nil;}
    // Gathering and reading the compact array share a serial encoder.
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [encoder setComputePipelineState:v->fillSlots];
    [encoder setBuffer:records offset:0 atIndex:0];
    [encoder setBuffer:v->paged offset:0 atIndex:1];
    [encoder setBuffer:ranges offset:0 atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(slotCount/3,1,1) threadsPerThreadgroup:MTLSizeMake(VSlotTris,1,1)];
    v->opticalSpans=ranges;
    *count=slotCount;
    return v->paged;
}
