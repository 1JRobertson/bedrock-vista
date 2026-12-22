// Tier-two argument buffers name only the two MTLBuffers of an already
// validated terrain submission. The encoder declares every indirect use.
// Neither the addresses nor the buffer references outlive the GPU work.
typedef struct {uint64_t vertices,indices;VistaSubmission draw;} VistaBatch;
static_assert(sizeof(VistaBatch)==64&&offsetof(VistaBatch,draw)==16,"batch layout");

static VistaSubmission vistaPacket(Batch b,uint32_t start,const uint32_t* offsets,unsigned i,
                                    BOOL preserve,BOOL levels,BOOL wet){
    uint32_t width=b.type==MTLIndexTypeUInt16?2:4;
    VistaSubmission job={b.offset,{(uint32_t)b.vertexCount,(uint32_t)b.count,start,b.surface},
                         {(uint32_t)(b.vertexOffset&255),(uint32_t)(b.indexOffset&255),width,
                          (uint32_t)b.cull|((uint32_t)b.winding<<8)}};
    if(levels)job.format.w|=1u<<16;
    if(wet)job.format.w|=1u<<18;
    if(offsets){
        if(preserve){
            // All offsets are below 2^24 and exactly representable.
            job.origin.w=(float)offsets[i];job.format.w|=1u<<17;
        }else job.bounds.z=offsets[i];
    }
    return job;
}
static BOOL vistaBatches(VistaState* v,LightPass* p,id<MTLComputeCommandEncoder> enc,
                         const uint32_t* offsets,NSUInteger total,BOOL preserve,BOOL levels,BOOL wet,BOOL compare){
    if(!v->batches||p->draws<=0||p->draws>VMaxSections||!total||total>VMaxRecords||total%3)return NO;
    enum {Width=64,Resources=128};
    id<MTLDevice> device=p->color.device;
    NSUInteger limit=total/3/Width+p->draws;
    NSUInteger bytes=sizeof(VistaBatch)*p->draws;
    NSUInteger split=(bytes+255)&~(NSUInteger)255;
    id<MTLBuffer> directory=[device newBufferWithLength:split+sizeof(simd_uint2)*limit
                                                options:MTLResourceStorageModeShared];
    if(!directory)return NO;
    VistaBatch* list=directory.contents;
    simd_uint2* jobs=(simd_uint2*)((uint8_t*)directory.contents+split);
    uint32_t groups=0,start=0;
    for(unsigned i=0;i<(unsigned)p->draws;i++){
        Batch b=p->batches[i];
        uint64_t va=b.vertices.gpuAddress,ia=b.indices.gpuAddress;
        if(!va||!ia||!b.count||b.count%3||b.count>total-start)return NO;
        VistaSubmission draw=vistaPacket(b,start,offsets,i,preserve,levels,wet);
        if(draw.bounds.z>total-b.count||(offsets&&offsets[i]>total-b.count))return NO;
        list[i]=(VistaBatch){va+(b.vertexOffset&~(NSUInteger)255),
                             ia+(b.indexOffset&~(NSUInteger)255),draw};
        for(unsigned j=0;j<b.count/3;j+=Width){
            if(groups>=limit)return NO;
            jobs[groups++]=(simd_uint2){i,j|(compare?0x80000000u:0u)};
        }
        start+=(uint32_t)b.count;
    }
    if(start!=total)return NO;
    if(compare){
        v->batchAudit=[device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if(!v->batchAudit)return NO;
        memset(v->batchAudit.contents,0,16);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    __unsafe_unretained id<MTLResource> used[Resources];
    unsigned n=0;
    for(int i=0;i<p->draws;i++){
        used[n++]=p->batches[i].vertices;
        used[n++]=p->batches[i].indices;
        if(n==Resources||i+1==p->draws){
            [enc useResources:used count:n usage:MTLResourceUsageRead];
            n=0;
        }
    }
    [enc setComputePipelineState:v->batches];
    [enc setBuffer:directory offset:0 atIndex:0];
    [enc setBuffer:directory offset:split atIndex:1];
    [enc setBuffer:compare?v->batchAudit:directory offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(Width,1,1)];
    return YES;
}
