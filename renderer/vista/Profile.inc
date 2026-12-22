// Developer-only Metal hardware times for one in every 37 world passes.
// Encoder spans can overlap. Do not sum them to estimate whole-frame time.
enum {TShadow=0, TSurface=4, TMirror=8, TLandscape=12, TGrade=16,
      TRead=20, TAir=22, TCull=24, TDistant=26, TGather=28, TBuild=30,
      TIndirect=32, TWindow=34, TResponse=36, TWater=38, TSize=40};
static void blWatch(LightPass* p){
    static _Thread_local unsigned seq;
    if(!getenv("BEDROCK_VISTA_TIMESTAMPS")||++seq%37!=1)return;
    id<MTLDevice> dev=p->command.device;
    if(![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])return;
    MTLCounterSampleBufferDescriptor* desc=[MTLCounterSampleBufferDescriptor new];
    for(id<MTLCounterSet> set in dev.counterSets)
        if([set.name isEqualToString:MTLCommonCounterSetTimestamp])desc.counterSet=set;
    if(!desc.counterSet)return;
    desc.sampleCount=TSize;desc.storageMode=MTLStorageModeShared;
    NSError* error=nil;
    p->timers=[dev newCounterSampleBufferWithDescriptor:desc error:&error];
    if(!p->timers)return;
    [dev sampleTimestamps:&p->cpuStart gpuTimestamp:&p->gpuStart];
    p->hostStart=CACurrentMediaTime();
}
static void blCollect(LightPass* p){
    id<MTLCounterSampleBuffer> data=p->timers;
    if(!data)return;
    MTLTimestamp start=p->gpuStart;
    double now=p->hostStart;
    unsigned mask=p->timerMask,tris=p->rayTriangles,refit=p->reused?2:p->refit;
    [p->command addCompletedHandler:^(id<MTLCommandBuffer> command){
        @autoreleasepool {
            if(command.status!=MTLCommandBufferStatusCompleted)return;
            MTLTimestamp cpu,end;
            [data.device sampleTimestamps:&cpu gpuTimestamp:&end];
            if(end<=start)return;
            double factor=(CACurrentMediaTime()-now)*1.e3/(double)(end-start);
            NSData *samples=[data resolveCounterRange:NSMakeRange(0,TSize)];
            if(samples.length!=sizeof(MTLCounterResultTimestamp)*TSize)return;
            const MTLCounterResultTimestamp *t=samples.bytes;
            char row[512];int used=0;
            for(unsigned i=0;i<TSize;i+=2){
                uint64_t a=t[i].timestamp,b=t[i+1].timestamp;
                BOOL valid=(mask&(1u<<(i/2)))&&a>0&&b>=a&&a!=MTLCounterErrorValue&&b!=MTLCounterErrorValue;
                used+=snprintf(row+used,sizeof(row)-(size_t)used," %.4f",valid?(b-a)*factor:-1.);
                if(used<0||(size_t)used>=sizeof(row))return;
            }
            fprintf(stderr,"[Vista] stages %.7f %u %u %.4f%s\n",now,tris,refit,
                    1000.*(command.GPUEndTime-command.GPUStartTime),row);
        }
    }];
}
static void blRenderTimes(LightPass* p,MTLRenderPassDescriptor* d,unsigned i){
    if(!p->timers)return;
    MTLRenderPassSampleBufferAttachmentDescriptor *a=d.sampleBufferAttachments[0];
    a.sampleBuffer=p->timers;
    a.startOfVertexSampleIndex=i;a.endOfVertexSampleIndex=i+1;
    a.startOfFragmentSampleIndex=i+2;a.endOfFragmentSampleIndex=i+3;
    p->timerMask|=3u<<(i/2);
}
static id<MTLComputeCommandEncoder> blCompute(LightPass* p,unsigned i){
    if(!p->timers)return [p->command computeCommandEncoder];
    MTLComputePassDescriptor *d=[MTLComputePassDescriptor computePassDescriptor];
    MTLComputePassSampleBufferAttachmentDescriptor *a=d.sampleBufferAttachments[0];
    a.sampleBuffer=p->timers;a.startOfEncoderSampleIndex=i;a.endOfEncoderSampleIndex=i+1;
    p->timerMask|=1u<<(i/2);
    return [p->command computeCommandEncoderWithDescriptor:d];
}
static id<MTLAccelerationStructureCommandEncoder> blAccel(LightPass* p){
    if(!p->timers)return [p->command accelerationStructureCommandEncoder];
    MTLAccelerationStructurePassDescriptor* d=[MTLAccelerationStructurePassDescriptor accelerationStructurePassDescriptor];
    MTLAccelerationStructurePassSampleBufferAttachmentDescriptor* a=d.sampleBufferAttachments[0];
    a.sampleBuffer=p->timers;a.startOfEncoderSampleIndex=TBuild;a.endOfEncoderSampleIndex=TBuild+1;
    p->timerMask|=1u<<(TBuild/2);
    return [p->command accelerationStructureCommandEncoderWithDescriptor:d];
}
