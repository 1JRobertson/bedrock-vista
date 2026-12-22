// The moving shutter already keeps a sparse set of world points in
// private Metal memory. Only a timed test can hold the last four sets.
// A lighting change, lost registration or large yaw invalidates them.
static void vistaCompareApproach(VistaState* v,LightPass* p,VistaFrame f,V4 z,
                                 id<MTLTexture> normal,id<MTLTexture> depth,
                                 id<MTLTexture> image,id<MTLBuffer> current,NSString* folder){
    if(!v->approach||current.length>8u*1024u*1024u||current.length<64)return;
    if(v->approachGeneration!=v->generation||v->approachMode!=(unsigned)p->mode){
        for(unsigned i=0;i<4;i++)v->checkpoints[i]=nil;
        v->approachMode=(unsigned)p->mode;v->approachGeneration=v->generation;
        v->approachIndex=0;
    }
    for(unsigned i=0;i<4;i++){
        id<MTLBuffer> earlier=v->checkpoints[i];
        if(!earlier)continue;
        VistaView prior=v->checkViews[i];
        float elapsed=f.now.eye.w-prior.eye.w;
        float span=simd_distance(f.now.eye.xyz,prior.eye.xyz);
        if(earlier.length!=current.length||elapsed<=0.f||elapsed>45.f||span>320.f||
           simd_dot(f.now.ahead.xyz,prior.ahead.xyz)<.993f){
            v->checkpoints[i]=nil;continue;
        }
        if(span<20.f)continue;
        id<MTLBuffer> stats=[p->command.device newBufferWithLength:80*272*sizeof(uint32_t)
                              options:MTLResourceStorageModeShared];
        if(!stats)continue;
        memset(stats.contents,0,stats.length);
        id<MTLComputeCommandEncoder> e=[p->command computeCommandEncoder];
        if(!e)continue;
        [e setComputePipelineState:v->approach];
        [e setBytes:&f length:sizeof(f) atIndex:0];[e setBytes:&z length:sizeof(z) atIndex:1];
        [e setBuffer:earlier offset:0 atIndex:2];[e setBuffer:stats offset:0 atIndex:3];
        [e setBuffer:v->volumes->volume offset:0 atIndex:4];
        [e setBytes:&prior.eye length:sizeof(prior.eye) atIndex:5];
        [e setTexture:normal atIndex:0];[e setTexture:depth atIndex:1];
        [e setTexture:v->code atIndex:2];[e setTexture:v->depth atIndex:3];[e setTexture:image atIndex:4];
        [e dispatchThreads:MTLSizeMake(current.length/64,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e endEncoding];
        NSString* file=[NSString stringWithFormat:@"approach-%u.bin",v->checkNumbers[i]];
        NSString* path=[folder stringByAppendingPathComponent:file];
        [p->command addCompletedHandler:^(id<MTLCommandBuffer> cb){
            if(cb.status!=MTLCommandBufferStatusCompleted)return;
            @autoreleasepool{
                NSData* bytes=[NSData dataWithBytesNoCopy:stats.contents length:stats.length freeWhenDone:NO];
                [bytes writeToFile:path options:NSDataWritingWithoutOverwriting error:nil];
            }
        }];
    }
    unsigned index=v->approachIndex++%4;
    v->checkpoints[index]=current;v->checkViews[index]=f.now;
    v->checkNumbers[index]=v->sequence;
}
