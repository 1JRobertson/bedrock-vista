#import <CommonCrypto/CommonDigest.h>
// QA only. Hold one raw sample buffer for a single command buffer and
// return aggregate mismatches, without transferring the images to the CPU.
static void auditSamples(LightPass *p,LightResources *r,uint32_t step,
                  id<MTLBuffer> original,id<MTLBuffer> counts) {
    id<MTLComputeCommandEncoder> c=[p->command computeCommandEncoder];
    if(!step)[c waitForFence:p->finished];
    [c setComputePipelineState:r->verifyPSO];
    [c setTexture:p->color atIndex:0];[c setTexture:p->depth atIndex:1];
    [c setBuffer:original offset:0 atIndex:0];[c setBuffer:counts offset:0 atIndex:1];
    [c setBytes:&step length:sizeof(step) atIndex:2];
    NSUInteger width=p->color.width,height=p->color.height,n=width*height*p->color.sampleCount;
    [c dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [c endEncoding];
    if(step&&r->incomingPSO){
        static _Thread_local unsigned checked;
        const char* limit=getenv("BL_AUDIT_DEPTH");
        if(limit&&++checked==(unsigned)atoi(limit)){
            id<MTLBuffer> plane=[p->command.device newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
            if(!plane)return;
            id<MTLComputeCommandEncoder> copy=[p->command computeCommandEncoder];
            if(!copy)return;
            [copy setComputePipelineState:r->incomingPSO];
            [copy setBuffer:original offset:0 atIndex:0];[copy setBuffer:plane offset:0 atIndex:1];
            [copy dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [copy endEncoding];
            [p->command addCompletedHandler:^(id<MTLCommandBuffer> done){
                if(done.status!=MTLCommandBufferStatusCompleted)return;
                unsigned char digest[CC_SHA256_DIGEST_LENGTH];
                CC_SHA256(plane.contents,(CC_LONG)plane.length,digest);
                char hash[65];
                for(unsigned i=0;i<sizeof(digest);i++)snprintf(hash+2*i,3,"%02x",digest[i]);
                fprintf(stderr,"[Audit] incoming depth %s\n",hash);
            }];
        }
    }
    if(step)[p->command addCompletedHandler:^(id<MTLCommandBuffer> cmd) {
        if(cmd.status!=MTLCommandBufferStatusCompleted)return;
        const uint32_t *a=counts.contents;
        fprintf(stderr,"[Audit] samples %lu changed depth %u alpha %u original %u\n",n,a[0],a[1],a[2]);
        if(step==3)fprintf(stderr,"[Audit] bypass checked %lu complete samples\n",n);
    }];
}
