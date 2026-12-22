// Compiled into a saved-frame test build only. Both grades read the
// same time, wave field, sky, light, visibility, camera and color
// samples. A second replay would include independent animation time.
static id<MTLTexture> referenceGrade(LightResources* r,LightPass* p,Params s){
    id<MTLTexture> source=p->color;
    MTLTextureDescriptor* descriptor=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:source.pixelFormat
                                                    width:source.width height:source.height mipmapped:NO];
    descriptor.textureType=source.textureType;
    descriptor.sampleCount=source.sampleCount;
    descriptor.storageMode=MTLStorageModePrivate;
    descriptor.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
    id<MTLTexture> temp=[source.device newTextureWithDescriptor:descriptor];
    if(!temp)return nil;
    id<MTLBlitCommandEncoder> copy=[p->command blitCommandEncoder];
    if(!copy)return nil;
    [copy waitForFence:p->finished];
    [copy copyFromTexture:source toTexture:temp];
    [copy endEncoding];
    MTLRenderPassDescriptor* desc=[MTLRenderPassDescriptor renderPassDescriptor];
    desc.colorAttachments[0].texture=temp;
    desc.colorAttachments[0].loadAction=MTLLoadActionLoad;
    desc.colorAttachments[0].storeAction=MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e=[p->command renderCommandEncoderWithDescriptor:desc];
    if(!e)return nil;
    drawGrade(e,s.transit.w>0.f?r->priorEclipse:r->prior,r,p,s);
    [e endEncoding];
    return temp;
}
static void compareGrades(LightResources* r,LightPass* p,id<MTLTexture> temp,id<MTLFence> ready){
    id<MTLBuffer> counts=[p->color.device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    if(!counts||!ready||!temp)return;
    memset(counts.contents,0,32);
    id<MTLComputeCommandEncoder> c=[p->command computeCommandEncoder];
    if(!c)return;
    [c waitForFence:ready];
    [c setComputePipelineState:r->compare];
    [c setTexture:p->color atIndex:0];[c setTexture:temp atIndex:1];
    [c setTexture:r->geometry atIndex:2];[c setTexture:r->raw atIndex:3];
    [c setBuffer:counts offset:0 atIndex:0];
    NSUInteger w=p->color.width,h=p->color.height,n=w*h*p->color.sampleCount;
    [c dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [c endEncoding];
    [p->command addCompletedHandler:^(id<MTLCommandBuffer> cmd){
        if(cmd.status!=MTLCommandBufferStatusCompleted)return;
        const unsigned* result=counts.contents;
        if(result[2])fprintf(stderr,"[Exposure] pixel %u %u surface %u z %.2f tap %u\n",
                             result[3],result[4],result[5],result[6]*.01,result[7]);
        fprintf(stderr,"[Exposure] tested %lu changed %u peak %u larger %u\n",n,result[0],result[1],result[2]);
    }];
}
