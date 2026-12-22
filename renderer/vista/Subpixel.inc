// Reuse the live pigment map except at exact doubling, where each
// quad has a single source pixel and needs a second observation.
// Images and the encoder stay on the game's existing command queue.
static BLDetail* makeFineSurface(id<MTLDevice> dev,id<MTLLibrary> lib,NSUInteger samples,
                                 NSUInteger width,NSUInteger height){
    if(width<1280||height<720||width>2560||height>1440||(width==2560&&height==1440))return nil;
    BLDetail* d=[BLDetail new];
    BOOL doubled=width==1280&&height==720;
    if(doubled)d->terrain=newPSO(dev,lib,@"blSurface",@"blFineSurface",MTLPixelFormatRGBA8Unorm,MTLPixelFormatDepth32Float,1);
    d->copy=newPSO(dev,lib,@"blMediumTriangle",@"blWithSurface",MTLPixelFormatRGBA8Unorm,0,samples);
    d->transfer=vistaKernel(dev,lib,@"blSubpixel");
    d->verify=vistaKernel(dev,lib,@"blCheckSubpixel");
    if((doubled&&!d->terrain)||!d->copy||!d->transfer||!d->verify)return nil;
    MTLTextureUsage usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
    if(doubled)d->fine=image(dev,MTLPixelFormatRGBA8Unorm,2560,1440,usage);
    d->world=image(dev,MTLPixelFormatRGBA8Unorm,width,height,usage);
    MTLTextureDescriptor* t=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                        width:2560 height:1440 mipmapped:NO];
    t.storageMode=MTLStorageModeMemoryless;t.usage=MTLTextureUsageRenderTarget;
    if(doubled)d->z=[dev newTextureWithDescriptor:t];
    if(samples>1){
        t.textureType=MTLTextureType2DMultisample;t.sampleCount=samples;
        t.width=width;t.height=height;t.pixelFormat=MTLPixelFormatRGBA8Unorm;
        d->multisample=[dev newTextureWithDescriptor:t];
        if(!d->multisample)return nil;
    }
    return d->world&&(!doubled||(d->fine&&d->z))?d:nil;
}

static void resolveWorld(BLDetail* d,MTLRenderPassDescriptor* rp){
    MTLRenderPassColorAttachmentDescriptor* a=rp.colorAttachments[1];
    a.texture=d->multisample?:d->world;
    a.loadAction=MTLLoadActionDontCare;
    a.storeAction=d->multisample?MTLStoreActionMultisampleResolve:MTLStoreActionStore;
    if(d->multisample)a.resolveTexture=d->world;
}

static BOOL applyMaterial(id<MTLCommandBuffer> command,BLDetail* d,id<MTLTexture> geom,
                      id<MTLTexture> raw,id<MTLTexture> input,id<MTLTexture> world,
                      id<MTLTexture> spatial,id<MTLTexture> target,id<MTLBuffer> counts){
    if(!d||!input||!world||!spatial||!target||!geom||!raw||!d->fine||!d->transfer||
       target==spatial||target.pixelFormat!=spatial.pixelFormat)return NO;
    for(id<MTLTexture> t in @[world,input,geom,raw]){
        if(t.width!=d->world.width||t.height!=d->world.height||t.sampleCount!=1||t.device!=command.device)return NO;
    }
    if(!((d->fine.width==2560&&d->fine.height==1440)||
         (d->fine.width==world.width&&d->fine.height==world.height))||
       d->fine.device!=command.device||d->fine.sampleCount!=1)return NO;
    for(id<MTLTexture> t in @[spatial,target]){
        if(t.width!=2560||t.height!=1440||t.sampleCount!=1||t.device!=command.device)return NO;
    }
    id<MTLComputeCommandEncoder> enc=[command computeCommandEncoder];
    if(!enc)return NO;
    [enc setComputePipelineState:d->transfer];
    [enc setTexture:spatial atIndex:0];[enc setTexture:input atIndex:1];
    [enc setTexture:world atIndex:2];[enc setTexture:d->fine atIndex:3];
    [enc setTexture:geom atIndex:4];[enc setTexture:raw atIndex:5];
    [enc setTexture:target atIndex:6];
    [enc dispatchThreads:MTLSizeMake(1280,720,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
    if(counts){
        [enc memoryBarrierWithScope:MTLBarrierScopeTextures];
        [enc setComputePipelineState:d->verify];
        [enc setBuffer:counts offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(1280,720,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
    }
    [enc endEncoding];
    return YES;
}

#if BL_CAPTURE
// Optional paired shutters, only on the private output profiler. Use
// world-only replicas at both stages. Never read back a presentation image.
static void detailMotion(id<MTLCommandBuffer> command,LightResources* r,BLDetail* d,
                         id<MTLTexture> world,BLScaleWorld scale,NSString* path,
                         id<MTLTexture> spatial,id<MTLTexture> target){
    VistaState* v=r->vista;
    if(!v||!v->measureOutput||!v->movement||!v->volumes||v->sequence!=v->scaleSequence)return;
    V4 z=v->scaleInfo;z.w=1;
    BOOL second=z.z!=0;
    id<MTLDevice> gpu=command.device;
    id<MTLBuffer> bins;
    if(second){
        if(path||!scale||!v->scaleFolder||v->sequence!=v->movementSequence+1u)return;
        path=v->scaleFolder;bins=v->scaleBins;
        v->scaleFolder=nil;v->scaleBins=nil;
        spatial=scale(command,world);
        target=image(gpu,MTLPixelFormatRGBA8Unorm,2560,1440,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
        if(!applyMaterial(command,d,r->geometry,r->raw,world,world,spatial,target,nil))return;
    }else{
        if(!path||v->sequence!=v->movementSequence)return;
        bins=[gpu newBufferWithLength:2*VistaMovementBytes options:MTLResourceStorageModeShared];
        if(!bins)return;
        memset(bins.contents,0,bins.length);
    }
    for(unsigned i=0;i<2;i++){
        id<MTLTexture> stage=i?target:spatial;
        NSUInteger bytes=(stage.width/3)*(stage.height/3)*16;
        id<MTLBuffer> points=second?v->scaleMarks[i]:[gpu newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        v->scaleMarks[i]=second?nil:points;
        if(!vistaMotionPass(command,v,v->frame,z,r->geometry,r->projected,stage,nil,points,bins,i*VistaMovementBytes))return;
    }
    if(!second){
        v->scaleFolder=path;v->scaleBins=bins;
        return;
    }
    [command addCompletedHandler:^(id<MTLCommandBuffer> done){
        if(done.status==MTLCommandBufferStatusCompleted){
            NSData* bytes=[NSData dataWithBytes:bins.contents length:bins.length];
            [bytes writeToFile:[path stringByAppendingPathComponent:@"display-motion.bin"]
                        options:NSDataWritingWithoutOverwriting error:nil];
        }
    }];
}
static void detailPhoto(id<MTLCommandBuffer> command,LightResources* r,BLDetail* d,
                       id<MTLTexture> world,id<MTLTexture> original,id<MTLBuffer> counts,
                       NSString* path,BLScaleWorld scale){
    // Both colors are from the same tile, before any later game draws.
    // Use two private scalers with identical dimensions and conventions.
    id<MTLTexture> spatial=scale(command,world);
    id<MTLTexture> reference=scale(command,original);
    if(!spatial||!reference||spatial==reference||spatial.pixelFormat!=MTLPixelFormatRGBA8Unorm||
       reference.pixelFormat!=spatial.pixelFormat)return;
    id<MTLTexture> target=image(command.device,MTLPixelFormatRGBA8Unorm,2560,1440,
                               MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
    id<MTLBuffer> check=[command.device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    if(!check||!target)return;
    memset(check.contents,0,32);
    // Never pass the drawable or the interface texture into this pass.
    if(!applyMaterial(command,d,r->geometry,r->raw,world,world,spatial,target,check))return;
    detailMotion(command,r,d,world,scale,path,spatial,target);
    NSUInteger row=2560*4;
    id<MTLBuffer> a=[command.device newBufferWithLength:row*1440 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b=[command.device newBufferWithLength:row*1440 options:MTLResourceStorageModeShared];
    id<MTLBuffer> c=[command.device newBufferWithLength:row*1440 options:MTLResourceStorageModeShared];
    if(!a||!b||!c)return;
    id<MTLBlitCommandEncoder> copy=[command blitCommandEncoder];
    if(!copy)return;
    id<MTLTexture> colors[]={spatial,target,reference};
    id<MTLBuffer> readback[]={a,b,c};
    for(int i=0;i<3;i++){
        [copy copyFromTexture:colors[i] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                     sourceSize:MTLSizeMake(2560,1440,1) toBuffer:readback[i] destinationOffset:0
          destinationBytesPerRow:row destinationBytesPerImage:row*1440];
    }
    [copy endEncoding];
    [command addCompletedHandler:^(id<MTLCommandBuffer> done){
        if(done.status!=MTLCommandBufferStatusCompleted)return;
        @autoreleasepool{
            NSMutableDictionary* report=[@{@"input":@[@(world.width),@(world.height)]} mutableCopy];
            for(int i=0;i<2;i++){
                const uint32_t* n=i?check.contents:counts.contents;
                report[i?@"photo":@"live"]=@{@"equal":@(n[0]),@"surface":@(n[1]),@"protected":@(n[7]),
                    @"eligible":@(n[2]),@"changed":@(n[3]),@"errors":@(n[4]),@"difference":@(n[5]),
                    @"positive":@(n[6])};
            }
            saveImage(a,2560,1440,row,[path stringByAppendingPathComponent:@"spatial.png"],NO);
            saveImage(b,2560,1440,row,[path stringByAppendingPathComponent:@"material.png"],NO);
            saveImage(c,2560,1440,row,[path stringByAppendingPathComponent:@"stock1440.png"],NO);
            NSData* data=[NSJSONSerialization dataWithJSONObject:report options:0 error:nil];
            [data writeToFile:[path stringByAppendingPathComponent:@"material.json"]
                      options:NSDataWritingWithoutOverwriting error:nil];
        }
    }];
}
#endif

id<MTLTexture> BLResolveMaterial(id<MTLCommandBuffer> command,id<MTLTexture> input,
                                 id<MTLTexture> spatial,BLScaleWorld proof){
    id<MTLCommandQueue> queue=command.commandQueue;
    if(!queue)return nil;
    LightResources* r;
    BLDetail* d;
    id<MTLTexture> world,original;
    NSString* path;
    @synchronized(queue){
        r=objc_getAssociatedObject(queue,&resourcesKey);
        if(!r||!r->detail)return nil;
        d=r->detail;world=d->armed;original=d->original;path=d->request;
        d->armed=nil;d->request=nil;d->original=nil;
    }
    if(!world||!command.retainedReferences||input.width!=world.width||input.height!=world.height||
       clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-d->time>180000000ull)return nil;
    if(!d->output||d->output.pixelFormat!=spatial.pixelFormat)
        d->output=image(command.device,spatial.pixelFormat,2560,1440,
                        MTLTextureUsageShaderWrite|MTLTextureUsageShaderRead);
    if(!d->output)return nil;
    id<MTLBuffer> counts=nil;
    if(path&&proof&&original){
        counts=[command.device newBufferWithLength:32 options:MTLResourceStorageModeShared];
        if(counts)memset(counts.contents,0,32);
    }
    if(!applyMaterial(command,d,r->geometry,r->raw,input,world,spatial,d->output,counts))return nil;
#if BL_CAPTURE
    if(counts)detailPhoto(command,r,d,world,original,counts,path,proof);
    else if(!path)detailMotion(command,r,d,world,proof,nil,nil,nil);
#endif
    return d->output;
}
