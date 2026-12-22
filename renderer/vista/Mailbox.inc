// Opt-in path for the private 1440p output. The game still encodes
// a full MetalFX + material result on every update. Its command queue
// orders both the pixel copy and a matching serial. After a drawable
// becomes available, a single consumer copies the newest pair on that
// same queue. No CPU reads image data or holds up a game submission.
typedef struct { uint64_t serial; } BLStamp;
static _Atomic uint64_t displayedJobs;

@interface BLMailbox:NSObject {
@public
    id<MTLTexture> latest;
    id<MTLBuffer> stamp;
    BOOL measuring;
    __weak CAMetalLayer* layer;
    dispatch_queue_t worker;
    id<MTLCommandQueue> commands;
    // All access to the following fields is synchronized on self.
    BOOL busy,stopped;
    uint64_t ready,reserved,consumed,deliveries,failures;
    NSUInteger limit,inflight,peak;
    double duration;
#if BL_MAILBOX_TEST
    id<MTLTexture> (^testSink)(void);
    void (^testReceipt)(uint64_t);
#endif
}
- (void)stop;
- (BOOL)available;
- (void)reserve:(id<MTLCommandBuffer>)source serial:(uint64_t)n after:(double)seconds;
@end

@implementation BLMailbox
- (void)stop { @synchronized(self){stopped=YES;} }
- (BOOL)available { @synchronized(self){return !stopped;} }
- (void)fail:(BOOL)permanent {
    @synchronized(self) {
        // Never spin on a missing drawable. A later producer can retry.
        busy=NO;
        ++failures;
        if(permanent||failures>=3)stopped=YES;
        if(measuring)fprintf(stderr,"[Mailbox] unavailable %.7f %u\n",CACurrentMediaTime(),stopped);
    }
}
- (void)deliver {
    @autoreleasepool {
        if(![self available])return;
        double begin=CACurrentMediaTime();
        CAMetalLayer* canvas=layer;
        id<CAMetalDrawable> frame=nil;
        id<MTLTexture> target=nil;
#if BL_MAILBOX_TEST
        if(testSink)target=testSink();
        else
#endif
        {
            frame=[canvas nextDrawable];
            target=frame.texture;
        }
        double wait=(CACurrentMediaTime()-begin)*1000.;
        if(![self available])return;
        if(!target){[self fail:NO];return;}
        if(target.device!=latest.device||target.width!=latest.width||target.height!=latest.height||
           target.pixelFormat!=latest.pixelFormat||target.framebufferOnly){[self fail:YES];return;}
        // Each pending copy needs an independent receipt. Only the one
        // full-sized color texture is shared across all queued frames.
        id<MTLBuffer> receipt=[latest.device newBufferWithLength:sizeof(BLStamp) options:MTLResourceStorageModeShared];
        if(!receipt){[self fail:YES];return;}
        id<MTLCommandBuffer> copy=[commands commandBuffer];
        id<MTLBlitCommandEncoder> b=[copy blitCommandEncoder];
        if(!b){[self fail:YES];return;}
        [b copyFromTexture:latest toTexture:target];
        [b copyFromBuffer:stamp sourceOffset:0 toBuffer:receipt destinationOffset:0 size:sizeof(BLStamp)];
        [b endEncoding];
        uint64_t job,expected;
        double minimum,submit;
        @synchronized(self){
            if(stopped)return;
            if(ready<=reserved||inflight>=limit){[self fail:YES];return;}
            // A producer and its display copy reserve their positions
            // with the same lock. No wait for the layer, encoding or
            // commit runs under it. The GPU tag must confirm this order.
            [copy enqueue];
            expected=reserved=ready;
            minimum=duration;
            job=atomic_fetch_add_explicit(&displayedJobs,1,memory_order_relaxed)+1;
            submit=CACurrentMediaTime();
            inflight++;
            peak=MAX(peak,inflight);
            busy=NO;
        }
        if(frame){
            if(measuring)[frame addPresentedHandler:^(id<MTLDrawable> shown){
                fprintf(stderr,"[Mailbox] presented %llu %.7f\n",job,shown.presentedTime);
            }];
            if(minimum>0.)[copy presentDrawable:frame afterMinimumDuration:minimum];
            else [copy presentDrawable:frame];
        }
        [copy addCompletedHandler:^(id<MTLCommandBuffer> done){
            if(done.status!=MTLCommandBufferStatusCompleted){[self fail:YES];return;}
            const BLStamp* tag=receipt.contents;
            uint64_t n=tag->serial;
            @synchronized(self){
                if(self->stopped)return;
                if(n!=expected||!self->inflight){[self fail:YES];return;}
                self->inflight--;
                self->consumed=MAX(n,self->consumed);
                self->deliveries++;
                self->failures=0;
                if(self->measuring)fprintf(stderr,"[Mailbox] copied %llu %llu %.7f %.7f %.7f %.5f\n",
                        job,n,submit,done.GPUStartTime,done.GPUEndTime,wait);
#if BL_MAILBOX_TEST
                if(self->testReceipt)self->testReceipt(n);
#endif
                [self requestLocked];
            }
        }];
        [copy commit];
    }
}
- (void)requestLocked {
    if(!busy&&!stopped&&ready>reserved&&inflight<limit){
        busy=YES;
        dispatch_async(worker,^{[self deliver];});
    }
}
- (void)reserve:(id<MTLCommandBuffer>)source serial:(uint64_t)n after:(double)seconds {
    @synchronized(self){
        if(stopped)return;
        if(source.commandQueue!=commands||source.status!=MTLCommandBufferStatusNotEnqueued||
           n<=ready||!n){[self fail:YES];return;}
        // DXMT will commit its own work. Reserve a position now so
        // another drawable can be acquired during GPU execution.
        [source enqueue];
        ready=n;
        duration=seconds;
        [self requestLocked];
    }
}
@end

static BLMailbox* makeMailbox(CAMetalLayer* canvas,BOOL measure){
    BLMailbox* box=[BLMailbox new];
    box->layer=canvas;
    box->measuring=measure;
    box->worker=dispatch_queue_create("local.bedrock.vista.display",DISPATCH_QUEUE_SERIAL);
    id<MTLDevice> gpu=canvas.device;
    MTLTextureDescriptor* spec=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:canvas.pixelFormat
                                     width:OutputWidth height:OutputHeight mipmapped:NO];
    spec.storageMode=MTLStorageModePrivate;
    spec.hazardTrackingMode=MTLHazardTrackingModeTracked;
    spec.usage=MTLTextureUsageShaderRead;
    box->latest=[gpu newTextureWithDescriptor:spec];
    box->stamp=[gpu newBufferWithLength:sizeof(BLStamp) options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
    box->limit=MIN((NSUInteger)3,canvas.maximumDrawableCount);
    if(box->limit<2||!box->worker||!box->latest||!box->stamp)return nil;
    return box;
}
