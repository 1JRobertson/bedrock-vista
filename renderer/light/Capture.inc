// Compiled only for explicit, local QA. One atomic request produces one
// matched scene pair. Neither command stream nor desktop is recorded.
static NSString *captureRequest(BOOL film) {
    static _Thread_local uint64_t next[2];
    uint64_t now=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if(now<next[film])return nil;
    next[film]=now+250000000;
    const char *key=film?"film":"request";
    const char *root=getenv("BEDROCK_LIGHT_PROOF");
    if(!root || root[0]!='/')return nil;
    int fd=open(root,O_RDONLY|O_NOFOLLOW|O_DIRECTORY|O_CLOEXEC);
    if(fd<0)return nil;
    struct stat st;
    NSString *result=nil;
    if(fstat(fd,&st)==0 && st.st_uid==getuid() && !(st.st_mode&077)) {
        int request=openat(fd,key,O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC);
        if(request>=0){
            char name[4]={0};
            if(fstat(request,&st)==0 && S_ISREG(st.st_mode) && st.st_uid==getuid() &&
               st.st_size==3 && read(request,name,3)==3 && strspn(name,"0123456789")==3) {
                NSString *item=[NSString stringWithFormat:@"%@%s",film?@"reel-":@"",name];
                if(mkdirat(fd,item.fileSystemRepresentation,0700)==0){
                    unlinkat(fd,key,0);
                    result=[[NSString stringWithUTF8String:root] stringByAppendingPathComponent:item];
                }
            }
            close(request);
        }
    }
    close(fd);
    return result;
}

// The next Bedrock encoder may immediately reuse its untracked color buffer
// for hand/HUD. Emit two private, tracked attachments on the *same* draw.
static id<MTLTexture> attachPhoto(LightPass *p,MTLRenderPassDescriptor *rp,int slot) {
    NSUInteger w=p->color.width,h=p->color.height,samples=p->color.sampleCount;
    MTLTextureDescriptor *d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                           width:w height:h mipmapped:NO];
    d.usage=MTLTextureUsageRenderTarget;
    d.storageMode=MTLStorageModePrivate;
#if BL_VISTA
    // Both diagnostic world colors can use the same spatial scaler.
    d.usage|=MTLTextureUsageShaderRead;
#endif
    id<MTLTexture> output=[p->color.device newTextureWithDescriptor:d];
    if(!output)return nil;
    MTLRenderPassColorAttachmentDescriptor *a=rp.colorAttachments[slot];
    a.loadAction=MTLLoadActionDontCare;
    if(samples==1) {
        a.storeAction=MTLStoreActionStore;a.texture=output;
    } else {
        d.usage=MTLTextureUsageRenderTarget;
        d.textureType=MTLTextureType2DMultisample;d.sampleCount=samples;
        d.storageMode=MTLStorageModeMemoryless;
        a.texture=[p->color.device newTextureWithDescriptor:d];
        a.storeAction=MTLStoreActionMultisampleResolve;a.resolveTexture=output;
    }
    return a.texture?output:nil;
}
// Capture is explicitly armed for a maximum of twelve seconds. At most
// two pairs can wait for readback/encoding. Skip any other frames rather
// than stalling submission or building up an unbounded queue of images.
@interface BLFilmFrame:NSObject {
@public
    NSString *path;
    dispatch_semaphore_t lock;
}
@end
@implementation BLFilmFrame
-(void)dealloc {if(lock)dispatch_semaphore_signal(lock);}
@end

// The default proof format is timed at 30 Hz. With a 60 Hz client
// cap, retaining every submission avoids picking alternating short
// and long steps at rounding boundaries. Both formats retain real time.
#ifndef BL_FILM_RATE
#define BL_FILM_RATE 30
#endif
#if BL_FILM_RATE != 30 && BL_FILM_RATE != 60
#error BL_FILM_RATE must be 30 or 60
#endif
static BLFilmFrame *movieRequest(LightResources *r,id<MTLTexture> color,int mode) {
    if(!getenv("BEDROCK_LIGHT_FILM") || color.width>2048 || color.height>1200)return nil;
    static dispatch_once_t once;
    static dispatch_semaphore_t available;
    dispatch_once(&once,^{available=dispatch_semaphore_create(2);});
    @synchronized(r) {
        uint64_t now=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if(!r->filmDir) {
            r->filmDir=captureRequest(YES);
            if(!r->filmDir)return nil;
            r->filmStart=now;
            r->lastFrame=-1;
        }
        uint64_t ns=now-r->filmStart;
        if(ns>=12000000000ull){r->filmDir=nil;return nil;}
        int index=BL_FILM_RATE==60?r->lastFrame+1:(int)((ns*30+500000000)/1000000000);
        if(index<=r->lastFrame || index>=12*BL_FILM_RATE)return nil;
        if(dispatch_semaphore_wait(available,DISPATCH_TIME_NOW))return nil;
        r->lastFrame=index;
        BLFilmFrame *frame=[BLFilmFrame new];
        frame->lock=available;
        frame->path=[r->filmDir stringByAppendingPathComponent:
                     [NSString stringWithFormat:@"%03d-%08llu-%d",index,ns/1000,mode]];
        return frame;
    }
}
static void readPair(LightPass *p,id<MTLTexture> before,id<MTLTexture> after,NSString *dir,BLFilmFrame *movie) {
    NSUInteger w=before.width,h=before.height,row=(w*4+255)&~(NSUInteger)255;
    id<MTLBuffer> a=[before.device newBufferWithLength:row*h options:MTLResourceStorageModeShared];
    id<MTLBuffer> b=[after.device newBufferWithLength:row*h options:MTLResourceStorageModeShared];
    if(!a || !b)return;
    id<MTLBlitCommandEncoder> blit=[p->command blitCommandEncoder];
    if(!blit)return;
    for(int i=0;i<2;i++) {
        [blit copyFromTexture:i?after:before sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(w,h,1) toBuffer:i?b:a destinationOffset:0
       destinationBytesPerRow:row destinationBytesPerImage:row*h];
    }
    [blit endEncoding];
    int mode=p->mode,draws=p->draws;
    [p->command addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        if(cb.status==MTLCommandBufferStatusCompleted)
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^{
                @autoreleasepool {
                    NSString *left=movie?[dir stringByAppendingString:@"-original.jpg"]:[dir stringByAppendingPathComponent:@"original.png"];
                    NSString *right=movie?[dir stringByAppendingString:@"-enhanced.jpg"]:[dir stringByAppendingPathComponent:@"enhanced.png"];
                    if(!movie){
                        NSDictionary *meta=@{@"mode":@(mode),@"draws":@(draws),@"width":@(w),@"height":@(h)};
                        NSData *json=[NSJSONSerialization dataWithJSONObject:meta options:0 error:nil];
                        NSString *path=[dir stringByAppendingPathComponent:@"frame.json"];
                        if(![json writeToFile:path options:NSDataWritingWithoutOverwriting error:nil])return;
                    }
                    saveImage(a,w,h,row,left,movie!=nil);
                    saveImage(b,w,h,row,right,movie!=nil);
                }
            });
    }];
}
