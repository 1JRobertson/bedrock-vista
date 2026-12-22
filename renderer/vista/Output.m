#import "Output.h"
#import <MetalFX/MetalFX.h>
#import <objc/runtime.h>
#import <stdatomic.h>
#import <QuartzCore/QuartzCore.h>
#if BL_DISPLAY_STATS
#import <AppKit/NSApplication.h>
#import <AppKit/NSWindow.h>
#import <AppKit/NSScreen.h>
#endif

// The swap chain's own final process still renders at the original window
// size. Only the surface handed to Core Animation changes resolution. All
// original and enhanced frames take the same path, even menus and the HUD.
// Never feed text or the inventory into a temporal accumulator.
enum { OutputWidth=2560, OutputHeight=1440 };
#include "Mailbox.inc"
@interface BLPresentation : NSObject {
@public
    id<MTLFXSpatialScaler> scale;
    id<MTLTexture> input,output;
    BOOL measure,announced;
    BLMailbox* mailbox;
}
@end
@implementation BLPresentation
@end

static char layerKey,frameKey,acquisitionKey;
static _Atomic uint64_t issued;
double BLBeginAcquisition(CAMetalLayer* layer){
    BLPresentation* p=objc_getAssociatedObject(layer,&layerKey);
    if(p&&p->measure&&!p->announced){
        p->announced=YES;
        fprintf(stderr,"[Output] first drawable sync %d, hidden %d, opacity %.2f\n",
                layer.displaySyncEnabled,layer.hidden,layer.opacity);
    }
    return p&&p->measure?CACurrentMediaTime():0.;
}
void BLEndAcquisition(id<CAMetalDrawable> drawable,double start){
    if(!drawable||!start)return;
    double wait=(CACurrentMediaTime()-start)*1000.;
    objc_setAssociatedObject(drawable,&acquisitionKey,@(wait),OBJC_ASSOCIATION_RETAIN);
}
static BLPresentation *makePresentation(id<MTLDevice> device,MTLPixelFormat format,
                                        NSUInteger width,NSUInteger height) {
    if(!device||width<960||height<540||width>OutputWidth||height>OutputHeight||
        (width==OutputWidth&&height==OutputHeight)||
        (format!=MTLPixelFormatBGRA8Unorm&&format!=MTLPixelFormatRGBA8Unorm)||
        ![MTLFXSpatialScalerDescriptor supportsDevice:device])return nil;
    // Leave portrait, ultrawide and unusual resize steps alone.
    if(fabs((double)width/(double)height-16./9.)>.115)return nil;
    MTLFXSpatialScalerDescriptor *d=[MTLFXSpatialScalerDescriptor new];
    d.inputWidth=width;d.inputHeight=height;
    d.outputWidth=OutputWidth;d.outputHeight=OutputHeight;
    d.colorTextureFormat=d.outputTextureFormat=format;
    d.colorProcessingMode=MTLFXSpatialScalerColorProcessingModePerceptual;
    BLPresentation *p=[BLPresentation new];
    p->scale=[d newSpatialScalerWithDevice:device];
    if(!p->scale)return nil;
    MTLTextureDescriptor *t=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                   width:width height:height mipmapped:NO];
    t.storageMode=MTLStorageModePrivate;
    t.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead|p->scale.colorTextureUsage;
    p->input=[device newTextureWithDescriptor:t];
    t.width=OutputWidth;t.height=OutputHeight;
    t.usage=MTLTextureUsageShaderRead|p->scale.outputTextureUsage;
    p->output=[device newTextureWithDescriptor:t];
    if(!p->output||!p->input)return nil;
    p->scale.inputContentWidth=width;p->scale.inputContentHeight=height;
    p->scale.colorTexture=p->input;p->scale.outputTexture=p->output;
    p->measure=getenv("BEDROCK_LIGHT_TIMING")!=NULL;
    return p;
}

void BLConfigureOutput(CAMetalLayer *layer) {
    const char *mode=getenv("BEDROCK_VISTA_OUTPUT");
    if(!layer||!mode||strcmp(mode,"1440"))return;
    BLPresentation* previous=objc_getAssociatedObject(layer,&layerKey);
    if(previous)[previous->mailbox stop];
    CGSize size=layer.drawableSize;
    BLPresentation *p=makePresentation(layer.device,layer.pixelFormat,
                                   (NSUInteger)size.width,(NSUInteger)size.height);
    if(p) {
        BOOL prior=layer.displaySyncEnabled;
        const char* fast=getenv("BEDROCK_VISTA_UNCAPPED");
        // Explicitly uncapped private runs can otherwise inherit a
        // synchronized layer even when the game requests no frame cap.
        // Only the isolated 60 Hz mode explicitly requests a synced
        // layer. The upstream bridge may otherwise undo gfx_vsync.
        const char* queued=getenv("BEDROCK_VISTA_MAILBOX");
        const char* pacing=getenv("BEDROCK_DXMT_PRESENT_PACING");
        if(fast&&!strcmp(fast,"1")){
            if(queued&&!strcmp(queued,"1")&&(!pacing||strcmp(pacing,"1"))&&layer.allowsNextDrawableTimeout)
                p->mailbox=makeMailbox(layer,p->measure);
            // The optional consumer can synchronize with the panel
            // without blocking encoding of new game frames.
            layer.displaySyncEnabled=p->mailbox!=nil;
        }else{
            const char* sync=getenv("BEDROCK_VISTA_SYNC");
            if(sync&&!strcmp(sync,"1"))layer.displaySyncEnabled=YES;
        }
        layer.framebufferOnly=NO;
        layer.drawableSize=CGSizeMake(OutputWidth,OutputHeight);
        if(p->measure)fprintf(stderr,"[Output] layer %d %d %lu %lu %lu\n",prior,layer.displaySyncEnabled,
                              (unsigned long)layer.maximumDrawableCount,(unsigned long)size.width,(unsigned long)size.height);
    }
    objc_setAssociatedObject(layer,&layerKey,p,OBJC_ASSOCIATION_RETAIN);
}

id BLDeferredTarget(CAMetalLayer* layer){
    BLPresentation* p=objc_getAssociatedObject(layer,&layerKey);
    return p&&[p->mailbox available]?p:nil;
}
id<MTLTexture> BLRenderTarget(id handle) {
    if(object_getClass(handle)==BLPresentation.class)return ((BLPresentation*)handle)->input;
    id<CAMetalDrawable> drawable=handle;
    id<MTLTexture> real=drawable.texture;
    BLPresentation *p=objc_getAssociatedObject(drawable.layer,&layerKey);
    if(!p||real.width!=OutputWidth||real.height!=OutputHeight||real.pixelFormat!=p->input.pixelFormat||
       real.device!=p->input.device||real.framebufferOnly)return real;
    // Retain the exact resources chosen for this drawable even if a resize
    // arrives before present. Never retain a drawable from the layer.
    objc_setAssociatedObject(drawable,&frameKey,p,OBJC_ASSOCIATION_RETAIN);
    return p->input;
}

#if BL_FINAL_MATERIAL
static id<MTLTexture> scaleWorld(id<MTLCommandBuffer> command,id<MTLTexture> world){
    if(!world||world.width<1280||world.height<720||world.pixelFormat!=MTLPixelFormatRGBA8Unorm||
       world.storageMode!=MTLStorageModePrivate||!(world.usage&MTLTextureUsageShaderRead))return nil;
    BLPresentation* photo=makePresentation(command.device,world.pixelFormat,world.width,world.height);
    if(!photo)return nil;
    photo->scale.colorTexture=world;
    [photo->scale encodeToCommandBuffer:command];
    return photo->output;
}
#endif
static BOOL encodeOutput(id<MTLCommandBuffer> command,BLPresentation *p,id<MTLTexture> dst,BOOL* material) {
    if(material)*material=NO;
    if(!p||!command||!dst||dst.framebufferOnly||command.device!=p->input.device||
       dst.device!=command.device||dst.width!=OutputWidth||dst.height!=OutputHeight||
       dst.pixelFormat!=p->input.pixelFormat)return NO;
    [p->scale encodeToCommandBuffer:command];
    id<MTLTexture> source=p->output;
#if BL_FINAL_MATERIAL
    id<MTLTexture> surface=BLResolveMaterial(command,p->input,p->output,scaleWorld);
    if(surface){source=surface;if(material)*material=YES;}
#endif
    // MetalFX requires private storage. A drawable can have a different
    // storage mode and need not permit arbitrary shader writes.
    id<MTLBlitCommandEncoder> b=[command blitCommandEncoder];
    if(!b)return NO;
    [b copyFromTexture:source toTexture:dst];
    [b endEncoding];
    return YES;
}

static void finishDeferred(id<MTLCommandBuffer> cmd,BLPresentation* p,double after){
    BLMailbox* box=p->mailbox;
    if(![box available])return;
    @synchronized(box){
        if(!box->commands)box->commands=cmd.commandQueue;
        if(box->commands!=cmd.commandQueue){[box fail:YES];return;}
    }
    uint64_t serial=atomic_fetch_add_explicit(&issued,1,memory_order_relaxed)+1;
    BLStamp value={serial};
    id<MTLBuffer> marker=[cmd.device newBufferWithBytes:&value length:sizeof(value) options:MTLResourceStorageModeShared];
    BOOL detail=NO;
    if(!marker||!encodeOutput(cmd,p,box->latest,&detail)){[box fail:YES];return;}
    id<MTLBlitCommandEncoder> b=[cmd blitCommandEncoder];
    if(!b){[box fail:YES];return;}
    [b copyFromBuffer:marker sourceOffset:0 toBuffer:box->stamp destinationOffset:0 size:sizeof(value)];
    [b endEncoding];
    double start=CACurrentMediaTime();
    if(p->measure)fprintf(stderr,"[Mailbox] rendered %.7f %lu %lu %u %u %llu %u\n",start,
                          (unsigned long)p->input.width,(unsigned long)p->input.height,
                          OutputWidth,OutputHeight,serial,detail);
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> done){
        // Retain the marker explicitly, even for unretained commands.
        BOOL ok=done.status==MTLCommandBufferStatusCompleted&&marker.length==sizeof(BLStamp);
        if(p->measure)fprintf(stderr,"[Mailbox] finished %llu %.7f %.7f %.7f %u\n",serial,start,
                              done.GPUStartTime,done.GPUEndTime,ok);
        if(!ok)[box fail:YES];
    }];
    [box reserve:cmd serial:serial after:after];
}
BOOL BLFinishOutput(id<MTLCommandBuffer> command,id handle,double after) {
    if(object_getClass(handle)==BLPresentation.class){
        finishDeferred(command,handle,after);
        return YES;
    }
    id<CAMetalDrawable> drawable=handle;
    BLPresentation *p=objc_getAssociatedObject(drawable,&frameKey);
    if(!p)return NO;
    objc_setAssociatedObject(drawable,&frameKey,nil,OBJC_ASSOCIATION_ASSIGN);
    BOOL material=NO;
    BOOL ok=encodeOutput(command,p,drawable.texture,&material);
    if(p->measure){
        NSNumber* waited=objc_getAssociatedObject(drawable,&acquisitionKey);
        objc_setAssociatedObject(drawable,&acquisitionKey,nil,OBJC_ASSOCIATION_ASSIGN);
        double lag=waited?waited.doubleValue:-1.;
        uint64_t serial=atomic_fetch_add_explicit(&issued,1,memory_order_relaxed)+1;
        double start=CACurrentMediaTime();
#if BL_DISPLAY_STATS
        // During a measured private run, distinguish a covered or
        // off-Space client from late frames. Never raise the window,
        // poll another application, or substitute these for scanout.
        if(serial%240==1)dispatch_async(dispatch_get_main_queue(),^{
            NSWindow* w=NSApp.keyWindow?:NSApp.mainWindow;
            fprintf(stderr,"[Output] client %.7f active %d window %d visible %d space %d exposed %d refresh %ld\n",
                    CACurrentMediaTime(),NSApp.active,w!=nil,w.visible,w.onActiveSpace,
                    !!(w.occlusionState&NSWindowOcclusionStateVisible),(long)w.screen.maximumFramesPerSecond);
        });
#endif
        fprintf(stderr,"[Output] timing %.7f %lu %lu %u %u %u %llu %u\n",start,
                (unsigned long)p->input.width,(unsigned long)p->input.height,OutputWidth,OutputHeight,ok,serial,material);
        // A submission, a completed GPU command and a display scanout
        // are different events. Track the first two without holding a
        // drawable, game texture or window until the callback returns.
        [command addCompletedHandler:^(id<MTLCommandBuffer> done){
            BOOL success=done.status==MTLCommandBufferStatusCompleted;
            fprintf(stderr,"[Output] finished %llu %.7f %.7f %.7f %.5f %u\n",serial,start,
                    done.GPUStartTime,done.GPUEndTime,lag,success);
        }];
    }
    return NO;
}
