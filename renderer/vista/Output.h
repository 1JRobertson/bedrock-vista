#pragma once
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

// Private Vista bridge only. No hooks in the normal launcher or API.
void BLConfigureOutput(CAMetalLayer *layer);
// The pinned presenter only asks this opaque handle for a texture
// before submitting it. Only an actual drawable goes back to DXMT's
// stock presentation calls. A private output returns YES when handled.
id BLDeferredTarget(CAMetalLayer* layer);
id<MTLTexture> BLRenderTarget(id handle);
BOOL BLFinishOutput(id<MTLCommandBuffer> command,id handle,double after);

double BLBeginAcquisition(CAMetalLayer *layer);
void BLEndAcquisition(id<CAMetalDrawable> drawable,double start);

// The callback takes only a resolved world texture and is used for
// explicit world-only proofs. The presentation surface stays private.
typedef id<MTLTexture> (*BLScaleWorld)(id<MTLCommandBuffer>,id<MTLTexture>);
id<MTLTexture> BLResolveMaterial(id<MTLCommandBuffer> command,id<MTLTexture> input,
                                 id<MTLTexture> spatial,BLScaleWorld proof);
