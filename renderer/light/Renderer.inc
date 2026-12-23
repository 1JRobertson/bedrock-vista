// Owned per-command-queue resources. A fresh table is needed on any resize.
#import "Shader.h"
#import "../horizon/Pool.h"
#if BL_COMPARE_GRADE
#import "Prior.h"
#endif
typedef struct {
    Matrix projection,view;
    V4 cloud,sun,right,up,tuning,frame,weather;
#if BL_VISTA
    V4 sampleOffsets[2],liquid,transit;
#endif
} Params;
typedef struct { V4 origin; uint32_t count,surface,byteOffset,reserved; } BLChunk;
enum {ShadowSize=2048};
#if BL_VISTA
@class VistaState;
#import "../vista/Output.h"
#include "../horizon/Eclipse.h"
@interface BLDetail:NSObject {
@public
    id<MTLRenderPipelineState> terrain,copy;
    id<MTLComputePipelineState> transfer,verify;
    id<MTLTexture> fine,z,multisample,world,output,armed,original;
    NSString* request;
    uint64_t time;
}
@end
@implementation BLDetail
@end
static BLDetail* makeFineSurface(id<MTLDevice>,id<MTLLibrary>,NSUInteger,NSUInteger,NSUInteger);
#endif
@interface LightResources:NSObject {
@public
    id<MTLRenderPipelineState> shadowPSO,surfacePSO,gradePSO,mirrorPSO,photoPSO;
    id<MTLComputePipelineState> readPSO,airPSO,inspectPSO,verifyPSO,incomingPSO;
    id<MTLDepthStencilState> depthState;
#if BL_COMPARE_GRADE
    id<MTLRenderPipelineState> prior,priorEclipse;
    id<MTLComputePipelineState> compare;
#endif
    id<MTLTexture> shadow,projected,geometry,raw,air,reflected,refDepth;
    id<MTLBuffer> choice;
    BLWaterLight *pool;
    NSUInteger samples;
    BOOL haveAnchor;
#if BL_VISTA
    VistaState *vista;
    BLDetail* detail;
    BLDetail* resolved;
    id<MTLTexture> stable[2];
    id<MTLComputePipelineState> accumulate;
    id<MTLRenderPipelineState> publish;
    unsigned stableIndex,stableSequence,stableGeneration;
    int stableMode;
    id<MTLComputePipelineState> medium,sky,irradiance,planMirror,checkMirror;
    id<MTLTexture> window,response;
    id<MTLRenderPipelineState> immersed,divePhoto,diveSurface;
    id<MTLRenderPipelineState> eclipse,eclipsePhoto,eclipseSurface;
    BOOL eclipsing,registeredOrigin;
    V3 origin;
    float firstTransit,lastTransit;
    id<MTLTexture> closest;
#endif
#if BL_CAPTURE
    NSString *filmDir;
    uint64_t filmStart;
    int lastFrame;
#endif
    V3 stableOrigin,initialOrigin;
}
@end
@implementation LightResources
@end
static id<MTLTexture> image(id<MTLDevice> dev,MTLPixelFormat fmt,NSUInteger w,NSUInteger h,MTLTextureUsage usage) {
    MTLTextureDescriptor *d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    d.storageMode=MTLStorageModePrivate;
    d.usage=usage;
    return [dev newTextureWithDescriptor:d];
}
#if BL_VISTA
#include "../vista/Client.inc"
#endif
static id<MTLRenderPipelineState> newPSO(id<MTLDevice> dev,id<MTLLibrary> lib,
                 NSString *vertex,NSString *fragment,MTLPixelFormat color,MTLPixelFormat depth,NSUInteger samples) {
    MTLRenderPipelineDescriptor *d=[MTLRenderPipelineDescriptor new];
    d.vertexFunction=[lib newFunctionWithName:vertex];
    if(fragment)d.fragmentFunction=[lib newFunctionWithName:fragment];
    if(!d.vertexFunction || (fragment && !d.fragmentFunction))return nil;
    d.rasterSampleCount=samples;
    if(color)d.colorAttachments[0].pixelFormat=color;
#if BL_VISTA
    if([fragment isEqualToString:@"blPublish"]||[fragment isEqualToString:@"blNormals"]||[fragment isEqualToString:@"blWithSurface"]||
       [fragment isEqualToString:@"blDiveSurface"]||[fragment isEqualToString:@"blEclipseSurface"])
        d.colorAttachments[1].pixelFormat=MTLPixelFormatRGBA8Unorm;
#endif
    if([fragment isEqualToString:@"blPhoto"]||[fragment isEqualToString:@"blDivePhoto"]||[fragment isEqualToString:@"blEclipsePhoto"]) {
        d.colorAttachments[1].pixelFormat=color;
        d.colorAttachments[2].pixelFormat=color;
    }
    if([fragment isEqualToString:@"blPublish"] || [fragment isEqualToString:@"blGrade"] || [fragment isEqualToString:@"blPhoto"] ||
       [fragment isEqualToString:@"blWithSurface"] || [fragment hasPrefix:@"blDive"] || [fragment hasPrefix:@"blEclipse"])
        d.colorAttachments[0].writeMask=MTLColorWriteMaskRed|MTLColorWriteMaskGreen|MTLColorWriteMaskBlue;
    d.depthAttachmentPixelFormat=depth;
    NSError *error=nil;
    id<MTLRenderPipelineState> state=[dev newRenderPipelineStateWithDescriptor:d error:&error];
#if BL_TEST
    if(error)fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);
#endif
    return state;
}
static LightResources *makeResources(id<MTLDevice> dev,NSUInteger w,NSUInteger h,NSUInteger samples) {
    NSError *error=nil;
    MTLCompileOptions *opt=[MTLCompileOptions new];
#if BL_VISTA
    // Keep visibility, block coordinates and horizon-cell tests in a
    // consistent arithmetic order across the two lighting schedules.
    opt.mathMode=MTLMathModeSafe;
#endif
    opt.preprocessorMacros=@{@"BL_SAMPLES":@(samples),@"BL_DIAGNOSTIC":@(BL_TEST||BL_CAPTURE)};
#if BL_COMPARE_GRADE
    opt.preprocessorMacros=@{@"BL_SAMPLES":@(samples),@"BL_DIAGNOSTIC":@1,@"BL_COMPARE_GRADE":@1};
#endif
    NSString *source=[NSString stringWithUTF8String:BLShader];
#if BL_TEST
    if(getenv("BL_SOURCE"))source=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:getenv("BL_SOURCE")]
        encoding:NSUTF8StringEncoding error:&error];
#endif
    if(!source)return nil;
    id<MTLLibrary> lib=[dev newLibraryWithSource:source options:opt error:&error];
    if(!lib) {
#if BL_TEST
        fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);
#endif
        return nil;
    }
    LightResources *r=[LightResources new];
    r->samples=samples;
    r->pool=[BLWaterLight make:lib];
    if(!r->pool)return nil;
#if BL_COMPARE_GRADE
    id<MTLLibrary> prior=[dev newLibraryWithSource:[NSString stringWithUTF8String:BLPrior] options:opt error:&error];
    if(!prior)return nil;
    r->prior=newPSO(dev,prior,@"blTriangle",@"blGrade",MTLPixelFormatRGBA8Unorm,0,samples);
    if([prior.functionNames containsObject:@"blEclipse"]){
        r->priorEclipse=newPSO(dev,prior,@"blTriangle",@"blEclipse",MTLPixelFormatRGBA8Unorm,0,samples);
        if(!r->priorEclipse)return nil;
    }
    r->compare=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"blCheckGrades"] error:&error];
    if(!r->prior||!r->compare)return nil;
#endif
#if BL_VISTA
    r->vista=vistaInit(dev,w,h);
    r->medium=vistaKernel(dev,lib,@"blMedium");
    if(!getenv("BEDROCK_VISTA_DUAL_MIRROR")){
        r->planMirror=vistaKernel(dev,lib,@"blPlanMirror");
        r->checkMirror=vistaKernel(dev,lib,@"blCheckMirror");
    }
    r->sky=vistaKernel(dev,lib,@"blSkyWindow");
    r->irradiance=vistaKernel(dev,lib,@"blEclipseLight");
    if(!r->medium||!r->sky||!r->irradiance)return nil;
    // At 2x retain the other depth too, so a grass ledge and the face
    // behind it can receive their own lighting before the resolve.
    r->closest=image(dev,samples==2?MTLPixelFormatRGBA16Uint:MTLPixelFormatRGBA8Uint,
                     w,h,MTLTextureUsageShaderWrite|MTLTextureUsageShaderRead);
    if(!r->vista||!r->closest)return nil;
    const char* output=getenv("BEDROCK_VISTA_OUTPUT");
    if(w>=1280&&h>=720&&w<=2560&&h<=1440&&(w<2560||h<1440)&&
       fabs((double)w/(double)h-16./9.)<=.115&&output&&!strcmp(output,"1440"))
        r->detail=makeFineSurface(dev,lib,samples,w,h);
    // A 2x window has one native texel per four output samples. At
    // fractional scales the main normals pass already measured pigment
    // on both sides of most pairs. Share that map, never the live atlas.
    if(r->detail&&!r->detail->terrain)r->detail->fine=r->vista->dye;
#endif
    r->shadowPSO=newPSO(dev,lib,@"blShadow",@"blLeaf",0,MTLPixelFormatDepth32Float,1);
    r->surfacePSO=newPSO(dev,lib,@"blSurface",@"blNormals",MTLPixelFormatRGBA16Float,MTLPixelFormatDepth32Float,1);
    r->mirrorPSO=newPSO(dev,lib,@"blMirror",@"blMirrorColor",MTLPixelFormatRGBA16Float,MTLPixelFormatDepth32Float,1);
    if(!r->mirrorPSO)return nil;
    NSString* triangle=@"blTriangle";
#if BL_VISTA
    triangle=@"blMediumTriangle";
    r->immersed=newPSO(dev,lib,triangle,@"blDive",MTLPixelFormatRGBA8Unorm,0,samples);
    r->eclipse=newPSO(dev,lib,triangle,@"blEclipse",MTLPixelFormatRGBA8Unorm,0,samples);
    if(!r->immersed||!r->eclipse)return nil;
    // On native output the world-only resolve has no spatial upscaler.
    // Share its attachments with the existing presentation path when present.
    if(r->vista->active){
        r->resolved=r->detail;
        if(!r->resolved){
            BLDetail* d=[BLDetail new];
            d->copy=newPSO(dev,lib,triangle,@"blWithSurface",MTLPixelFormatRGBA8Unorm,0,samples);
            d->world=image(dev,MTLPixelFormatRGBA8Unorm,w,h,MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead);
            if(samples>1){
                MTLTextureDescriptor* t=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                        width:w height:h mipmapped:NO];
                t.textureType=MTLTextureType2DMultisample;t.sampleCount=samples;
                t.storageMode=MTLStorageModeMemoryless;t.usage=MTLTextureUsageRenderTarget;
                d->multisample=[dev newTextureWithDescriptor:t];
            }
            if(d->copy&&d->world&&(samples==1||d->multisample))r->resolved=d;
        }
        r->accumulate=vistaKernel(dev,lib,@"blStableTerrain");
        r->publish=newPSO(dev,lib,@"blTriangle",@"blPublish",MTLPixelFormatRGBA8Unorm,0,samples);
        for(int i=0;i<2;i++)
            r->stable[i]=image(dev,MTLPixelFormatRGBA16Float,w,h,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
        if(!r->accumulate||!r->publish||!r->stable[0]||!r->stable[1])r->resolved=nil;
    }
    if(r->detail||r->resolved){
        r->diveSurface=newPSO(dev,lib,triangle,@"blDiveSurface",MTLPixelFormatRGBA8Unorm,0,samples);
        r->eclipseSurface=newPSO(dev,lib,triangle,@"blEclipseSurface",MTLPixelFormatRGBA8Unorm,0,samples);
        if(!r->diveSurface||!r->eclipseSurface)return nil;
    }
#if BL_CAPTURE
    r->divePhoto=newPSO(dev,lib,triangle,@"blDivePhoto",MTLPixelFormatRGBA8Unorm,0,samples);
    r->eclipsePhoto=newPSO(dev,lib,triangle,@"blEclipsePhoto",MTLPixelFormatRGBA8Unorm,0,samples);
    if(!r->divePhoto||!r->eclipsePhoto)return nil;
#endif
#endif
    r->gradePSO=newPSO(dev,lib,triangle,@"blGrade",MTLPixelFormatRGBA8Unorm,0,samples);
    r->airPSO=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"blAir"] error:&error];
    if(!r->airPSO)return nil;
    r->readPSO=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"blRead"] error:&error];
#if BL_TEST || BL_CAPTURE
#if BL_CAPTURE
    r->photoPSO=newPSO(dev,lib,triangle,@"blPhoto",MTLPixelFormatRGBA8Unorm,0,samples);
    if(!r->photoPSO)return nil;
#endif
    r->inspectPSO=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"blInspect"] error:&error];
    r->verifyPSO=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"blVerify"] error:&error];
    if(!r->inspectPSO || !r->verifyPSO)return nil;
    if(getenv("BL_AUDIT_DEPTH")){
        r->incomingPSO=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"blIncomingDepth"] error:&error];
        if(!r->incomingPSO)return nil;
    }
#endif
    MTLDepthStencilDescriptor *depth=[MTLDepthStencilDescriptor new];
    depth.depthWriteEnabled=YES;depth.depthCompareFunction=MTLCompareFunctionLess;
    r->depthState=[dev newDepthStencilStateWithDescriptor:depth];
    if(!r->readPSO || !r->depthState || !r->shadowPSO || !r->surfacePSO || !r->gradePSO)return nil;
    MTLTextureUsage usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
    r->reflected=image(dev,MTLPixelFormatRGBA16Float,(w+1)/2,(h+1)/2,usage);
    r->refDepth=image(dev,MTLPixelFormatDepth32Float,(w+1)/2,(h+1)/2,MTLTextureUsageRenderTarget);
    r->choice=[dev newBufferWithLength:256 options:MTLResourceStorageModePrivate];
    if(!r->reflected || !r->refDepth || !r->choice)return nil;
    r->shadow=image(dev,MTLPixelFormatDepth32Float,ShadowSize,ShadowSize,usage);
    r->projected=image(dev,MTLPixelFormatDepth32Float,w,h,usage);
    r->geometry=image(dev,MTLPixelFormatRGBA16Float,w,h,usage);
    r->raw=image(dev,MTLPixelFormatRGBA16Float,w,h,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
    r->air=image(dev,MTLPixelFormatRGBA16Float,(w+1)/2,(h+1)/2,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
    if(!r->air || !r->shadow || !r->projected || !r->geometry || !r->raw)return nil;
    return r;
}
static Params settings(LightPass *p,LightResources *r) {
    V3 sun=simd_normalize((V3){-.14f,.75f,-1.f});
#if BL_TEST
    float xx,yy,zz;
    if(getenv("BL_SUN") && sscanf(getenv("BL_SUN"),"%f,%f,%f",&xx,&yy,&zz)==3)
        sun=simd_normalize((V3){xx,yy,zz});
#endif
    if(p->mode==BLEvening)sun=simd_normalize((V3){.82f,.245f,-.58f});
    if(p->mode==BLSide)sun=simd_normalize((V3){-.48f,.82f,-.31f});
    if(p->mode==BLEclipse)sun=simd_normalize((V3){.9565255f,.25881905f,.13443089f});
    if(p->mode==BLStorm)sun=simd_normalize((V3){.47f,.32f,-.84f});
    if(p->mode==BLAurora)sun=simd_normalize((V3){-.59f,.49f,-.88f});
    V3 right=simd_normalize(simd_cross((V3){0,1,0},sun));
    V3 up=simd_cross(sun,right);
    float half=52.f;
    right/=half;up/=half;
    V3 anchor=p->draws?p->batches[0].offset.xyz:p->terrainOrigin,relative;
    // Different chunks can be submitted first on alternate frames.
    // Unwrap their grid offset before snapping the map to shadow texels.
    @synchronized(r) {
        if(r->haveAnchor) {
            V3 movement=anchor-r->stableOrigin;
            for(int axis=0;axis<3;axis++)anchor[axis]-=16.f*roundf(movement[axis]/16.f);
        }
        if(!r->haveAnchor)r->initialOrigin=anchor;
        relative=anchor-r->initialOrigin;
        r->stableOrigin=anchor;r->haveAnchor=YES;
    }
    float x=simd_dot(right,anchor),y=simd_dot(up,anchor);
    float halfSize=ShadowSize*.5f;
    V4 horizontal=simd_make_float4(right,roundf(x*halfSize)/halfSize-x);
    V4 vertical=simd_make_float4(up,roundf(y*halfSize)/halfSize-y);
    Params s={.projection=p->projection,.view=p->view,.sun=simd_make_float4(sun,1),
              .right=horizontal,.up=vertical};
#if BL_VISTA
    memcpy(s.sampleOffsets,p->sampleOffsets,sizeof(s.sampleOffsets));
#endif
    s.tuning=(V4){(float)p->mode,p->mode==BLEvening?1.f:0.f,p->mode==BLCompare?.5f:0,0};
    float brightness=fminf(1.f,fmaxf(0.f,(p->haze.z-.12f)/.75f));
    s.sun.w=brightness*brightness*(3.f-2.f*brightness);
    // Use elapsed time instead of periodically wrapping wall time. A
    // clock wrap previously made waves and moving lights jump every hour.
    static uint64_t origin;
    static dispatch_once_t epoch;
    dispatch_once(&epoch,^{origin=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);});
    float seconds=(float)((double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-origin)*1e-9);
#if BL_TEST
    seconds=getenv("BL_TIME")?atof(getenv("BL_TIME")):0;
#endif
    s.frame=(V4){anchor.x,anchor.z,seconds,s.sun.w};
    s.cloud=(V4){seconds*.43f-relative.x,seconds*.12f-relative.z,80.f+relative.y,.39f};
    if(p->mode==BLAurora)s.sun.w=0;
    if(p->mode==BLEclipse)s.sun.w=1;
    s.weather=(V4){-relative.x,72.f-relative.y,-relative.z,p->mode==BLStorm?1.f:0.f};
#if BL_VISTA
    if(r->vista&&r->vista->anchored)s.weather.xyz=r->vista->camera;
#endif
    return s;
}
enum PassKind { SurfacePass, SunPass, MirrorPass, FinePass, MirrorReference };
// A terrain batch occupies a 16-block section. Include two blocks of
// margin on all sides for plants, offsets and geometry on a boundary.
// Reject only a box wholly outside the orthographic sun projection.
// Camera frustum tests would remove precisely the shadows we need.
#if BL_VISTA
static inline BOOL outsideSun(V3 origin, Params s) {
    V3 center = origin + 8.f;
    V3 radius = {10.f, 10.f, 10.f};
    float x = simd_dot(center, s.right.xyz) + s.right.w;
    float y = simd_dot(center, s.up.xyz) + s.up.w;
    return fabsf(x) > 1.001f + simd_dot(simd_abs(s.right.xyz), radius) ||
           fabsf(y) > 1.001f + simd_dot(simd_abs(s.up.xyz), radius);
}
#endif

static BOOL geometryPass(LightPass *p,LightResources *r,Params s,enum PassKind kind) {
    BOOL sun=kind==SunPass,mirror=kind==MirrorPass||kind==MirrorReference;
    MTLRenderPassDescriptor *rp=[MTLRenderPassDescriptor renderPassDescriptor];
    rp.depthAttachment.texture=mirror?r->refDepth:sun?r->shadow:r->projected;
    rp.depthAttachment.loadAction=MTLLoadActionClear;
    rp.depthAttachment.storeAction=mirror?MTLStoreActionDontCare:MTLStoreActionStore;
    rp.depthAttachment.clearDepth=1;
    if(!sun) {
        rp.colorAttachments[0].texture=mirror?r->reflected:r->geometry;
        rp.colorAttachments[0].loadAction=MTLLoadActionClear;
        rp.colorAttachments[0].storeAction=MTLStoreActionStore;
        rp.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,0);
#if BL_VISTA
        if(kind==FinePass){
            rp.depthAttachment.texture=r->detail->z;
            rp.depthAttachment.storeAction=MTLStoreActionDontCare;
            rp.colorAttachments[0].texture=r->detail->fine;
        }else if(!mirror){
            rp.colorAttachments[1].texture=r->vista->dye;
            rp.colorAttachments[1].loadAction=MTLLoadActionClear;
            rp.colorAttachments[1].storeAction=MTLStoreActionStore;
            rp.colorAttachments[1].clearColor=MTLClearColorMake(0,0,0,0);
        }
#endif
    }
    if(kind!=FinePass&&kind!=MirrorReference)blRenderTimes(p,rp,sun?TShadow:mirror?TMirror:TSurface);
    id<MTLRenderCommandEncoder> e=[p->command renderCommandEncoderWithDescriptor:rp];
    if(!e)return NO;
    [e waitForFence:p->finished beforeStages:MTLRenderStageVertex];
    id<MTLRenderPipelineState> pipeline=mirror?r->mirrorPSO:sun?r->shadowPSO:r->surfacePSO;
#if BL_VISTA
    if(kind==FinePass)pipeline=r->detail->terrain;
#endif
    [e setRenderPipelineState:pipeline];
    if(mirror){
        [e setVertexBuffer:r->choice offset:0 atIndex:3];
        [e setFragmentBytes:&s length:sizeof(s) atIndex:0];
        [e setFragmentBuffer:r->choice offset:0 atIndex:1];
        [e setFragmentTexture:r->shadow atIndex:1];
    }
    [e setDepthStencilState:r->depthState];
    [e setVertexBytes:&s length:sizeof(s) atIndex:2];
    [e setFragmentTexture:p->atlas atIndex:0];
    MTLCullMode cull=MTLCullModeNone;
    MTLWinding winding=MTLWindingClockwise;
    [e setCullMode:cull];
    if(sun)[e setDepthBias:.1f slopeScale:.75f clamp:.0005f];
#if BL_VISTA
    if(sun && p->cameraReady){
        vistaCastSun(e,r->vista,p,s);
        [e setRenderPipelineState:pipeline];
        [e setVertexBytes:&s length:sizeof(s) atIndex:2];
    }
#endif
    for(int i=0;i<p->draws;i++) {
        Batch b=p->batches[i];
        if((sun||mirror) && b.surface==BLTranslucent)continue;
#if BL_VISTA
        if(sun && outsideSun(b.offset.xyz, s))continue;
#endif
        // Reconstruct the same visible face even when the camera is in
        // foliage. Opaque cubes can surround the eye with hidden backs.
        if(kind==SurfacePass||kind==FinePass) {
            if(b.cull!=cull){cull=b.cull;[e setCullMode:cull];}
            if(b.winding!=winding){winding=b.winding;[e setFrontFacingWinding:winding];}
        }
        BLChunk c={b.offset,(uint32_t)b.vertexCount,b.surface,(uint32_t)(b.vertexOffset&255),0};
        [e setVertexBuffer:b.vertices offset:b.vertexOffset&~(NSUInteger)255 atIndex:0];
        [e setVertexBytes:&c length:sizeof(c) atIndex:1];
        NSUInteger instances=1;
#if BL_VISTA
        if(kind==MirrorPass&&p->mirrorPlan){
            [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:b.type indexBuffer:b.indices
                   indexBufferOffset:b.indexOffset indirectBuffer:p->mirrorPlan
                indirectBufferOffset:i*sizeof(MTLDrawIndexedPrimitivesIndirectArguments)];
            continue;
        }
        if(mirror&&p->counts[BLTranslucent])instances=2;
#endif
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:b.count indexType:b.type
                     indexBuffer:b.indices indexBufferOffset:b.indexOffset instanceCount:instances];
    }
    [e endEncoding];
    return YES;
}
#if BL_VISTA
// No readback and no reuse of an earlier medium decision. Every job
// owns its arguments through completion on the game's command queue.
static void planMirror(LightPass* p,LightResources* r,id<MTLComputeCommandEncoder> enc){
    if(!p->counts[BLTranslucent]||p->draws<=0||p->draws>MaxDraws||!r->planMirror)return;
    typedef MTLDrawIndexedPrimitivesIndirectArguments Args;
    static_assert(sizeof(Args)==20&&offsetof(Args,instanceCount)==4,"indexed draw layout");
    id<MTLBuffer> buffer=[p->command.device newBufferWithLength:p->draws*sizeof(Args)
                                                      options:MTLResourceStorageModeShared];
    if(!buffer)return;
    Args* table=buffer.contents;
    for(int i=0;i<p->draws;i++){
        if(p->batches[i].count>UINT32_MAX)return;
        table[i]=(Args){(uint32_t)p->batches[i].count,2,0,0,0};
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:r->planMirror];
    [enc setBuffer:r->choice offset:0 atIndex:0];[enc setBuffer:buffer offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(p->draws,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    p->mirrorPlan=buffer;
}
static void checkMirror(LightPass* p,LightResources* r,id<MTLTexture> control){
    if(!control||!p->mirrorPlan||!r->checkMirror)return;
    id<MTLBuffer> counters=[p->command.device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    if(!counters)return;
    memset(counters.contents,0,16);
    id<MTLComputeCommandEncoder> enc=[p->command computeCommandEncoder];
    if(!enc)return;
    [enc setComputePipelineState:r->checkMirror];
    [enc setTexture:control atIndex:0];[enc setTexture:r->reflected atIndex:1];
    [enc setBuffer:counters offset:0 atIndex:0];[enc setBuffer:p->mirrorPlan offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(control.width,control.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [enc endEncoding];
    p->mirrorAudit=counters;
}
#endif
static BOOL unpack(LightPass *p,LightResources *r,Params s) {
    id<MTLComputeCommandEncoder> enc=blCompute(p,TRead);
    if(!enc)return NO;
    [enc waitForFence:p->finished];
    [enc setComputePipelineState:r->readPSO];
    [enc setTexture:p->color atIndex:0];[enc setTexture:p->depth atIndex:1];
    [enc setTexture:r->raw atIndex:2];
#if BL_VISTA
    [enc setTexture:r->closest atIndex:3];
#endif
    [enc setBytes:&s length:sizeof(s) atIndex:0];
    [enc dispatchThreads:MTLSizeMake(r->raw.width,r->raw.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [enc endEncoding];
    return YES;
}
#if BL_TEST || BL_CAPTURE
#include "Save.inc"
#include "Audit.inc"
#endif
#if BL_CAPTURE
#include "Capture.inc"
#endif
#if BL_TEST
static void inspect(LightPass *p,LightResources *r,Params s,int mode,NSString *file) {
    id<MTLDevice> d=p->color.device;
    NSUInteger width=r->raw.width,height=r->raw.height,row=(width*4+255)&~(NSUInteger)255;
    id<MTLTexture> t=image(d,MTLPixelFormatRGBA8Unorm,width,height,MTLTextureUsageShaderWrite);
    id<MTLBuffer> buf=[d newBufferWithLength:row*height options:MTLResourceStorageModeShared];
    if(!t || !buf)return;
    s.tuning.w=mode;
    id<MTLComputeCommandEncoder> c=[p->command computeCommandEncoder];
    [c setComputePipelineState:r->inspectPSO];[c setBytes:&s length:sizeof(s) atIndex:0];
    [c setTexture:r->raw atIndex:0];[c setTexture:r->geometry atIndex:1];[c setTexture:r->projected atIndex:2];[c setTexture:r->shadow atIndex:3];[c setTexture:t atIndex:4];
    [c dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [c endEncoding];
    id<MTLBlitCommandEncoder> b=[p->command blitCommandEncoder];
    [b copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(width,height,1)
              toBuffer:buf destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row*height];
    [b endEncoding];
    [p->command addCompletedHandler:^(id<MTLCommandBuffer> cmd) {
        if(cmd.status==MTLCommandBufferStatusCompleted)savePNG(buf,width,height,row,file);
    }];
}
#endif
static char resourcesKey;
static LightResources *resourcesFor(LightPass *p) {
    id<MTLCommandQueue> queue=p->command.commandQueue;
    if(!queue || !p->command.retainedReferences)return nil;
    id<MTLTexture> color=p->color;
    @synchronized(queue) {
        LightResources *r=objc_getAssociatedObject(queue,&resourcesKey);
        if(!r || r->samples!=color.sampleCount || r->raw.width!=color.width || r->raw.height!=color.height) {
            r=makeResources(color.device,color.width,color.height,color.sampleCount);
            objc_setAssociatedObject(queue,&resourcesKey,r,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        return r;
    }
}
#if BL_VISTA
#include "../vista/Subpixel.inc"
// Require both sky draws on the same queue and retained world resources.
// A menu, unknown world, failed batch or a new field cannot start the
// tracker. The optical estimate never writes observations.
static BOOL continueFlight(LightPass* p){
    id<MTLCommandQueue> queue=p->command.commandQueue;
    if(!queue||!p->command.retainedReferences)return NO;
    LightResources* r=objc_getAssociatedObject(queue,&resourcesKey);
    if(!r||r->samples!=p->color.sampleCount||r->raw.width!=p->color.width||r->raw.height!=p->color.height)return NO;
    VistaState* v=r->vista;
    if(!v||!v->active||!v->table||!v->tracking||!v->automatic||!v->anchored||v->explore||
       v->conflicts||!v->relocalized||v->anchorSerial||v->rebase||!v->map.columns)return NO;
    uint64_t now=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    V3 eye;
    if(!vistaGlide(&v->flight,&p->cloud,v->camera,now,v->generation,&eye))return NO;
    p->gliding=YES;p->glideTime=now;p->terrainOrigin=-eye;
    p->view=p->cloud.rotation;p->projection=p->cloud.projection;p->haze=p->cloud.fog;
    // Never borrow a game texture between encoders. Only aggregate
    // material colors survive while the atlas is unavailable.
    p->atlas=v->zero;
    return YES;
}
#endif
static void drawGrade(id<MTLRenderCommandEncoder> e,id<MTLRenderPipelineState> composite,
                      LightResources* r,LightPass* p,Params s) {
    (void)p;
    id<MTLRenderPipelineState> program=composite;
#if BL_VISTA
    if(s.transit.w>0.f){
        if(composite==r->gradePSO)program=r->eclipse;
        else if(composite==r->photoPSO)program=r->eclipsePhoto;
        else program=r->eclipseSurface;
    }
#endif
    [e setRenderPipelineState:program];[e setFragmentBytes:&s length:sizeof(s) atIndex:0];
    [e setFragmentTexture:r->raw atIndex:0];[e setFragmentTexture:r->geometry atIndex:1];
    [e setFragmentTexture:r->projected atIndex:2];[e setFragmentTexture:r->shadow atIndex:3];
    [e setFragmentTexture:r->air atIndex:4];[e setFragmentTexture:r->reflected atIndex:5];
    [e setFragmentBuffer:r->choice offset:0 atIndex:1];
    [e setFragmentTexture:r->pool->volume atIndex:13];
    [e setFragmentTexture:r->pool->slopes atIndex:14];
#if BL_VISTA
    [e setFragmentTexture:r->vista->horizon atIndex:6];
    [e setFragmentTexture:r->vista->bounce atIndex:7];
    [e setFragmentTexture:r->vista->subsurface atIndex:15];
    [e setFragmentTexture:r->vista->dye atIndex:16];
    VistaState *v=r->vista;
    V4 chart={0};
    BOOL observed=p->fieldActive&&v->explore&&v->confidence;
    if(observed)chart=vistaChart(v);
    [e setFragmentTexture:observed?v->confidence:v->zero atIndex:8];
    [e setFragmentTexture:r->closest atIndex:9];
    [e setFragmentTexture:observed&&v->coast&&v->frame.sun.y>-.115f?v->marine:v->zero atIndex:10];
    [e setFragmentTexture:s.transit.w>0.f?r->response:v->zero atIndex:12];
#if BL_COMPARE_GRADE
    [e setFragmentTexture:s.transit.w>0.f?r->window:v->zero atIndex:11];
#endif
    [e setFragmentBytes:&chart length:sizeof(chart) atIndex:2];
    [e setVertexBuffer:r->choice offset:0 atIndex:0];
#endif
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
#if BL_VISTA
#if BL_COMPARE_GRADE
    if(composite==r->prior||composite==r->priorEclipse)return;
#endif
    id<MTLRenderPipelineState> dive=composite==r->gradePSO?r->immersed:
        composite==r->photoPSO?r->divePhoto:r->diveSurface;
    [e setRenderPipelineState:dive];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:3 vertexCount:3];
#endif
}
#if BL_COMPARE_GRADE
#include "Compare.inc"
#endif
#if BL_CAPTURE
// The same barrier and eligibility decision as normal playback. This
// outer bracket includes the bypass and its signal forwarding. Matching
// only the alpha channel would not catch an accidental full-color write.
static void verifyBypass(LightPass* p,BOOL after){
    LightResources* r=resourcesFor(p);
    if(!r)return;
    if(!after){
        NSUInteger n=p->color.width*p->color.height*p->color.sampleCount;
        p->bypassInput=[p->color.device newBufferWithLength:n*8 options:MTLResourceStorageModePrivate];
        p->bypassCounts=[p->color.device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if(p->bypassCounts)memset(p->bypassCounts.contents,0,16);
    }
    if(p->bypassInput&&p->bypassCounts)
        auditSamples(p,r,after?3:0,p->bypassInput,p->bypassCounts);
}
#endif
#if BL_VISTA && !BL_COMPARE_GRADE
// Both render passes precede all forwarded game fences. Only the private
// resolved color crosses frames. Alpha, depth, and the stock half never do.
static BOOL stabilizeWorld(LightPass* p,LightResources* r,id<MTLTexture> current,
                           MTLRenderPassDescriptor* output,id<MTLFence> lit){
    VistaState* v=r->vista;
    VistaFrame* f=&v->frame;
    float dt=f->now.eye.w-f->previous.eye.w;
    unsigned use=f->options.w>0.f&&v->sequence==r->stableSequence+1u&&
                 r->stableGeneration==v->generation&&r->stableMode==p->mode&&dt>=0.f&&dt<.16f&&
                 simd_distance_squared(f->now.eye.xyz,f->previous.eye.xyz)<9.f&&
                 simd_dot(f->now.ahead.xyz,f->previous.ahead.xyz)>.99f&&
                 fabsf(f->now.ahead.w-f->previous.ahead.w)<.05f;
    unsigned index=r->stableIndex^1u;
    id<MTLComputeCommandEncoder> c=[p->command computeCommandEncoder];
    if(!c)return NO;
    [c waitForFence:lit];
    [c setComputePipelineState:r->accumulate];
    [c setTexture:current atIndex:0];[c setTexture:r->raw atIndex:1];[c setTexture:r->geometry atIndex:2];
    [c setTexture:v->horizon atIndex:3];[c setTexture:r->stable[index^1u] atIndex:4];
    [c setTexture:r->stable[index] atIndex:5];
    [c setBytes:f length:2*sizeof(VistaView) atIndex:0];
    [c setBytes:&use length:sizeof(use) atIndex:1];[c setBuffer:r->choice offset:0 atIndex:2];
    [c dispatchThreads:MTLSizeMake(current.width,current.height,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
    [c endEncoding];
    id<MTLRenderCommandEncoder> e=[p->command renderCommandEncoderWithDescriptor:output];
    if(!e)return NO;
    [e waitForFence:lit beforeStages:MTLRenderStageFragment];
    [e setRenderPipelineState:r->publish];
    [e setFragmentTexture:r->stable[index] atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    forwardSignals(p,e,YES);
    [e endEncoding];
    r->stableIndex=index;r->stableSequence=v->sequence;
    r->stableGeneration=v->generation;r->stableMode=p->mode;
    return YES;
}
#endif
static BOOL apply(LightPass *p) {
    id<MTLTexture> color=p->color;
    LightResources *r=resourcesFor(p);
    if(!r)return NO;
    Params s=settings(p,r);
#if BL_TEST || BL_CAPTURE
    id<MTLBuffer> original=nil,counters=nil;
    if(getenv("BEDROCK_LIGHT_AUDIT")) {
        NSUInteger bytes=color.width*color.height*color.sampleCount*8;
        original=[color.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        counters=[color.device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if(!original || !counters)return NO;
        memset(counters.contents,0,16);
        auditSamples(p,r,0,original,counters);
    }
#endif
    if(![r->pool update:p->command sun:s.sun weather:(V4){s.frame.z,s.weather.w,1,0}])return NO;
#if BL_VISTA
    VistaState* map=r->vista;
    p->cameraReady=map->active&&(p->draws||p->gliding)&&vistaCamera(map,p,s);
    if(p->gliding&&!p->cameraReady)return NO;
#endif
    if(!geometryPass(p,r,s,SunPass) || !geometryPass(p,r,s,SurfacePass) || !unpack(p,r,s))return NO;
#if BL_TEST
    inspect(p,r,s,0,@"original.png");
    inspect(p,r,s,1,@"normals.png");
    inspect(p,r,s,2,@"sun.png");
    inspect(p,r,s,3,@"matching.png");
    inspect(p,r,s,4,@"surfaces.png");
#elif BL_CAPTURE
#if BL_VISTA
    // The gallery never needs mesh readback. Wait for a registered
    // frame before consuming its shutter, including after a mode cut.
    BOOL photo=getenv("BEDROCK_VISTA_PHOTOS")!=NULL;
    NSString *dir=!photo&&(p->draws>=32||p->gliding)?captureRequest(NO):nil;
#else
    NSString *dir=p->draws>=32?captureRequest(NO):nil;
#endif
    BLFilmFrame *movie=!dir && p->draws>=32?movieRequest(r,color,p->mode):nil;
    if(movie)dir=movie->path;
#endif
#if BL_VISTA
    p->medium=r->choice;
    if(p->mode==BLEclipse){
        // The event moves in world space. Anchor once on entry, or if
        // the game finds the absolute origin after an unmatched cut.
        BOOL absolute=p->cameraReady&&map->anchored;
        V3 eye=absolute?map->camera:(V3){-s.frame.x,s.weather.y,-s.frame.y};
        float now=s.frame.z;
        if(!r->eclipsing||now-r->lastTransit>.85f){
            r->firstTransit=now;r->origin=eye;
        }
        if(absolute!=r->registeredOrigin)r->origin=eye;
        r->eclipsing=YES;r->registeredOrigin=absolute;r->lastTransit=now;
        float phase=map->fixedPhase?map->phase:transitPhase(now-r->firstTransit);
#if BL_TEST
        if(!map->fixedPhase)phase=0.f;
#endif
        s.transit=simd_make_float4(eye-r->origin,4.f+phase);
    }else r->eclipsing=NO;
    if(p->cameraReady){
        if(simd_distance_squared(map->frame.transit,s.transit)>.05f)
            map->frame.options.w=0.f;
        map->frame.transit=s.transit;
    }
    s.liquid.x=p->terrainOrigin.y;
    // Fog is corroboration only. It never establishes a plane by itself.
    BOOL blue=p->haze.x<=.002f&&p->haze.y>.008f&&p->haze.z>p->haze.y*1.42f;
    s.liquid.w=blue?2.f:0.f;
    // Only sample an exact one-block observation within the current
    // local grid. Dynamic caches can have a pending GPU upload, so the
    // medium kernel reads the field on the same ordered queue.
    if(p->cameraReady&&map->anchored&&map->table&&!map->rebase){
        int x=(int)floorf(map->camera.x),z=(int)floorf(map->camera.z);
        int u=(x>>4)-map->map.detail[0],w=(z>>4)-map->map.detail[1];
        if(u>=0&&u<80&&w>=0&&w<80){
            s.liquid.y=map->camera.y;
            s.liquid.z=(float)((w*80+u)*321+((z&15)*16+(x&15))+1);
            if(!map->explore)s.liquid.w+=1.f;
        }
    }
#endif
    id<MTLBlitCommandEncoder> init=[p->command blitCommandEncoder];
    if(!init)return NO;
    [init fillBuffer:r->choice range:NSMakeRange(0,256) value:255];
    [init endEncoding];
    id<MTLComputeCommandEncoder> shafts=blCompute(p,TAir);
    if(!shafts)return NO;
    [shafts setComputePipelineState:r->airPSO];
    [shafts setTexture:r->raw atIndex:0];[shafts setTexture:r->geometry atIndex:1];
    [shafts setTexture:r->shadow atIndex:2];[shafts setTexture:r->air atIndex:3];
    [shafts setTexture:r->projected atIndex:4];
    [shafts setBuffer:r->choice offset:0 atIndex:1];
    [shafts setBytes:&s length:sizeof(s) atIndex:0];
    [shafts dispatchThreads:MTLSizeMake(r->air.width,r->air.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
#if BL_VISTA
    if(map->column&&p->counts[BLTranslucent]){
        [shafts setComputePipelineState:map->column];
        [shafts setBuffer:r->choice offset:0 atIndex:2];
        for(int i=0;i<p->draws;i++){
            Batch b=p->batches[i];
            V3 e=b.offset.xyz;
            if(!b.vertexCount||b.surface==BLLeaves||e.y>28.f||e.y< -16.001f||
               e.x>.001f||e.z>.001f||e.x< -16.001f||e.z< -16.001f)continue;
            VistaSubmission job={b.offset,{(uint32_t)b.vertexCount,(uint32_t)b.count,0,b.surface},
                {(uint32_t)(b.vertexOffset&255),(uint32_t)(b.indexOffset&255),b.type==MTLIndexTypeUInt16?2u:4u,0}};
            [shafts setBuffer:b.vertices offset:b.vertexOffset&~(NSUInteger)255 atIndex:0];
            [shafts setBuffer:b.indices offset:b.indexOffset&~(NSUInteger)255 atIndex:1];
            [shafts setBytes:&job length:sizeof(job) atIndex:3];
            [shafts dispatchThreads:MTLSizeMake(b.count/3,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
    }
    [shafts memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [shafts setComputePipelineState:r->medium];
    [shafts setBuffer:r->choice offset:0 atIndex:0];
    [shafts setBytes:&s length:sizeof(s) atIndex:1];
    [shafts setBuffer:s.liquid.z>0.f?map->table:r->choice offset:s.liquid.z>0.f?map->nearOffset:0 atIndex:2];
    [shafts dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
    planMirror(p,r,shafts);
#endif
    [shafts endEncoding];
#if BL_VISTA
    id<MTLTexture> mirrorControl=nil;
    if(p->mirrorPlan&&dir&&!movie&&r->checkMirror){
        if(!geometryPass(p,r,s,MirrorReference))return NO;
        id<MTLBlitCommandEncoder> copy=[p->command blitCommandEncoder];
        if(copy){mirrorControl=vistaFieldCopy(r->reflected,copy);[copy endEncoding];}
    }
#endif
    if(p->counts[BLTranslucent] && !geometryPass(p,r,s,MirrorPass))return NO;
#if BL_VISTA
    if(mirrorControl)checkMirror(p,r,mirrorControl);
    if(s.transit.w>0.f){
        if(!r->window)r->window=image(color.device,MTLPixelFormatRGBA16Float,color.width,color.height,
                            MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
        if(!r->window)return NO;
        id<MTLComputeCommandEncoder> sky=blCompute(p,TWindow);
        if(!sky)return NO;
        [sky setComputePipelineState:r->sky];
        [sky setTexture:r->raw atIndex:0];[sky setTexture:r->geometry atIndex:1];
        [sky setTexture:r->projected atIndex:2];[sky setTexture:r->reflected atIndex:3];
        [sky setTexture:r->window atIndex:4];[sky setTexture:r->pool->slopes atIndex:5];
        [sky setBuffer:r->choice offset:0 atIndex:0];
        [sky setBytes:&s length:sizeof(s) atIndex:1];
        [sky dispatchThreads:MTLSizeMake(color.width,color.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
        [sky endEncoding];
    }
    // Interactive gallery shutters need the two color attachments only.
    // Keep the full audit capture available to explicit research runs.
    NSString *checkpoint=movie||!dir?nil:dir;
    p->waveSlope=r->pool->slopes;p->waveFlux=r->pool->volume;p->waveMirror=r->reflected;
    p->waveAnchor=s.frame;p->waveSun=s.sun;p->projected=r->projected;
    vistaApply(r->vista,p,r->geometry,r->raw,r->projected,checkpoint);
    if(p->gliding){
        if(!p->fieldActive)return NO;
        if(checkpoint)vistaFlightProof(map,p,r->raw,r->geometry,r->projected,checkpoint);
    }
    if(s.transit.w>0.f){
        if(!r->response)r->response=image(color.device,MTLPixelFormatRGBA32Float,color.width,color.height,
                              MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
        if(!r->response)return NO;
        id<MTLComputeCommandEncoder> transfer=blCompute(p,TResponse);
        if(!transfer)return NO;
        [transfer setComputePipelineState:r->irradiance];
        [transfer setTexture:r->raw atIndex:0];[transfer setTexture:r->geometry atIndex:1];
        [transfer setTexture:r->projected atIndex:2];[transfer setTexture:r->shadow atIndex:3];
        [transfer setTexture:r->air atIndex:4];[transfer setTexture:map->horizon atIndex:6];
        [transfer setTexture:r->window atIndex:11];[transfer setTexture:r->response atIndex:12];
        [transfer setTexture:r->pool->volume atIndex:13];
        [transfer setTexture:map->subsurface atIndex:15];
        [transfer setBytes:&s length:sizeof(s) atIndex:0];
        [transfer setBuffer:r->choice offset:0 atIndex:1];
        [transfer dispatchThreads:MTLSizeMake(color.width,color.height,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
        [transfer endEncoding];
    }
    id<MTLTexture> vistaReference=nil;
    if(photo&&!movie&&p->fieldActive&&p->draws>=32){
        dir=captureRequest(NO);
        if(dir&&getenv("BEDROCK_VISTA_TIMESTAMPS"))vistaReference=vistaPhotoCheck(map,p,r->geometry,r->projected,dir);
    }
    BLDetail* fine=r->detail;
    if(fine){
        @synchronized(p->command.commandQueue){fine->armed=nil;fine->original=nil;fine->request=nil;}
        if(p->mode==BLCompare||p->draws<32||!r->vista->active||
           r->vista->spatialOnly||(fine->terrain&&!geometryPass(p,r,s,FinePass)))fine=nil;
    }
#endif
    MTLRenderPassDescriptor *rp=[MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture=color;
    rp.colorAttachments[0].loadAction=MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction=MTLStoreActionStore;
    id<MTLRenderPipelineState> composite=r->gradePSO;
#if BL_CAPTURE
    id<MTLTexture> before=nil,after=nil;
#if BL_VISTA
    // During a timed photo use one extra, GPU-private resolve to assess
    // motion. Never read the game's color target after its fence.
    BOOL second=photo&&!movie&&!dir&&!fine&&map&&map->marks!=nil;
    if(dir||second) {
#else
    if(dir) {
#endif
        before=attachPhoto(p,rp,1);after=attachPhoto(p,rp,2);
        if(before && after)composite=r->photoPSO;
        else {
            dir=nil;
            rp.colorAttachments[1]=[MTLRenderPassColorAttachmentDescriptor new];
            rp.colorAttachments[2]=[MTLRenderPassColorAttachmentDescriptor new];
        }
    }
#endif
#if BL_VISTA
    if(fine&&!dir){
        resolveWorld(fine,rp);
        composite=fine->copy;
    }
    if(p->fieldActive){
        s.weather.xyz=r->vista->camera;
        if(r->vista->explore)s.tuning.w=r->vista->camera.y-r->vista->fogHeight;
    }
#endif
#if BL_COMPARE_GRADE
    id<MTLTexture> prior=referenceGrade(r,p,s);
    id<MTLFence> completion=[p->color.device newFence];
    if(!prior||!completion)return NO;
#endif
#if BL_VISTA && !BL_COMPARE_GRADE
    id<MTLFence> lit=nil;
    id<MTLTexture> current=nil;
    MTLRenderPassDescriptor* filtered=nil;
    if(r->resolved&&p->fieldActive&&p->cameraReady&&map->anchored&&
       map->horizon.width==color.width&&map->horizon.height==color.height&&
       p->mode!=BLCompare&&p->mode!=BLStorm){
        lit=[color.device newFence];
        if(lit){
            filtered=[MTLRenderPassDescriptor renderPassDescriptor];
            filtered.colorAttachments[0]=rp.colorAttachments[0];
#if BL_CAPTURE
            if(after&&composite==r->photoPSO){
                current=after;
                filtered.colorAttachments[1]=rp.colorAttachments[2];
            }else
#endif
            {
                resolveWorld(r->resolved,rp);
                composite=r->resolved->copy;
                current=r->resolved->world;
                filtered.colorAttachments[1]=rp.colorAttachments[1];
            }
        }
    }
    if(!lit)r->stableSequence=0;
#endif
    blRenderTimes(p,rp,TGrade);
    id<MTLRenderCommandEncoder> e=[p->command renderCommandEncoderWithDescriptor:rp];
    if(!e)return NO;
    drawGrade(e,composite,r,p,s);
#if BL_COMPARE_GRADE
    [e updateFence:completion afterStages:MTLRenderStageFragment];
#endif
#if BL_VISTA && !BL_COMPARE_GRADE
    if(lit)[e updateFence:lit afterStages:MTLRenderStageFragment];
    else
#endif
    forwardSignals(p,e,YES);
    [e endEncoding];
#if BL_VISTA && !BL_COMPARE_GRADE
    if(lit&&!stabilizeWorld(p,r,current,filtered,lit)){
        // The original grade is already valid. Signal it even when
        // an optional encoder could not be obtained.
        r->stableSequence=0;
        id<MTLBlitCommandEncoder> end=[p->command blitCommandEncoder];
        [end waitForFence:lit];
        for(id<MTLFence> fence in p->signals)[end updateFence:fence];
        [end endEncoding];
    }
#endif
#if BL_VISTA
#if BL_CAPTURE
    if(map&&(map->marks||(photo&&!movie&&dir&&map->movement)))
        vistaMeasureMovement(map,p,r->geometry,r->projected,after?:(fine?fine->world:nil),dir,vistaReference);
#endif
    if(fine){
        @synchronized(p->command.commandQueue){
            fine->armed=dir?after:fine->world;
            fine->time=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if(dir&&!movie){
                fine->request=dir;fine->original=before;
            }
        }
    }
#endif
#if BL_COMPARE_GRADE
    compareGrades(r,p,prior,completion);
#endif
#if BL_TEST || BL_CAPTURE
    if(original)auditSamples(p,r,p->mode==BLCompare?2:1,original,counters);
#endif
#if BL_TEST
    unpack(p,r,s);
    inspect(p,r,s,0,@"enhanced.png");
#elif BL_CAPTURE
    if(dir) {
        readPair(p,before,after,dir,movie);
    }
#endif
    return YES;
}
