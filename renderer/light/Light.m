#import "Light.h"
#import <objc/runtime.h>
#import <simd/simd.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#import <stdio.h>
#if BL_CAPTURE
#import <QuartzCore/QuartzCore.h>
#endif

#include "Control.inc"
#if BL_VISTA
#include "../vista/Flight.h"
#endif
typedef simd_float4 V4;
typedef simd_float3 V3;
typedef simd_float4x4 Matrix;
enum { BLOpaque=1, BLLeaves, BLTranslucent };
static char psoKey;
void BLRegister(id<MTLRenderPipelineState> state,MTLRenderPipelineDescriptor *d) {
    if(!state||!enabled())return;
    NSString *vs=d.vertexFunction.name,*ps=d.fragmentFunction.name;
    int kind=0;
    if([vs hasPrefix:@"vs_7822bef1_"] && [ps hasPrefix:@"ps_08a13812_"])kind=BLOpaque;
    if([vs hasPrefix:@"vs_be486fa1_"] && [ps hasPrefix:@"ps_cf3ef3b7_"])kind=BLLeaves;
    if([vs hasPrefix:@"vs_3faf9c56_"] && [ps hasPrefix:@"ps_6d8a07b7_"])kind=BLTranslucent;
#if BL_VISTA
    if([ps hasPrefix:@"ps_110b02c1_"]){
        if([vs hasPrefix:@"vs_b1916477_"])kind=-1;
        if([vs hasPrefix:@"vs_86b85849_"])kind=-2;
    }
#endif
    if(kind)objc_setAssociatedObject(state,&psoKey,@(kind),OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}
typedef struct {
    uint64_t gpu;
    NSUInteger length;
    __unsafe_unretained id<MTLBuffer> buffer;
} Resident;
typedef struct {
    __unsafe_unretained id<MTLBuffer> vertices,indices;
    NSUInteger vertexOffset,vertexCount,indexOffset,count;
    MTLIndexType type;
    V4 offset;
    uint32_t surface;
    MTLCullMode cull;
    MTLWinding winding;
} Batch;
enum {MaxRanges=16384,MaxDraws=8192};
@interface LightPass:NSObject {
@public
    id<MTLCommandBuffer> command;
    id<MTLTexture> color,depth,atlas;
    NSMutableDictionary<NSNumber*,id<MTLTexture>> *textures;
    id<MTLBuffer> table[3];
    NSUInteger pos[3];
    Resident *ranges;
    Batch *batches;
    NSMutableArray *held;
    int nRanges,draws,kind,attempts,rejected,counts[4],rangeCap,drawCap;
    int missingTable,missingCamera,missingMesh,missingAtlas;
    Matrix projection,view;
    V4 haze;
    V3 terrainOrigin;
    BOOL invalid;
    MTLCullMode cull;
    MTLWinding winding;
    int mode;
#if BL_CAPTURE
    id<MTLBuffer> bypassInput,bypassCounts;
#endif
#if BL_VISTA
    V4 sampleOffsets[2];
    id<MTLBuffer> medium,waterProbe,mirrorPlan,mirrorAudit;
    id<MTLTexture> waveSlope,waveFlux,waveMirror,projected;
    V4 waveAnchor,waveSun;
    BOOL checkView;
    BOOL cameraReady,gliding;
    VistaCloud cloud;
    uint64_t glideTime;
    uint32_t fieldActive,reliefFaces,rayTriangles,refit,reused,surfaceActive;
    uint32_t routeKind,routeRadius,routeSequence,routeStamp[2];
    int32_t chunkX,chunkZ;
    id<MTLCounterSampleBuffer> timers;
    MTLTimestamp cpuStart,gpuStart;
    unsigned timerMask;
    double hostStart;
#endif
    id<MTLFence> finished;
    NSMutableArray<id<MTLFence>> *signals;
    MTLRenderStages stages[32];
#if BL_TEST
    NSMutableSet *moved;
#endif
}
@end
@implementation LightPass
- (void)dealloc {free(ranges);free(batches);}
@end

// No pointer obtained from a shader table is dereferenced. Resolve each
// address against actual resident Metal allocations and check its range.
static Resident findResident(LightPass *p,uint64_t address,NSUInteger length) {
    if(address)for(int i=p->nRanges-1;i>=0;i--) {
        Resident r=p->ranges[i];
        if(address>=r.gpu && r.length>=length && address-r.gpu<=r.length-length)return r;
    }
    return (Resident){0};
}
static const void *shared(id<MTLBuffer> b,NSUInteger start,NSUInteger n) {
    if(!b || b.storageMode!=MTLStorageModeShared || n>b.length || start>b.length-n || !b.contents)return NULL;
    return (const unsigned char*)b.contents+start;
}
static char passKey;
static LightPass *passFor(id<MTLCommandEncoder> e){return objc_getAssociatedObject(e,&passKey);}
// Only the private replay driver can request an audit of a bypass.
// A regular opt-out never allocates lighting or verification resources.
static BOOL auditBypass(void){
#if BL_CAPTURE
    return getenv("BL_MODULE")&&getenv("BL_AUDIT_BYPASS")&&getenv("BEDROCK_LIGHT_AUDIT");
#else
    return NO;
#endif
}
void BLBegin(id<MTLCommandBuffer> cb,MTLRenderPassDescriptor *desc,id<MTLRenderCommandEncoder> e) {
    if(!enabled()&&!auditBypass())return;
    MTLRenderPassColorAttachmentDescriptor *a=desc.colorAttachments[0];
    MTLRenderPassDepthAttachmentDescriptor *d=desc.depthAttachment;
    id<MTLTexture> t=a.texture,z=d.texture;
    if(!cb || !e || !t || !z || t.pixelFormat!=MTLPixelFormatRGBA8Unorm ||
       z.pixelFormat!=MTLPixelFormatDepth32Float_Stencil8 || d.clearDepth!=1 ||
       t.width<480 || t.height<270 || t.width>4096 || t.height>2560 ||
       t.width*t.height>6000000 || (t.sampleCount!=1 && t.sampleCount!=2 && t.sampleCount!=4) ||
       t.textureType!=z.textureType || (t.textureType!=MTLTextureType2D && t.textureType!=MTLTextureType2DMultisample) ||
       (t.usage && !(t.usage&MTLTextureUsageShaderRead)) || (z.usage && !(z.usage&MTLTextureUsageShaderRead)) ||
       t.width!=z.width || t.height!=z.height || t.sampleCount!=z.sampleCount ||
       a.loadAction!=MTLLoadActionClear || d.loadAction!=MTLLoadActionClear ||
       a.storeAction!=MTLStoreActionStore || d.storeAction!=MTLStoreActionStore ||
       t.mipmapLevelCount!=1 || z.mipmapLevelCount!=1 || t.arrayLength!=1 || z.arrayLength!=1 ||
       t.storageMode==MTLStorageModeMemoryless || z.storageMode==MTLStorageModeMemoryless ||
       desc.colorAttachments[1].texture || a.resolveTexture || d.resolveTexture) return;
    int mode=enabled()?currentMode():BLStock;
    if((mode<=0||mode>BLMaxMode)&&!auditBypass())return;
    LightPass *p=[LightPass new];
    p->mode=mode;
#if BL_VISTA
    // Convert positions inside each pixel to signed offsets in NDC.
    // Use the original pass pattern. A center sample needs no correction.
    if(t.sampleCount>1) {
        MTLSamplePosition offset[4];
        NSUInteger n=[desc getSamplePositions:NULL count:0];
        if(n==t.sampleCount)n=[desc getSamplePositions:offset count:n];
        else if(n==0) {
            n=t.sampleCount;
            [t.device getDefaultSamplePositions:offset count:n];
        }
        if(n==t.sampleCount)for(unsigned i=0;i<n;i++){
            p->sampleOffsets[0][i]=(offset[i].x-.5f)*2.f/(float)t.width;
            p->sampleOffsets[1][i]=(.5f-offset[i].y)*2.f/(float)t.height;
        }
    }
#endif
    p->signals=[NSMutableArray new];
    p->command=cb;p->color=t;p->depth=z;p->held=[NSMutableArray new];p->textures=[NSMutableDictionary new];

    objc_setAssociatedObject(e,&passKey,p,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}
void BLResident(id<MTLRenderCommandEncoder> e,id<MTLResource> r) {
    LightPass *p=passFor(e);
    if(!p || p->invalid)return;
    if([r conformsToProtocol:@protocol(MTLTexture)]) {
        id<MTLTexture> t=(id<MTLTexture>)r;
        if(t.textureType==MTLTextureType2D && t.width>=256 && t.height>=128 && t.sampleCount==1 &&
           (t.pixelFormat==MTLPixelFormatRGBA8Unorm || t.pixelFormat==MTLPixelFormatRGBA8Unorm_sRGB) &&
           t.gpuResourceID._impl && p->textures.count<128)p->textures[@(t.gpuResourceID._impl)]=t;
        return;
    }
    if(![r conformsToProtocol:@protocol(MTLBuffer)])return;
    id<MTLBuffer> b=(id<MTLBuffer>)r;
    if(p->nRanges>=MaxRanges){p->invalid=YES;return;}
    if(p->nRanges==p->rangeCap) {
        int n=p->rangeCap?2*p->rangeCap:16;
        Resident *next=realloc(p->ranges,n*sizeof(Resident));
        if(!next){p->invalid=YES;return;}
        p->ranges=next;p->rangeCap=n;
    }
    [p->held addObject:b];
    p->ranges[p->nRanges++]=(Resident){b.gpuAddress,b.length,b};
}
void BLBinding(id<MTLRenderCommandEncoder> e,unsigned index,id<MTLBuffer> b,NSUInteger offset) {
    if(index!=16 && index!=29 && index!=130)return;
    LightPass *p=passFor(e);if(!p)return;
    int i=index==16?0:index==29?1:2;
    if(b)p->table[i]=b;
    p->pos[i]=offset;
}
void BLRaster(id<MTLRenderCommandEncoder> e,MTLCullMode cull,MTLWinding winding) {
    LightPass *p=passFor(e);
    if(p){p->cull=cull;p->winding=winding;}
}
void BLState(id<MTLRenderCommandEncoder> e,id<MTLRenderPipelineState> state) {
    LightPass *p=passFor(e);if(!p)return;
    p->kind=[objc_getAssociatedObject(state,&psoKey) intValue];
}
typedef struct {uint64_t address;uint32_t stride,length;} Entry;
typedef struct {Matrix projection,view,model;V4 data[18];} Constants;
static BOOL validTransform(const Constants *c) {
    const float *v=(const float*)c;
    for(int i=0;i<48;i++)if(!isfinite(v[i]))return NO;
    if(v[0]<.1f || v[0]>8 || v[5]<.2f || v[5]>9 || v[11]!=-1 ||
       v[10]<-1.1f || v[10]>-1 || v[14]>=0 || v[14]<-1 || v[15]!=0 ||
       v[32]!=1||v[37]!=1||v[42]!=1||v[47]!=1 || simd_length(c->model.columns[3].xyz)>8192)return NO;
    for(int i=0;i<3;i++)if(fabsf(simd_length(c->view.columns[i].xyz)-1)>.01f)return NO;
    return YES;
}
#if BL_TEST
#include "Camera.inc"
#endif
#if BL_VISTA
static void observeSky(LightPass* p,NSUInteger count){
    if(p->invalid||p->cloud.seen&4u)return;
    unsigned part=p->kind==-1?1u:2u;
    if((part==1u&&count!=33)||(part==2u&&(count<192||count>524288)))return;
    const Entry *input=shared(p->table[0],p->pos[0],sizeof(Entry));
    const uint64_t *constants=shared(p->table[1],p->pos[1],8);
    if(!input||!constants||((uintptr_t)input&7)||((uintptr_t)constants&7)||input->stride!=16)return;
    NSUInteger bytes=(part==1u?8:22)*sizeof(V4);
    Resident cb=findResident(p,*constants,bytes);
    const V4 *v=cb.buffer?shared(cb.buffer,*constants-cb.gpu,bytes):NULL;
    if(!v||((uintptr_t)v&15))return;
    if(part==1u){
        if(v[4].x!=2000.f||v[5].y!=2000.f||v[6].z!=2000.f||v[7].w!=1.f)return;
        memcpy(&p->cloud.vault,v,sizeof(Matrix));
    }else{
        if(simd_length(v[8]-(V4){16,0,0,0})!=0.f||simd_length(v[9]-(V4){0,4,0,0})!=0.f||
           simd_length(v[10]-(V4){0,0,16,0})!=0.f||v[11].w!=1.f)return;
        memcpy(&p->cloud.projection,v,sizeof(Matrix));memcpy(&p->cloud.rotation,v+4,sizeof(Matrix));
        p->cloud.offset=v[11].xyz;p->cloud.fog=v[21];
    }
    if(p->cloud.seen&part)p->cloud.seen|=4u;
    p->cloud.seen|=part;
}
static BOOL continueFlight(LightPass *p);
#endif
void BLIndexed(id<MTLRenderCommandEncoder> e,MTLPrimitiveType primitive,NSUInteger count,
               MTLIndexType type,id<MTLBuffer> indices,NSUInteger offset,NSUInteger instances,
               NSInteger baseVertex,NSUInteger instance) {
    LightPass *p=passFor(e);if(!p || !p->kind)return;
#if BL_VISTA
    if(p->kind<0){
        if(primitive==MTLPrimitiveTypeTriangle&&instances==1&&!baseVertex&&!instance&&indices)observeSky(p,count);
        return;
    }
#endif
    p->attempts++;
    NSUInteger width=type==MTLIndexTypeUInt16?2:4;
    if(p->invalid)return;
    if(p->draws>=MaxDraws || baseVertex!=0 || instance!=0 || instances!=1 ||
       primitive!=MTLPrimitiveTypeTriangle || !count || count>3000000 || count%3 ||
       !indices || offset%width || count*width>indices.length || offset>indices.length-count*width){
        p->rejected++;return;
    }
    const Entry *input=shared(p->table[0],p->pos[0],sizeof(Entry));
    const uint64_t *constants=shared(p->table[1],p->pos[1],8);
    if(!input || !constants || ((uintptr_t)input&7) || ((uintptr_t)constants&7) ||
       input->stride!=20 || input->length<20 || (input->address&3)){p->missingTable++;p->rejected++;return;}
    Resident vb=findResident(p,input->address,input->length),cb=findResident(p,*constants,sizeof(Constants));
    const Constants *c=cb.buffer?shared(cb.buffer,*constants-cb.gpu,sizeof(Constants)):NULL;
    if(!vb.buffer){p->missingMesh++;p->rejected++;return;}
    if(!c || ((uintptr_t)c&15) || !validTransform(c)){p->missingCamera++;p->rejected++;return;}
#if BL_TEST
    moveEye(p,c);
#endif
    const uint64_t *args=shared(p->table[2],p->pos[2],80);
    id<MTLTexture> atlas=args && !((uintptr_t)args&7)?p->textures[@(args[8])]:nil;
    if(!atlas || (p->atlas && atlas!=p->atlas)){p->missingAtlas++;p->rejected++;return;}
    p->atlas=atlas;
    if(!p->draws){
        p->projection=c->projection;p->view=c->view;p->haze=c->data[8];
        p->terrainOrigin=c->model.columns[3].xyz;
#if BL_TEST
        if(getenv("BL_VIEW")) {
            for(int i=0;i<30;i++) {
                V4 value=((const V4*)c)[i];
                fprintf(stderr,"C%02d % .5g % .5g % .5g % .5g\n",i,value.x,value.y,value.z,value.w);
            }
        }
#endif
    } else if(memcmp(&p->projection,&c->projection,sizeof(Matrix)) || memcmp(&p->view,&c->view,sizeof(Matrix))) {
        p->invalid=YES;return;
    }
#if BL_TEST
    if(getenv("BL_VERTEX") && !p->counts[p->kind]) {
        const uint16_t *v=shared(vb.buffer,input->address-vb.gpu,input->length);
        for(unsigned k=0;v && k<20 && k<input->length/20;k++) {
            const uint16_t *q=v+(k*(input->length/20)/20)*10;
            fprintf(stderr,"surface %d vertex %u %u %04x %04x %u %u %u %u\n",
                    p->kind,k,q[3],q[4],q[5],q[6],q[7],q[8],q[9]);
        }
    }
#endif
    if(p->draws==p->drawCap) {
        int n=p->drawCap?2*p->drawCap:64;
        Batch *next=realloc(p->batches,n*sizeof(Batch));
        if(!next){p->invalid=YES;return;}
        p->batches=next;p->drawCap=n;
    }
    [p->held addObject:indices];
    p->batches[p->draws++]=(Batch){vb.buffer,indices,input->address-vb.gpu,input->length/20,
                                     offset,count,type,c->model.columns[3],p->kind,p->cull,p->winding};
    p->counts[p->kind]++;
}
// DXMT can use untracked resources. Delay the producer signal until the
// extra color write is complete. An unsupported pass signals as usual.
BOOL BLSignal(id<MTLRenderCommandEncoder> e,id<MTLFence> fence,MTLRenderStages stages) {
    LightPass *p=passFor(e);
    if(!p || !fence)return NO;
    NSUInteger n=p->signals.count;
    if(n>=32){p->invalid=YES;return NO;}
    p->stages[n]=stages;
    [p->signals addObject:fence];
    return YES;
}
static void forwardSignals(LightPass *p,id<MTLRenderCommandEncoder> e,BOOL relit) {
    for(NSUInteger i=0;i<p->signals.count;i++)
        [e updateFence:p->signals[i] afterStages:relit?MTLRenderStageFragment:p->stages[i]];
}
#if BL_VISTA
#include "../vista/Profile.inc"
#else
#define blRenderTimes(...) ((void)0)
#define blCompute(pass,step) [pass->command computeCommandEncoder]
#endif
static BOOL apply(LightPass *p);
#if BL_CAPTURE
static void verifyBypass(LightPass *p,BOOL after);
#endif
void BLEnd(id<MTLCommandEncoder> encoder) {
    LightPass *p=passFor(encoder);
    if(!p){[encoder endEncoding];return;}
    id<MTLRenderCommandEncoder> e=(id<MTLRenderCommandEncoder>)encoder;
    objc_setAssociatedObject(e,&passKey,nil,OBJC_ASSOCIATION_ASSIGN);
    BOOL eligible=p->mode>BLStock&&p->mode<=BLMaxMode&&!p->invalid&&p->counts[1]>=1&&p->rejected==0;
#if BL_VISTA
    if(!p->invalid&&!p->attempts&&!p->draws&&!p->rejected&&p->mode>BLStock&&p->mode<=BLMaxMode&&
       !auditBypass()&&p->cloud.seen==3u)eligible=continueFlight(p);
#endif
    if(eligible||auditBypass())p->finished=[p->color.device newFence];
    if(p->finished)[e updateFence:p->finished afterStages:MTLRenderStageFragment];
    else forwardSignals(p,e,NO);
    [e endEncoding];
#if BL_CAPTURE
    double start=0;
    BOOL timing=p->attempts!=0;
#if BL_VISTA
    timing|=p->gliding;
#endif
    if(timing && getenv("BEDROCK_LIGHT_TIMING"))start=CACurrentMediaTime();
#endif
#if BL_VISTA
    if(p->finished)blWatch(p);
#endif
#if BL_CAPTURE
    BOOL check=p->finished&&auditBypass();
    if(check)verifyBypass(p,NO);
#endif
    BOOL lit=p->finished&&eligible&&apply(p);
#if BL_VISTA
    if(p->timers)blCollect(p);
#endif
#if BL_CAPTURE
    if(start>0) {
        double ms=(CACurrentMediaTime()-start)*1e3;
        fprintf(stderr,"[Light] timing %.7f %d %d %d %.5f\n",start,p->mode,p->draws,lit,ms);
#if BL_VISTA
        fprintf(stderr,"[Vista] timing %.7f %u %u %u %u %u%s path %u %u %u %d %d %08x%08x\n",
                start,p->fieldActive,p->reliefFaces,p->rayTriangles,p->refit,p->reused,p->surfaceActive?" surface 1":"",p->routeKind,
                p->routeRadius,p->routeSequence,p->chunkX,p->chunkZ,p->routeStamp[0],p->routeStamp[1]);
#endif
    }
#endif
    if(!lit && p->finished && p->signals.count) {
        id<MTLBlitCommandEncoder> blit=[p->command blitCommandEncoder];
        [blit waitForFence:p->finished];
        for(id<MTLFence> fence in p->signals)[blit updateFence:fence];
        [blit endEncoding];
    }
#if BL_CAPTURE
    if(check)verifyBypass(p,YES);
#endif
    static _Thread_local int observed;
    static _Thread_local int empty;
#if BL_VISTA
    if(getenv("BEDROCK_LIGHT_TIMING")&&((p->attempts?observed:empty)%240)==0)
        fprintf(stderr,"[Glide] source %d %u %d %d %d\n",p->draws,p->cloud.seen,
                  vistaLens(&p->cloud),p->gliding,lit);
#endif
    int step=p->attempts?++observed:++empty;
    if((BL_TEST || getenv("BEDROCK_LIGHT_STATS")) && (step<=3 || (p->attempts && (step%120)==0)))
        fprintf(stderr,"[Light] World %lux%lu x%lu: resident %d attempts %d valid %d opaque %d leaves %d translucent %d rejected %d invalid %d mode %d lit %d missing %d %d %d %d\n",
            p->color.width,p->color.height,p->color.sampleCount,p->nRanges,p->attempts,p->draws,p->counts[1],p->counts[2],p->counts[3],p->rejected,p->invalid,p->mode,lit,p->missingTable,p->missingMesh,p->missingCamera,p->missingAtlas);
}
#include "Renderer.inc"
