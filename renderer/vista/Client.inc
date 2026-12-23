// Opt-in research extension. All GPU work stays on the original queue.
// No game process inspection, network input or writable gameplay depth.
#import "Vista.h"
#import "Format.h"
#import "Register.h"
#import "Faces.h"
#import "RaySlots.h"
#import "../horizon/Relief.h"
#import "../horizon/Basin.h"
#import <CommonCrypto/CommonDigest.h>
typedef struct {V4 eye,ahead,right,up;} VistaView;
typedef struct {
    VistaView now,previous;
    simd_int4 grid,detail;
    V4 sun,climate,sample,options;
    simd_uint4 counts;
    V4 transit;
} VistaFrame;
typedef struct {V4 origin;simd_uint4 bounds,format;} VistaSubmission;
typedef struct {uint32_t start,limit,level,compact;} VistaBand;
typedef MTLDrawIndexedPrimitivesIndirectArguments VistaDraw;
static_assert(sizeof(VistaFrame)==256 && sizeof(VistaDraw)==20,"GPU data format");

@interface VistaMemory:NSObject {
@public
    id<MTLBuffer> data;
    ReliefHeader info;
    NSUInteger faces,mask;
    unsigned remotePages,remoteFaces;
    float ground;
}
@end
@implementation VistaMemory
@end

@class VistaVolumes;
@interface VistaState:NSObject {
@public
    id<MTLComputePipelineState> gather,visibility,distant,continuity,indirect,response,evidence,batches;
    id<MTLBuffer> batchAudit, sunIndices;
    id<MTLRenderPipelineState> sunBlocks;
#if BL_CAPTURE
    id<MTLComputePipelineState> movement,approach;
    id<MTLBuffer> checkpoints[4];
    VistaView checkViews[4];
    unsigned checkNumbers[4],approachIndex,approachMode,approachGeneration;
    id<MTLBuffer> marks,movementBins;
    NSString* movementFolder;
    unsigned movementSequence,movementMode;
    V4 movementEye,movementAhead;
    BOOL measureOutput;
    unsigned scaleSequence;
    V4 scaleInfo;
    id<MTLBuffer> scaleMarks[2],scaleBins;
    NSString* scaleFolder;
#endif
    unsigned batchCount;
    id<MTLRenderPipelineState> land,relief,intersect;
    id<MTLBuffer> surface,intervals;
    VistaVolumes* volumes;
    unsigned calibratedWindow;
    NSMutableDictionary<NSNumber*,NSNumber*> *surfaceSlots;
    uint32_t surfaceWords;
    simd_int4 solidBox;
    BOOL drewSurface,coarseOnly;
    id<MTLComputePipelineState> groups,orderedGroups,sampleBlocks,resolve,boundary,markFaces;
    id<MTLTexture> confidence,marine,noOcclusion;
    id<MTLComputePipelineState> coast,column;
    uint32_t mapped;
    float fogHeight,fogTarget,fogTime;
    BOOL receivedHeight;
    id<MTLBuffer> shell,groupOrder,groupDraw,brushes,ballots,airColors,basin;
    id<MTLComputePipelineState> plantList;
    id<MTLRenderPipelineState> plants;
    id<MTLBuffer> plantCells,plantCards,plantDraw;
#if VISTA_TELESCOPE
    id<MTLBuffer> responseIDs,contrast;
#endif
    __weak id<MTLTexture> materialAtlas;
    __weak id<MTLBuffer> fieldShell;
    id<MTLComputePipelineState> checkField;
    id<MTLBuffer> fieldAudit;
    VistaFrame fieldFrame;
    uint64_t fieldTime;
    uint32_t fieldSequence,fieldGeneration,fieldRevision,fieldHits,fieldDraws;
    uint64_t statusAt;
    BOOL fieldReady,fieldAirborne,unchangedDraws;
    // Only the serial observation worker reads this arena. A fresh
    // request cannot begin until the preceding reader is finished.
    id<MTLBuffer> observationArena;
    ReliefHeader reliefInfo;
    NSUInteger faceOffset,layerOffset,nearOffset;
    id<MTLAccelerationStructure> acceleration;
    id<MTLBuffer> scratch,privateGeometry;
    NSUInteger builtVertices,rayVertices;
    id<MTLComputePipelineState> fillSlots;
    id<MTLBuffer> paged;
    NSMutableData* layout;
    BOOL compactTree,spatialOnly,fixedPhase,straight;
    id<MTLComputePipelineState> throughWater;
    id<MTLTexture> waterImage,subsurface;
    id<MTLBuffer> optical,opticalSpans;
    unsigned opticalCount;
    float phase;
    unsigned refits;
    BOOL refittable,perDraw;
    id<MTLBuffer> rayRecords;
    VistaView rayView;
    uint64_t rayTime;
    unsigned rayGeneration;
    __weak id<MTLTexture> rayAtlas;
    id<MTLTexture> dye;
    id<MTLDepthStencilState> reverse;
    id<MTLBuffer> table,source,order,draws,quads;
    id<MTLTexture> zero,neutralFlux,code,depth,farColor,irradiance[2];
    id<MTLTexture> horizon,bounce,receiver[2];
    id<MTLComputePipelineState> auditAge;
    unsigned historySequence,historyGeneration,historyLength;
    __weak id<MTLTexture> historyAtlas;
    BOOL everyRay,sourceOrder;
    NSMutableData* raySchedule;
    VistaFrame frame;
    V4 lightScale,airScale;
    VistaField map;
    VistaBand bands[5];
    V3 camera;
    VistaFlight flight;
    VistaCourse course;
    NSMutableDictionary<NSNumber*,NSMutableData*> *saved;
    NSMutableSet<NSNumber*> *changes;
    NSMutableDictionary<NSNumber*,NSData*> *faces;
    VistaMemory *pendingMemory;
    unsigned storedFaces,restoredFaces,remotePages,remoteFaces;
    uint8_t receipt[32];
    simd_int4 builtAt;
    BOOL dirtyFaces;
    dispatch_queue_t worker;
    uint64_t saveAt,observeAt;
    uint32_t updated,restored;
    BOOL recording;
    BOOL active,anchored,tracking,allowRays,automatic,relocalized;
    BOOL explore,established,rebase;
    unsigned resets;
    VistaMatch pending,lastFix;
    unsigned generation,fixGeneration,conflicts;
    uint32_t sequence,anchorSerial,heldPose;
    NSMutableData *submission;
    NSPointerArray *priorBuffers;
    Matrix stationaryView,stationaryProjection;
    uint64_t cueTime,lastFrame;
    NSString *folder,*storage;
    // Disconnected pieces of one opted-in, private client map. No
    // transform exists between pieces until the terrain establishes it.
    NSMutableArray<VistaState*> *areas;
    unsigned area,pendingArea,missed,switches;
    BOOL clearMap;
    unsigned linking,linked,linkedPages,linkSource;
    int linkShift[3];
    V3 linkEye;
}
@end
@implementation VistaState
@end
static int vistaOpen(NSString *path,const char* key,size_t min,size_t max) {
    if(!path || !path.isAbsolutePath)return -1;
    int root=open(path.fileSystemRepresentation,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    if(root<0)return -1;
    struct stat st;
    int fd=-1;
    if(fstat(root,&st)==0 && st.st_uid==getuid() && !(st.st_mode&077))
        fd=openat(root,key,O_RDONLY|O_NONBLOCK|O_NOFOLLOW|O_CLOEXEC);
    close(root);
    if(fd<0)return -1;
    if(fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_uid!=getuid()||(st.st_mode&077)||
        st.st_size<(off_t)min||st.st_size>(off_t)max){close(fd);return -1;}
    return fd;
}
static BOOL vistaRead(int fd,void *dst,size_t size){
    unsigned char *p=dst;
    while(size){
        ssize_t n=read(fd,p,size);
        if(n<=0)return NO;
        p+=n;size-=(size_t)n;
    }
    return YES;
}
#include "Observations.inc"
#include "Travel.inc"
static id<MTLBuffer> vistaTable(VistaState *v,id<MTLDevice> device){
    int fd=vistaOpen(v->folder,"vista.field",sizeof(VistaField),28u<<20);
    if(fd<0)return nil;
    VistaField h={0};
    BOOL ok=vistaRead(fd,&h,sizeof(h));
    if(!ok||h.magic!=VFieldMagic||h.version!=VFieldVersion||h.radius<4||h.radius>560||
        h.grid[2]<1||h.grid[3]<1||h.grid[2]>1217||h.grid[3]>1217||h.detail[2]!=80||h.detail[3]!=80||
        labs((long)h.grid[0])>1876100||labs((long)h.grid[1])>1876100||
        labs((long)h.detail[0])>1876100||labs((long)h.detail[1])>1876100){close(fd);return nil;}
    size_t slots=(size_t)h.grid[2]*h.grid[3];
    size_t bytes=vistaDetailOffset(slots)+80*80*1284;
    struct stat st;
    if(fstat(fd,&st)||(size_t)st.st_size!=bytes+sizeof(h)||h.columns>slots){close(fd);return nil;}
    id<MTLBuffer> output=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    ok=output&&vistaRead(fd,output.contents,bytes);
    close(fd);
    if(!ok)return nil;
    uint8_t digest[32];
    VistaField copy=h;
    memset(copy.checksum,0,sizeof(copy.checksum));
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    CC_SHA256_Update(&context,&copy,sizeof(copy));
    CC_SHA256_Update(&context,output.contents,(CC_LONG)bytes);
    CC_SHA256_Final(digest,&context);
    if(memcmp(h.checksum,digest,32))return nil;
    v->nearOffset=vistaDetailOffset(slots);
    v->map=h;
    return output;
}
static id<MTLComputePipelineState> vistaKernel(id<MTLDevice> dev,id<MTLLibrary> lib,NSString* name){
    id<MTLFunction> fn=[lib newFunctionWithName:name];
    if(!fn)return nil;
    NSError* error=nil;
    id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:fn error:&error];
    if(!p&&error)fprintf(stderr,"Vista compile: %.600s\n",error.localizedDescription.UTF8String);
    return p;
}
#include "Surface.inc"
#include "Relief.inc"
// Only the depth map needs these additional faces. The fixed survey is
// addressed by the current verified camera, never by screen coordinates.
enum { VSunPages = 9 * 9 };
typedef struct {
    V4 right, up;
    simd_int4 first;
    uint32_t solid[VSunPages], leaves[VSunPages];
} VistaSunGrid;

static void vistaMakeSunPipeline(VistaState* v, id<MTLDevice> dev, id<MTLLibrary> lib) {
    if (!v->volumes) return;
    MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:@"vistaSunBlock"];
    if (!desc.vertexFunction) return;
    desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    v->sunBlocks = [dev newRenderPipelineStateWithDescriptor:desc error:nil];
    // Top, +X and +Z. The vertex function flips these to face the sun.
    const uint16_t faces[] = {2,3,6, 6,3,7, 1,3,5, 5,3,7, 4,5,6, 6,5,7};
    v->sunIndices = [dev newBufferWithBytes:faces length:sizeof(faces) options:MTLResourceStorageModeShared];
}

static BOOL vistaSunGrid(VistaState* v, LightPass* p, Params s, VistaSunGrid* grid) {
    if (!p->cameraReady || !v->anchored || !v->relocalized || v->explore ||
        !v->volumes || !v->sunBlocks || !v->sunIndices || v->frame.sun.y <= .005f) return NO;
    V3 eye = v->frame.now.eye.xyz;
    if (!simd_all(simd_abs(eye) < (V3){30000000.f, 4096.f, 30000000.f})) return NO;
    grid->right = s.right;
    grid->up = s.up;
    grid->first = (simd_int4){(int)floorf(eye.x / 16.f) - 4, (int)floorf(eye.z / 16.f) - 4, 0, 0};
    for (int i = 0; i < p->draws; ++i) {
        Batch b = p->batches[i];
        if (b.surface != BLOpaque && b.surface != BLLeaves) continue;
        V3 origin = (eye + b.offset.xyz) / 16.f;
        // Reject unrelated transforms before converting to section indices.
        if (!simd_all(simd_abs(origin) < (V3){1875001.f, 256.f, 1875001.f})) continue;
        if (simd_any(simd_abs(origin - (V3){roundf(origin.x), roundf(origin.y), roundf(origin.z)}) > .01f)) continue;
        int x = (int)roundf(origin.x) - grid->first.x;
        int z = (int)roundf(origin.z) - grid->first.y;
        int y = (int)roundf(origin.y) + 4;
        if ((unsigned)x >= 9 || (unsigned)z >= 9 || (unsigned)y >= 24) continue;
        uint32_t* seen = b.surface == BLLeaves ? grid->leaves : grid->solid;
        seen[9*z+x] |= 1u << y;
    }
    return YES;
}

static void vistaCastSun(id<MTLRenderCommandEncoder> encoder, VistaState* v, LightPass* p, Params s) {
    VistaSunGrid grid = {0};
    if (!vistaSunGrid(v, p, s, &grid)) return;
    [encoder setRenderPipelineState:v->sunBlocks];
    [encoder setVertexBytes:&v->frame length:sizeof(v->frame) atIndex:0];
    [encoder setVertexBytes:&grid length:sizeof(grid) atIndex:1];
    [encoder setVertexBuffer:v->volumes->volume offset:0 atIndex:2];
    [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:18 indexType:MTLIndexTypeUInt16
                      indexBuffer:v->sunIndices indexBufferOffset:0 instanceCount:VSunPages*256];
}

static BOOL vistaField(VistaState* v,id<MTLDevice> dev,id<MTLLibrary> lib,NSUInteger w,NSUInteger h){
    v->table=vistaTable(v,dev);
    if(!v->table)return NO;
    NSUInteger slots=(NSUInteger)v->map.grid[2]*v->map.grid[3];
    uint32_t top=0;
    VistaDraw commands[5];
    const float edge[]={172,396,824,1808,0};
    for(unsigned i=0;i<5;i++){
        uint32_t span=2u*(uint32_t)ceilf(edge[i]/16.f)+5u;
        uint32_t cap=(uint32_t)(i==4?slots:MIN(slots,(NSUInteger)span*span));
        BOOL single=i==4&&v->map.radius>=160;
        if(single)cap*=3;
        v->bands[i]=(VistaBand){top,cap,i,(uint32_t)single};
        commands[i]=(VistaDraw){single?6u:18u*(256u>>(2*i)),0,0,0,0};
        top+=cap;
    }
    v->source=[dev newBufferWithBytes:commands length:sizeof(commands) options:MTLResourceStorageModeShared];
    v->draws=[dev newBufferWithLength:sizeof(commands) options:MTLResourceStorageModePrivate];
    v->order=[dev newBufferWithLength:top*4 options:MTLResourceStorageModePrivate];
    v->quads=[dev newBufferWithLength:256*18*4 options:MTLResourceStorageModeShared];
    if(!v->quads||!v->draws||!v->order||!v->source)return NO;
    uint32_t* buf=v->quads.contents;
    for(uint32_t j=0;j<768;j++){
        *buf++=4*j; *buf++=4*j+1; *buf++=4*j+2;
        *buf++=4*j+2; *buf++=4*j+1; *buf++=4*j+3;
    }
    MTLRenderPipelineDescriptor* d=[MTLRenderPipelineDescriptor new];
    d.vertexFunction=[lib newFunctionWithName:@"terrainFace"];
    d.fragmentFunction=[lib newFunctionWithName:@"recordLandscape"];
    if(!d.vertexFunction||!d.fragmentFunction)return NO;
    d.colorAttachments[0].pixelFormat=MTLPixelFormatR32Uint;
    d.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
    NSError* error=nil;
    v->land=[dev newRenderPipelineStateWithDescriptor:d error:&error];
    MTLDepthStencilDescriptor* depth=[MTLDepthStencilDescriptor new];
    depth.depthCompareFunction=MTLCompareFunctionGreater;depth.depthWriteEnabled=YES;
    v->reverse=[dev newDepthStencilStateWithDescriptor:depth];
    // A pre-ordering diagnostic build has the atomic implementation.
    // In that case only, its first pass emits the draw list directly.
    if([lib.functionNames containsObject:@"orderRelief"]){
        v->orderedGroups=vistaKernel(dev,lib,@"orderRelief");
        if(!v->orderedGroups)return NO;
    }
    if(v->map.columns && v->land)vistaRelief(v,dev,lib,d);
    if(!v->map.columns&&v->land){
        MTLTextureDescriptor* coverage=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                width:v->map.grid[2] height:v->map.grid[3] mipmapped:YES];
        coverage.storageMode=MTLStorageModePrivate;
        coverage.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
        v->confidence=[dev newTextureWithDescriptor:coverage];
        // Earlier diagnostic archives have only analytic fog.
        if([lib.functionNames containsObject:@"vistaMarine"]){
            MTLTextureDescriptor* fog=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                     width:(w+7)/8 height:(h+7)/8 mipmapped:YES];
            fog.storageMode=MTLStorageModePrivate;
            fog.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
            v->marine=[dev newTextureWithDescriptor:fog];
            v->coast=vistaKernel(dev,lib,@"vistaMarine");
            if(!v->marine||!v->coast)return NO;
        }
        v->boundary=vistaKernel(dev,lib,@"vistaBoundary");
        if(!v->confidence||!v->boundary||!vistaMemoryPipeline(v,dev,lib,d))return NO;
    }
    v->visibility=vistaKernel(dev,lib,@"visiblePages");
    v->distant=vistaKernel(dev,lib,@"vistaDistant");
    v->continuity=vistaKernel(dev,lib,@"vistaContinuity");
#if BL_CAPTURE
    if(getenv("BEDROCK_VISTA_TIMESTAMPS")){
        v->movement=vistaKernel(dev,lib,@"vistaMovement");
        v->measureOutput=getenv("BEDROCK_VISTA_OUTPUT_MOTION")!=NULL;
        v->approach=vistaKernel(dev,lib,@"vistaApproach");
    }
#endif
    v->evidence=vistaKernel(dev,lib,@"vistaEvidence");
    v->checkField=vistaKernel(dev,lib,@"vistaVerifyField");
    MTLTextureUsage usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;
    v->code=image(dev,MTLPixelFormatR32Uint,w,h,usage);
    v->depth=image(dev,MTLPixelFormatDepth32Float,w,h,usage);
    v->farColor=image(dev,MTLPixelFormatRGBA16Float,w,h,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
    return v->land&&v->visibility&&v->distant&&v->reverse&&v->code&&v->depth&&v->farColor;
}
static VistaState* vistaInit(id<MTLDevice> dev,NSUInteger w,NSUInteger h){
    VistaState* v=[VistaState new];
    v->dye=image(dev,MTLPixelFormatRGBA8Unorm,w,h,MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead);
    if(!v->dye)return nil;
    MTLTextureDescriptor* d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                width:1 height:1 mipmapped:NO];
    d.storageMode=MTLStorageModeShared;d.usage=MTLTextureUsageShaderRead;
    v->zero=[dev newTextureWithDescriptor:d];
    if(!v->zero)return nil;
    uint64_t zero=0;
    [v->zero replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:&zero bytesPerRow:8];
    // A replay without live wave data must bind a valid volume with
    // unit irradiance (zero redistribution), never an unbound texture.
    d.textureType=MTLTextureType3D;d.pixelFormat=MTLPixelFormatR16Float;
    v->neutralFlux=[dev newTextureWithDescriptor:d];
    if(!v->neutralFlux)return nil;
    __fp16 one=1.f;
    [v->neutralFlux replaceRegion:MTLRegionMake3D(0,0,0,1,1,1) mipmapLevel:0 slice:0
                      withBytes:&one bytesPerRow:2 bytesPerImage:2];
    v->subsurface=v->horizon=v->bounce=v->zero;
    v->lightScale=(V4){1.f,1.35f,1.53f,1.14f};
    v->airScale=(V4){.000305f,.34f,0.f,1.f};
    const char *root=getenv("BEDROCK_VISTA");
    if(!root||root[0]!='/')return v;
    v->storage=v->folder=[NSString stringWithUTF8String:root];
    int control=vistaOpen(v->folder,"enabled",1,1);
    if(control<0)return v;
    char option=0;
    BOOL enabled=vistaRead(control,&option,1);
    close(control);
    if(!enabled||!(option=='1'||option=='2'))return v;
    v->allowRays=option=='2'&&dev.supportsRaytracing;
    v->refittable=getenv("BEDROCK_VISTA_REBUILD")==NULL;
    MTLCompileOptions* options=[MTLCompileOptions new];
    options.preprocessorMacros=@{@"HZ_RAYS":@(v->allowRays),@"HZ_CLIENT":@1,@"HZ_MID_SPAN":@(VMidSpan)};
    NSError* error=nil;
    id<MTLLibrary> lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:VistaShader] options:options error:&error];
    if(!lib){
        if(error)fprintf(stderr,"Vista shader rejected: %.1200s\n",error.localizedDescription.UTF8String);
        return v;
    }
    v->column=vistaKernel(dev,lib,@"vistaColumn");
    v->gather=vistaKernel(dev,lib,@"vistaTriangles");
    if(dev.argumentBuffersSupport==MTLArgumentBuffersTier2&&!getenv("BEDROCK_VISTA_SERIAL"))
        v->batches=vistaKernel(dev,lib,@"vistaBatches");
    v->response=vistaKernel(dev,lib,@"vistaResponse");
    if(!v->gather||!v->response||!v->column)return v;
    if(v->allowRays){
        v->indirect=vistaKernel(dev,lib,@"vistaIndirect");
        if([lib.functionNames containsObject:@"vistaThroughWater"])
            v->throughWater=vistaKernel(dev,lib,@"vistaThroughWater");
        if([lib.functionNames containsObject:@"vistaFillSlots"])
            v->fillSlots=vistaKernel(dev,lib,@"vistaFillSlots");
        MTLTextureUsage usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
        for(int i=0;i<2;i++){
            v->irradiance[i]=image(dev,MTLPixelFormatRGBA16Float,(w+1)/2,(h+1)/2,usage);
            v->receiver[i]=image(dev,MTLPixelFormatR32Uint,(w+1)/2,(h+1)/2,usage);
        }
        if(getenv("BEDROCK_LIGHT_AUDIT"))v->auditAge=vistaKernel(dev,lib,@"vistaAge");
        v->allowRays=v->indirect&&v->irradiance[0]&&v->irradiance[1]&&v->receiver[0]&&v->receiver[1];
    }
    if(!vistaField(v,dev,lib,w,h))v->table=nil;
    if(v->table){
        vistaRestore(v);
        int marker=vistaOpen(v->folder,v->map.columns?"auto":"explore",32,32);
        if(marker>=0){
            uint8_t sum[32];
            BOOL confirmed=vistaRead(marker,sum,32) && !memcmp(sum,v->map.checksum,32);
            struct stat st;
            BOOL prior=lstat([v->folder stringByAppendingPathComponent:@"observations.dat"].fileSystemRepresentation,&st)==0;
            v->explore=confirmed&&!v->map.columns&&(!prior||v->restored);
            if(v->explore){
                vistaRestoreFaces(v);
                vistaAreas(v);
            }
            v->established=v->restored>0;
            v->automatic=v->explore||(confirmed&&v->shell);
            close(marker);
        }
        vistaLoadSurface(v,dev,lib);
        vistaMakeSunPipeline(v,dev,lib);
    }
    v->active=YES;
    return v;
}

// A long interval can also be a stalled display or a diagnostic
// capture. Allow continuation only with an exact match to the prior
// draw list and camera. Retain no buffers, texture data or addresses.
typedef struct {
    uint64_t first,start,vertexCount,indexCount;
    V4 offset;
    uint32_t kind,type,cull,winding;
} VistaDrawIdentity;
// At a chunk boundary the client may sort the same draw ranges in
// an entirely different order. Corroborate a large step by matching
// those ranges one-to-one before replacing the previous weak handles.
// No saved entry owns a vertex or index buffer.
static unsigned vistaPatchBin(V4 offset,V3 eye,uint64_t start,uint64_t first){
    V3 p=(offset.xyz+eye)*.0625f;
    if(!isfinite(simd_length_squared(p))||simd_reduce_max(simd_abs(p))>1.e7f)return 0;
    uint32_t x=(uint32_t)(int)roundf(p.x),z=(uint32_t)(int)roundf(p.z);
    return (x*73u+z*149u+(unsigned)(start>>2)+(unsigned)(first>>4))&1023u;
}
static BOOL vistaReordered(VistaState* v,LightPass* p,V3 motion){
    unsigned size=(unsigned)(v->submission.length/sizeof(VistaDrawIdentity));
    if(size<8||size>MaxDraws||v->priorBuffers.count!=2u*size)return NO;
    const VistaDrawIdentity* previous=v->submission.bytes;
    uint16_t buckets[1024]={0},next[MaxDraws];
    for(unsigned i=0;i<size;i++){
        VistaDrawIdentity b=previous[i];
        unsigned bin=vistaPatchBin(b.offset,v->camera,b.start,b.first);
        next[i]=buckets[bin];
        buckets[bin]=(uint16_t)(i+1);
    }
    V3 low=INFINITY,high=-INFINITY;
    unsigned common=0,budget=8u*size;
    for(int i=0;i<p->draws;i++){
        Batch b=p->batches[i];
        if(!b.vertices||!b.indices||b.surface==3)continue;
        unsigned k=vistaPatchBin(b.offset,v->camera+motion,b.indexOffset,b.vertexOffset);
        uint16_t* slot=buckets+k;
        while(*slot){
            if(!budget--)return NO;
            unsigned j=*slot-1u;
            VistaDrawIdentity prior=previous[j];
            if(b.vertexOffset==prior.first&&b.indexOffset==prior.start&&b.count==prior.indexCount&&
               b.vertexCount==prior.vertexCount&&b.type==prior.type&&b.cull==prior.cull&&
               b.winding==prior.winding&&b.surface==prior.kind&&
               simd_length(prior.offset.xyz-b.offset.xyz-motion)<.005f&&
               (__bridge id)[v->priorBuffers pointerAtIndex:2u*j]==b.vertices&&
               (__bridge id)[v->priorBuffers pointerAtIndex:2u*j+1u]==b.indices){
                *slot=next[j];
                low=simd_min(low,b.offset.xyz);high=simd_max(high,b.offset.xyz);
                if(++common>=8&&simd_length(high.xz-low.xz)>32.f)return YES;
                break;
            }
            slot=next+j;
        }
    }
    return NO;
}
static BOOL vistaStationary(VistaState* v,LightPass* p,V3 motion,BOOL checkOrder,BOOL* linked) {
    *linked=NO;
    if(!v->automatic||p->draws<32||p->draws>MaxDraws){
        v->submission=nil;v->priorBuffers=nil;return NO;
    }
    if(checkOrder)*linked=vistaReordered(v,p,motion);
    NSUInteger size=(NSUInteger)p->draws*sizeof(VistaDrawIdentity);
    if(!v->submission)v->submission=[NSMutableData data];
    if(!v->priorBuffers)v->priorBuffers=[NSPointerArray weakObjectsPointerArray];
    if(v->priorBuffers.count!=2u*(unsigned)p->draws)v->priorBuffers.count=2u*(unsigned)p->draws;
    BOOL same=v->submission.length==size&&!memcmp(&v->stationaryView,&p->view,sizeof(Matrix))&&
              !memcmp(&v->stationaryProjection,&p->projection,sizeof(Matrix));
    NSUInteger count=v->submission.length/sizeof(VistaDrawIdentity);
    unsigned common=0;
    V3 low=INFINITY,high=-INFINITY;
    v->submission.length=size;
    VistaDrawIdentity* list=v->submission.mutableBytes;
    if(!list)return NO;
    v->stationaryView=p->view;v->stationaryProjection=p->projection;
    for(int i=0;i<p->draws;i++){
        Batch b=p->batches[i];
        VistaDrawIdentity draw={b.vertexOffset,b.indexOffset,b.vertexCount,b.count,b.offset,
                b.surface,(uint32_t)b.type,(uint32_t)b.cull,(uint32_t)b.winding};
        if(same&&memcmp(list+i,&draw,sizeof(draw)))same=NO;
        // Require matching buffer ranges translated by the camera.
        BOOL sharedPatch=i<(int)count&&b.vertices&&b.indices&&b.surface!=3;
        if(sharedPatch){
            VistaDrawIdentity last=list[i];
            V3 delta=last.offset.xyz-draw.offset.xyz;
            last.offset=draw.offset;
            sharedPatch=!memcmp(&last,&draw,sizeof(draw))&&simd_length(delta-motion)<.005f;
        }
        for(int j=0;j<2;j++){
            NSUInteger slot=2u*(NSUInteger)i+j;
            id<MTLBuffer> current=j?b.indices:b.vertices;
            id prior=(__bridge id)[v->priorBuffers pointerAtIndex:slot];
            if(!prior||current!=prior){
                same=sharedPatch=NO;
                [v->priorBuffers replacePointerAtIndex:slot withPointer:(__bridge void*)current];
            }
        }
        list[i]=draw;
        if(sharedPatch){
            common++;
            low=simd_min(low,b.offset.xyz);high=simd_max(high,b.offset.xyz);
        }
    }
    *linked=*linked||(common>=8&&simd_length(high.xz-low.xz)>32.f);
    return same;
}
// Section origins give camera coordinates modulo 16. After a long
// frame the shortest displacement can therefore point backwards. Use
// an unchanged batch only to propose a displacement. Recheck it against
// eight distinct ranges spread over the world before trusting it.
static BOOL vistaFlightStep(VistaState* v,LightPass* p,V3 wrapped,float reach,V3* step){
    unsigned size=(unsigned)(v->submission.length/sizeof(VistaDrawIdentity));
    if(size<8||size>MaxDraws||v->priorBuffers.count!=2u*size)return NO;
    const VistaDrawIdentity* old=v->submission.bytes;
    unsigned budget=8192,tests=0;
    V3 tried[4];
    for(int i=0;i<p->draws;i++){
        Batch b=p->batches[i];
        if(!b.vertices||!b.indices||b.surface==3)continue;
        for(unsigned j=0;j<size;j++){
            if(!budget--)return NO;
            if(old[j].first!=b.vertexOffset||old[j].start!=b.indexOffset||
               old[j].indexCount!=b.count||old[j].vertexCount!=b.vertexCount||
               old[j].kind!=b.surface)continue;
            V3 delta=old[j].offset.xyz-b.offset.xyz;
            if(!isfinite(simd_length(delta))||simd_length(delta)>reach)continue;
            V3 candidate=wrapped;
            for(int axis=0;axis<3;axis++)candidate[axis]+=16.f*roundf((delta[axis]-wrapped[axis])/16.f);
            if(simd_length(delta-candidate)>.005f)continue;
            BOOL seen=NO;
            for(unsigned k=0;k<tests;k++)seen|=simd_all(candidate==tried[k]);
            if(seen)continue;
            if(vistaReordered(v,p,candidate)){*step=candidate;return YES;}
            tried[tests++]=candidate;
            if(tests==4)return NO;
        }
    }
    return NO;
}
// A surveyed test world can recover the integral translation from
// geometry. Explicit cues remain available for controlled measurements.
// A fix from a previous discontinuity must not move the current camera.
static BOOL vistaCamera(VistaState *v,LightPass *p,Params s){
    uint64_t now=p->gliding?p->glideTime:clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    V3 origin=p->gliding?p->terrainOrigin:p->batches[0].offset.xyz;
    V3 eye=-origin;
    uint64_t elapsed=now-v->lastFrame;
    V3 motion=eye-v->camera;
    for(int i=0;i<3;i++)motion[i]-=16.f*roundf(motion[i]/16.f);
    BOOL linked=NO;
    BOOL priorLock=v->anchored&&v->relocalized&&!v->explore;
    BOOL checkOrder=priorLock&&(elapsed>=340000000ull||simd_length(motion)>.90f||v->conflicts);
    float reachAfterHitch=fminf(32.f,72.f*(float)(elapsed*1.e-9));
    BOOL recovered=priorLock&&v->tracking&&elapsed<750000000ull&&reachAfterHitch>=7.f&&
                   p->draws>=32&&p->draws<=MaxDraws&&vistaFlightStep(v,p,motion,reachAfterHitch,&motion);
    BOOL skyMatches=priorLock&&v->tracking&&!v->conflicts&&!v->anchorSerial&&v->automatic&&
                    !p->gliding&&!memcmp(&p->view,&p->cloud.rotation,sizeof(Matrix))&&
                    !memcmp(&p->projection,&p->cloud.projection,sizeof(Matrix));
    V3 proposed;
    BOOL course=!recovered&&skyMatches&&p->draws>0&&
        vistaCourseStep(v->course,motion,elapsed*1.e-9f,&proposed)&&
        vistaLanding(&v->flight,&p->cloud,v->camera,proposed,v->lastFrame,now,v->generation,1);
    if(course)motion=proposed;
    BOOL identical=vistaStationary(v,p,motion,checkOrder&&!recovered,&linked);
    linked|=recovered;
    v->unchangedDraws=identical&&priorLock&&linked&&!v->conflicts;
    int release=0;
    // A hitch during flight need not be a camera cut. The same patches
    // must independently agree on the translation across the gap.
    BOOL moving=v->tracking&&v->anchored&&v->relocalized&&!v->explore&&linked&&
                elapsed<750000000ull&&(recovered||simd_length(motion)<7.f);
    // A pause over open water may leave no land to acquire again.
    // Beyond the short hold require every draw, both camera matrices,
    // all live buffer identities and independently spread patches.
    BOOL paused=priorLock&&linked&&!v->conflicts;
    BOOL held=v->tracking&&v->anchored&&identical&&elapsed>=340000000ull&&
              (elapsed<=3000000000ull||paused);
    BOOL tracking=moving||held||course||(v->tracking&&elapsed<340000000ull);
    if(tracking) {
        if(recovered||course)eye=v->camera+motion;
        else for(int i=0;i<3;i++)eye[i]+=16.f*roundf((v->camera[i]-eye[i])/16.f);
        float reach=fminf(4.f,fmaxf(.97f,38.f*(float)(elapsed*1.e-9)));
        if(!moving&&!course&&simd_length(eye-v->camera)>reach){
            // A sky-only step was already checked by continueFlight.
            // For sparse terrain require this frame's actual sky,
            // plus the same pose and projection as the live scene.
            BOOL landing=p->gliding||(skyMatches&&
                 vistaLanding(&v->flight,&p->cloud,v->camera,motion,v->lastFrame,now,v->generation,0));
            if(!landing)tracking=NO;
            else if(simd_length(motion)>=4.f)recovered=YES;
        }
    }
    if(!tracking) {
        release=elapsed>=340000000ull?1:2;
        for(int i=0;i<3;i++)eye[i]-=16.f*roundf(eye[i]/16.f);
        v->generation++;v->relocalized=NO;v->anchored=NO;v->conflicts=0;
        v->observeAt=0;v->missed=0;
    }
    if(tracking&&!p->gliding&&v->automatic){
        VistaMatch fix={0};
        @synchronized(v){
            // The serial worker may still own a reference to its area.
            // Switch only after it has published all its changes.
            if(!v->recording){
                if(v->fixGeneration==v->generation){
                    fix=v->pending;
                    if(v->areas){
                        if(fix.valid&&v->pendingArea!=v->area){
                            vistaSelectArea(v,v->pendingArea);
                            tracking=NO;
                        }
                        if(fix.valid||v->anchored)v->missed=0;
                        else if(fix.land>=64&&++v->missed>=4){
                            for(unsigned i=0;i<v->areas.count;i++){
                                if(i!=v->area&&!v->areas[i]->saved.count){
                                    vistaSelectArea(v,i);
                                    v->established=NO;
                                    tracking=NO;
                                    break;
                                }
                            }
                        }
                    }
                }
                v->pending=(VistaMatch){0};
            }
        }
        if(fix.valid){
            v->lastFix=fix;
            if(!v->anchored||fix.shift[0]||fix.shift[1]||fix.shift[2]){
                for(int i=0;i<3;i++)eye[i]+=fix.shift[i];
                tracking=NO;
            }
            v->relocalized=YES;v->anchored=YES;v->conflicts=0;
        }else if(v->anchored && (v->explore?(fix.overlap>=64&&fix.agreed*3<fix.overlap):
                 vistaSurveyConflict(fix))){
            // Outside the preserved square the client can generate a
            // different coast. A continuing set of real terrain draws
            // and a corroborated water level outweigh the old survey.
            // Never acquire a position this way or fuse the disagreement.
            BOOL shore=!v->explore&&v->relocalized&&linked&&fix.waterAgreement>=48&&
                (abs((int)floorf(eye.x/16.f)-v->map.detail[0]-40)>26||
                 abs((int)floorf(eye.z/16.f)-v->map.detail[1]-40)>26);
            // At a low viewing angle the visible floor can dominate
            // every top-down patch. Accept an independently measured
            // floor only while these same draws still prove motion.
            BOOL below=moving&&fix.underlay>=96;
            if(getenv("BEDROCK_LIGHT_TIMING"))
                fprintf(stderr,"[Vista] dispute %u chunk %d %d linked %d moving %d water %u layers %u continue %d\n",
                        v->sequence+1,(int)floorf(eye.x/16.f),(int)floorf(eye.z/16.f),linked,moving,
                        fix.waterAgreement,fix.underlay,shore||below);
            if(shore||below)v->conflicts=0;
            else if(++v->conflicts>=2){
                release=3;
                v->relocalized=NO;v->anchored=NO;v->observeAt=0;v->generation++;
            }
        }
    }
    if(now>=v->cueTime){
        v->cueTime=now+125000000ull;
        int exact=vistaOpen(v->folder,"per-draw",1,1);
        v->perDraw=exact>=0;
        if(exact>=0)close(exact);
        int full=vistaOpen(v->folder,"all-rays",1,1);
        v->everyRay=full>=0;
        if(full>=0)close(full);
        int rawOrder=vistaOpen(v->folder,"source-order",1,1);
        if(v->sourceOrder!=(rawOrder>=0))v->refits=240;
        v->sourceOrder=rawOrder>=0;
        if(rawOrder>=0)close(rawOrder);
        int compact=vistaOpen(v->folder,"compact-tree",1,1);
        if(v->compactTree!=(compact>=0))v->refits=240;
        v->compactTree=compact>=0;
        if(compact>=0)close(compact);
        int limit=vistaOpen(v->folder,"spatial-only",1,1);
        v->spatialOnly=limit>=0;
        if(limit>=0)close(limit);
        int straight=vistaOpen(v->folder,"straight",1,1);
        v->straight=straight>=0;
        if(straight>=0)close(straight);
        v->fixedPhase=NO;
        int event=vistaOpen(v->folder,"eclipse",4,4);
        if(event>=0){
            char raw[5]={0};
            if(read(event,raw,4)==4&&strspn(raw,"0123456789")==4&&atoi(raw)<=6000){
                v->phase=(atoi(raw)-3000)*.001f;
                v->fixedPhase=YES;
            }
            close(event);
        }
        if(v->surface){
            int mode=vistaOpen(v->folder,"horizon",1,1);
            char choice=0;
            BOOL levels=mode>=0&&vistaRead(mode,&choice,1)&&choice=='0';
            if(mode>=0)close(mode);
            if(levels!=v->coarseOnly){v->coarseOnly=levels;tracking=NO;}
        }
        int style=vistaOpen(v->folder,"lighting",10,191);
        if(style>=0){
            char line[192]={0};
            ssize_t bytes=read(style,line,sizeof(line)-1);
            close(style);
            float key,ambient,canopy,exposure,haze,clouds,rain,water;
            if(bytes>0&&sscanf(line,"%f %f %f %f %f %f %f %f",&key,&ambient,&canopy,&exposure,
                &haze,&clouds,&rain,&water)==8 &&
                key>=0&&key<=3&&ambient>=.2f&&ambient<=4&&canopy>=.25f&&canopy<=4&&
                exposure>=.2f&&exposure<=3&&haze>=0&&haze<=.01f&&clouds>=0&&clouds<=1&&
                rain>=0&&rain<=1&&water>=.25f&&water<=2){
                v->lightScale=(V4){key,ambient,canopy,exposure};
                v->airScale=(V4){haze,clouds,rain,water};
            }
        }
        int fd=vistaOpen(v->folder,"anchor",7,127);
        if(fd>=0){
            char buf[128]={0};ssize_t n=read(fd,buf,sizeof(buf)-1);close(fd);
            unsigned serial=0;float x,y,z;
            if(n>0&&sscanf(buf,"%u%f%f%f",&serial,&x,&y,&z)==4&&serial&&serial!=v->anchorSerial&&
               fabsf(x)<1000000&&fabsf(z)<1000000&&y>-1024&&y<1024){
                V3 target={x,y,z},aligned=-origin;
                for(int i=0;i<3;i++)aligned[i]+=16.f*roundf((target[i]-aligned[i])/16.f);
                if(simd_length(target-aligned)<.18f) {
                    eye=aligned;v->anchored=YES;v->anchorSerial=serial;tracking=NO;
                    v->relocalized=NO;v->generation++;v->observeAt=0;v->conflicts=0;
                }
            }
        }
    }
    int bad=0;
    for(int i=0;i<p->draws;i++) {
        V3 shift=p->batches[i].offset.xyz+eye;
        float err=0;
        for(int j=0;j<3;j++)err+=fabsf(shift[j]-16.f*roundf(shift[j]/16.f));
        if(err>.045f)bad++;
    }
    if(bad>MAX(2,p->draws/5)){
        release=4;
        v->anchored=NO;v->relocalized=NO;v->generation++;
    }else if(v->explore&&!v->established&&p->draws>=32){
        // Define a map-local origin exactly once. Global coordinates are
        // unknowable from the draw offsets alone. Reopening a map always
        // requires a geometric match to recorded surfaces.
        for(int i=0;i<3;i++)eye[i]-=16.f*floorf(eye[i]/16.f);
        eye.y+=96.f;
        v->established=YES;v->anchored=YES;v->generation++;v->observeAt=0;tracking=NO;
    }
    if(v->explore&&v->anchored){
        int x=(int)floorf(eye.x/16.f),z=(int)floorf(eye.z/16.f);
        if(abs(x-v->map.detail[0]-40)>=16||abs(z-v->map.detail[1]-40)>=16){
            v->map.detail[0]=x-40;v->map.detail[1]=z-40;
            v->rebase=YES;v->resets++;v->observeAt=0;
        }
    }
    if(priorLock&&!v->anchored&&getenv("BEDROCK_LIGHT_TIMING"))
        fprintf(stderr,"[Vista] release %u reason %d span %.2f movement %.3f linked %d bad %d\n",
                v->sequence+1,release,elapsed*1.e-6,simd_length(motion),linked,bad);
    if(p->gliding&&!v->anchored)return NO;
    if(!p->gliding&&v->automatic&&v->relocalized&&v->anchored&&!v->explore&&!v->anchorSerial&&
       !memcmp(&p->view,&p->cloud.rotation,sizeof(Matrix))&&
       !memcmp(&p->projection,&p->cloud.projection,sizeof(Matrix))){
        int acquired=vistaWind(&v->flight,&p->cloud,eye,now,v->generation,v->camera,v->lastFrame);
        if(getenv("BEDROCK_LIGHT_TIMING")&&v->sequence%240u==0u)
            fprintf(stderr,"[Glide] calibration %d %u %.5f\n",acquired,v->flight.measurements,v->flight.rate);
    }
    if(tracking&&priorLock&&v->anchored&&!v->conflicts)
        vistaCourseUpdate(&v->course,eye-v->camera,elapsed*1.e-9f);
    else v->course=(VistaCourse){0};
    v->camera=eye;v->lastFrame=now;v->tracking=YES;
    Matrix view=simd_transpose(p->view);
    VistaView current={simd_make_float4(eye,s.frame.z),
        simd_make_float4(-view.columns[2].xyz,1.f/p->projection.columns[1].y),
        simd_make_float4(view.columns[0].xyz,1.f/p->projection.columns[0].x),
        simd_make_float4(view.columns[1].xyz,v->lightScale.w)};
    VistaFrame* f=&v->frame;
    // A still camera can retain its position after a gap. Discard
    // temporal radiance either way. Clouds and edits may have moved.
    if(held&&tracking&&v->anchored)v->heldPose++;
    V4 star=s.sun;
    star.w=.048f;
    if(p->mode==BLAurora||s.sun.w<.12f)star.y=-.21f;
    V4 climate=(V4){p->mode==BLStorm?1.f:v->airScale.z,v->airScale.x,v->airScale.y,p->mode==BLEvening?1.f:0.f};
    // Keeping a map fix is independent of reusing illumination. A
    // switch to a different sky must not bring the previous glow
    // along, even if every visible receiver is still in the same place.
    if(held||((recovered||course)&&simd_length(motion)>=4.f)||elapsed>=340000000ull||!v->sequence||simd_distance_squared(f->sun,star)>.001f||
       simd_distance_squared(f->climate,climate)>.0001f)tracking=NO;
    f->previous=tracking?f->now:current;
    f->now=current;f->sun=star;f->climate=climate;
    f->sample=(V4){0,0,1.f/(float)p->color.width,1.f/(float)p->color.height};
    f->options=(V4){(float)v->map.radius,1.f,86.f,tracking?1.f:0.f};
    f->counts=(simd_uint4){++v->sequence,1,v->explore?16u:0u,0};
    memcpy(&f->grid,v->map.grid,sizeof(f->grid));
    memcpy(&f->detail,v->map.detail,sizeof(f->detail));
    return YES;
}
#include "StaticField.inc"
static BOOL vistaRaster(VistaState* v,LightPass* p,VistaFrame frame,BOOL hasRemote,
                        id<MTLTexture> foreground){
    if(v->shell&&!vistaMaterials(v,p))return NO;
    NSUInteger count=(NSUInteger)frame.grid.z*frame.grid.w;
    id<MTLBlitCommandEncoder> init=[p->command blitCommandEncoder];
    if(!init)return NO;
    BOOL exact=(frame.counts.z&256u)!=0;
    BOOL groundPlants=exact&&v->plants&&p->draws&&!p->gliding&&p->atlas.width>1;
    if(groundPlants){
        frame.counts.z|=8192u;
        [init fillBuffer:v->plantDraw range:NSMakeRange(4,4) value:0];
    }
    if(exact)[init fillBuffer:v->intervals range:NSMakeRange(0,v->intervals.length) value:255];
    else [init copyFromBuffer:v->source sourceOffset:0 toBuffer:v->draws destinationOffset:0 size:v->source.length];
    [init endEncoding];
    id<MTLComputeCommandEncoder> compute=blCompute(p,TCull);
    if(!compute)return NO;
    BOOL updateClimate=v->confidence&&v->mapped!=v->updated;
    if(updateClimate){
        [compute setComputePipelineState:v->boundary];
        [compute setBytes:&frame length:sizeof(frame) atIndex:0];
        [compute setBuffer:v->table offset:0 atIndex:1];
        [compute setTexture:v->confidence atIndex:0];
        [compute dispatchThreads:MTLSizeMake(frame.grid.z,frame.grid.w,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
    }
    if(v->explore&&v->shell){
        [compute setComputePipelineState:v->markFaces];
        [compute setBuffer:v->shell offset:v->layerOffset atIndex:0];
        [compute setBuffer:v->table offset:v->nearOffset atIndex:1];
        [compute dispatchThreads:MTLSizeMake(6400,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [compute setComputePipelineState:v->visibility];
    [compute setBytes:&frame length:sizeof(frame) atIndex:0];
    // The projected limits and the tracer must see the same page bounds.
    [compute setBuffer:exact?v->surface:v->table offset:0 atIndex:1];
    [compute setBuffer:v->table offset:v->nearOffset atIndex:2];
    [compute setBuffer:exact?v->intervals:v->order offset:0 atIndex:3];
    [compute setBuffer:v->draws offset:0 atIndex:4];
    [compute setBytes:v->bands length:sizeof(v->bands) atIndex:5];
    [compute setBuffer:hasRemote?v->shell:v->table offset:hasRemote?v->layerOffset+6400:0 atIndex:6];
    [compute dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    if(v->shell){
        [compute setComputePipelineState:v->groups];
        [compute setBuffer:v->shell offset:sizeof(ReliefHeader) atIndex:1];
        [compute setBytes:v->reliefInfo.region length:16 atIndex:2];
        [compute setBuffer:v->groupOrder offset:0 atIndex:3];
        [compute setBuffer:v->groupDraw offset:0 atIndex:4];
        [compute setBuffer:v->table offset:v->nearOffset atIndex:5];
        [compute dispatchThreads:MTLSizeMake(v->reliefInfo.groups,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        if(v->orderedGroups){
            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [compute setComputePipelineState:v->orderedGroups];
            [compute setBytes:&v->reliefInfo.groups length:sizeof(uint32_t) atIndex:0];
            [compute dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
    }
    if(groundPlants){
        [compute setComputePipelineState:v->plantList];
        [compute setBytes:&frame length:sizeof(frame) atIndex:0];
        [compute setBuffer:v->volumes->volume offset:0 atIndex:1];
        [compute setBuffer:v->plantCells offset:0 atIndex:2];
        [compute setBuffer:v->plantCards offset:0 atIndex:3];
        [compute setBuffer:v->plantDraw offset:0 atIndex:4];
        [compute setBuffer:v->table offset:v->nearOffset atIndex:5];
        [compute setBuffer:v->surface offset:0 atIndex:6];
        [compute dispatchThreads:MTLSizeMake(VPlantSpan,VPlantSpan,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
    }
    [compute endEncoding];
    if(updateClimate){
        id<MTLBlitCommandEncoder> filter=[p->command blitCommandEncoder];
        if(!filter)return NO;
        [filter generateMipmapsForTexture:v->confidence];
        [filter endEncoding];
        v->mapped=v->updated;
    }
    MTLRenderPassDescriptor* rp=[MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture=v->code;
    rp.colorAttachments[0].loadAction=MTLLoadActionClear;
    rp.colorAttachments[0].storeAction=MTLStoreActionStore;
    rp.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,0);
    rp.depthAttachment.texture=v->depth;
    rp.depthAttachment.loadAction=MTLLoadActionClear;
    rp.depthAttachment.storeAction=MTLStoreActionStore;
    rp.depthAttachment.clearDepth=0;
    blRenderTimes(p,rp,TLandscape);
    id<MTLRenderCommandEncoder> enc=[p->command renderCommandEncoderWithDescriptor:rp];
    if(!enc)return NO;
    [enc setRenderPipelineState:v->land];
    [enc setDepthStencilState:v->reverse];
    [enc setVertexBytes:&frame length:sizeof(frame) atIndex:0];
    if(v->shell){
        [enc setRenderPipelineState:v->relief];
        [enc setVertexBuffer:v->shell offset:sizeof(ReliefHeader) atIndex:1];
        [enc setVertexBytes:v->reliefInfo.region length:16 atIndex:2];
        [enc setVertexBuffer:v->groupOrder offset:0 atIndex:3];
        [enc setVertexBuffer:v->shell offset:v->faceOffset atIndex:4];
#if VISTA_TELESCOPE
        if(v->contrast){
            [enc setFragmentBuffer:v->responseIDs offset:0 atIndex:0];
            [enc setFragmentBuffer:v->contrast offset:0 atIndex:1];
        }
#endif
        if(!v->explore){
            [enc setFragmentBuffer:p->gliding?v->airColors:v->brushes offset:0 atIndex:0];
            [enc setFragmentBuffer:v->airColors offset:0 atIndex:1];
            [enc setFragmentBuffer:v->volumes?v->volumes->volume:v->table offset:0 atIndex:2];
            [enc setFragmentBytes:&frame length:sizeof(frame) atIndex:3];
            [enc setFragmentTexture:p->atlas atIndex:0];
        }
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
            indexBuffer:v->quads indexBufferOffset:0 indirectBuffer:v->groupDraw indirectBufferOffset:0];
        [enc setRenderPipelineState:v->land];
    }
    if(exact){
        [enc setRenderPipelineState:v->intersect];
        [enc setFragmentBytes:&frame length:sizeof(frame) atIndex:0];
        [enc setFragmentBuffer:v->surface offset:0 atIndex:1];
        [enc setFragmentBuffer:v->table offset:v->nearOffset atIndex:2];
        [enc setFragmentBuffer:v->intervals offset:0 atIndex:3];
        simd_float2 z=foreground?(simd_float2){p->projection.columns[3].z,p->projection.columns[2].z}:(simd_float2){0,0};
        [enc setFragmentBytes:&z length:sizeof(z) atIndex:5];
        [enc setFragmentTexture:foreground?:v->zero atIndex:0];
        [enc setFragmentTexture:foreground?p->projected:v->noOcclusion atIndex:1];
        [enc setFragmentBuffer:v->volumes?v->volumes->volume:v->table offset:0 atIndex:4];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if(groundPlants){
            [enc setRenderPipelineState:v->plants];
            [enc setVertexBytes:&frame length:sizeof(frame) atIndex:0];
            [enc setVertexBuffer:v->plantCards offset:0 atIndex:1];
            [enc setFragmentBuffer:v->brushes offset:0 atIndex:0];
            [enc setFragmentBuffer:v->plantCells offset:0 atIndex:1];
            [enc setFragmentBuffer:v->volumes->volume offset:0 atIndex:2];
            [enc setFragmentBytes:&frame length:sizeof(frame) atIndex:3];
            [enc setFragmentTexture:p->atlas atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:v->plantDraw indirectBufferOffset:0];
        }
        [enc endEncoding];
        return YES;
    }
    // Reserve a tiny, disjoint reverse-depth interval for closures.
    // A measured height surface can now cover a missing reverse face,
    // but can never occlude a retained triangle, even a more distant one.
    // The 560-chunk limit keeps all real surfaces well above 1e-6.
    if(v->explore)[enc setViewport:(MTLViewport){0,0,(double)v->code.width,(double)v->code.height,0,1.e-6}];
    [enc setVertexBuffer:v->table offset:0 atIndex:1];
    [enc setVertexBuffer:v->table offset:v->nearOffset atIndex:2];
    [enc setVertexBuffer:v->order offset:0 atIndex:3];
    for(unsigned i=0;i<5;i++){
        [enc setVertexBytes:&v->bands[i] length:sizeof(VistaBand) atIndex:4];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
            indexBuffer:v->quads indexBufferOffset:0 indirectBuffer:v->draws indirectBufferOffset:i*sizeof(VistaDraw)];
    }
    [enc endEncoding];
    return YES;
}
static BOOL vistaLightTerrain(VistaState* v,LightPass* p,VistaFrame frame,id<MTLTexture> normal,
                              id<MTLTexture> projected,id<MTLTexture> output,BOOL proof){
    id<MTLComputeCommandEncoder> compute=proof?[p->command computeCommandEncoder]:blCompute(p,TDistant);
    if(!compute)return NO;
    [compute setComputePipelineState:v->distant];
    [compute setBytes:&frame length:sizeof(frame) atIndex:0];
    [compute setBuffer:v->table offset:0 atIndex:1];
    [compute setBuffer:v->table offset:v->nearOffset atIndex:2];
    // Fixed surveys may reuse only the current atlas and its measured
    // means. A sky pass has no atlas. Exploration owns its own colors.
    BOOL painted=v->shell&&!v->explore&&v->brushes&&v->airColors;
    V4 zInfo=(V4){p->projection.columns[3].z,p->projection.columns[2].z,painted,proof?1.f:0.f};
    [compute setBuffer:painted&&!p->gliding?v->brushes:v->table offset:0 atIndex:8];
    [compute setBuffer:painted?v->airColors:v->table offset:0 atIndex:9];
    [compute setBuffer:v->volumes?v->volumes->volume:v->table offset:0 atIndex:10];
    [compute setBuffer:v->surface?:v->table offset:0 atIndex:11];
    [compute setTexture:painted&&!p->gliding?p->atlas:v->zero atIndex:6];
    [compute setTexture:p->waveSlope?:v->zero atIndex:7];
    [compute setTexture:p->waveMirror?:v->zero atIndex:8];
    [compute setTexture:v->subsurface?:v->zero atIndex:9];
    [compute setTexture:p->waveFlux?:v->neutralFlux atIndex:10];
    [compute setBuffer:p->medium?:v->table offset:0 atIndex:12];
    [compute setBytes:&zInfo length:sizeof(zInfo) atIndex:3];
    [compute setBytes:&v->lightScale length:16 atIndex:4];
    [compute setBytes:&v->airScale length:16 atIndex:5];
    simd_int4 region={0};
    if(v->basin)memcpy(&region,v->reliefInfo.region,sizeof(region));
    [compute setBuffer:v->basin?:v->table offset:0 atIndex:6];
    [compute setBytes:&region length:sizeof(region) atIndex:7];
    [compute setTexture:normal atIndex:3];[compute setTexture:v->dye atIndex:4];
    [compute setTexture:projected atIndex:5];
    [compute setTexture:v->code atIndex:0];[compute setTexture:v->depth atIndex:1];[compute setTexture:output atIndex:2];
    [compute dispatchThreads:MTLSizeMake(v->code.width,v->code.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [compute endEncoding];
    return YES;
}
enum { VOverlapBytes=3*13*1056*4, VCornerBytes=3*6*64*16*4, VFitBytes=3*6*64*8*4, VCoverBytes=3*13*4 };
static id<MTLBuffer> vistaContinuity(VistaState* v,LightPass* p,id<MTLTexture> normal,id<MTLTexture> projected,
                                     id<MTLTexture>* reference){
    if(!p->fieldActive||!v->volumes||!v->drewSurface||!v->continuity||p->gliding)return nil;
    id<MTLDevice> dev=p->color.device;
    NSUInteger total=VOverlapBytes+(reference?VCornerBytes+VFitBytes+VCoverBytes:0);
    id<MTLBuffer> histogram=[dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    id<MTLTexture> proof=image(dev,MTLPixelFormatRGBA16Float,normal.width,normal.height,
                                MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
    if(!proof||!histogram)return nil;
    memset(histogram.contents,0,histogram.length);
    VistaFrame frame=v->frame;
    vistaSetSurface(v,&frame);
    if(!vistaLightTerrain(v,p,frame,normal,projected,proof,YES))return nil;
    id<MTLComputeCommandEncoder> e=[p->command computeCommandEncoder];
    if(!e)return nil;
    V4 z=(V4){p->projection.columns[3].z,p->projection.columns[2].z,0,reference?1.f:0.f};
    [e setComputePipelineState:v->continuity];
    [e setBytes:&z length:sizeof(z) atIndex:1];
    [e setBuffer:v->volumes->volume offset:0 atIndex:2];
    [e setBuffer:histogram offset:0 atIndex:3];
    [e setBuffer:v->brushes offset:0 atIndex:4];[e setBuffer:v->airColors offset:0 atIndex:5];
    [e setBuffer:v->plantCells?:v->ballots offset:0 atIndex:6];
    if(v->plants)frame.counts.z|=8192u;
    [e setBytes:&frame length:sizeof(frame) atIndex:0];
    [e setTexture:p->atlas atIndex:7];
    [e setTexture:v->code atIndex:0];[e setTexture:v->depth atIndex:1];
    [e setTexture:proof atIndex:2];[e setTexture:normal atIndex:3];
    [e setTexture:v->dye atIndex:4];[e setTexture:projected atIndex:5];[e setTexture:v->farColor atIndex:6];
    [e dispatchThreads:MTLSizeMake(normal.width,normal.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [e endEncoding];
    if(reference)*reference=proof;
    return histogram;
}
// Explicit photo + profiling trials avoid allocating the full triangle
// and optical response readback for every moving checkpoint.
static id<MTLTexture> vistaPhotoCheck(VistaState* v,LightPass* p,id<MTLTexture> normal,
                                        id<MTLTexture> projected,NSString* dir){
    id<MTLTexture> reference=nil;
    id<MTLBuffer> data=vistaContinuity(v,p,normal,projected,&reference);
    if(!data)return nil;
    V4 eye=v->frame.now.eye,forward=v->frame.now.ahead;
    NSDictionary* status=@{@"eye":@[@(eye.x),@(eye.y),@(eye.z)],@"seconds":@(eye.w),
        @"direction":@[@(forward.x),@(forward.y),@(forward.z)],@"field":@(p->fieldActive),
        @"surface":@(v->drewSurface),@"registered":@(v->relocalized),@"pages":@(v->volumes->pages),
        @"rejected":@(v->volumes->failed),@"radius":@(v->map.radius),@"sequence":@(v->sequence),
        @"allocated":@(p->color.device.currentAllocatedSize)};
    [p->command addCompletedHandler:^(id<MTLCommandBuffer> cb){
        if(cb.status!=MTLCommandBufferStatusCompleted)return;
        @autoreleasepool{
            NSData* raw=[NSData dataWithBytesNoCopy:data.contents length:VOverlapBytes freeWhenDone:NO];
            NSData* corners=[NSData dataWithBytesNoCopy:(uint8_t*)data.contents+VOverlapBytes
                                      length:VCornerBytes freeWhenDone:NO];
            NSData* fit=[NSData dataWithBytesNoCopy:(uint8_t*)data.contents+VOverlapBytes+VCornerBytes
                                      length:VFitBytes freeWhenDone:NO];
            NSData* cover=[NSData dataWithBytesNoCopy:(uint8_t*)data.contents+VOverlapBytes+VCornerBytes+VFitBytes
                                      length:VCoverBytes freeWhenDone:NO];
            [cover writeToFile:[dir stringByAppendingPathComponent:@"cover.bin"]
                         options:NSDataWritingWithoutOverwriting error:nil];
            [fit writeToFile:[dir stringByAppendingPathComponent:@"response.bin"]
                         options:NSDataWritingWithoutOverwriting error:nil];
            [corners writeToFile:[dir stringByAppendingPathComponent:@"corners.bin"]
                         options:NSDataWritingWithoutOverwriting error:nil];
            if([raw writeToFile:[dir stringByAppendingPathComponent:@"continuity.bin"]
                       options:NSDataWritingWithoutOverwriting error:nil]){
                NSData* encoded=[NSJSONSerialization dataWithJSONObject:status options:0 error:nil];
                [encoded writeToFile:[dir stringByAppendingPathComponent:@"continuity.json"]
                              options:NSDataWritingWithoutOverwriting error:nil];
            }
        }
    }];
    return reference;
}
#if BL_CAPTURE
#include "Approach.inc"
enum { VistaMovementBytes=48*528*4, VistaWaterBytes=128*32*12*4, VistaViewBytes=16*32*4*4, VistaLightBytes=48*5*12*4 };
static BOOL vistaMotionPass(id<MTLCommandBuffer> command,VistaState* v,VistaFrame f,V4 z,
                            id<MTLTexture> normal,id<MTLTexture> depth,id<MTLTexture> image,
                            id<MTLTexture> reference,id<MTLBuffer> points,id<MTLBuffer> bins,NSUInteger offset){
    NSUInteger width=image.width/3,height=image.height/3;
    if(!width||!height||!points||points.length!=width*height*16||!bins||
       bins.length<offset+VistaMovementBytes+(z.w==0?VistaWaterBytes+VistaViewBytes+VistaLightBytes:0))return NO;
    id<MTLComputeCommandEncoder> e=[command computeCommandEncoder];
    if(!e)return NO;
    [e setComputePipelineState:v->movement];
    [e setBytes:&f length:sizeof(f) atIndex:0];
    [e setBytes:&z length:sizeof(z) atIndex:1];
    [e setBuffer:points offset:0 atIndex:2];[e setBuffer:bins offset:offset atIndex:3];
    [e setBuffer:v->volumes->volume offset:0 atIndex:4];
    [e setTexture:normal atIndex:0];[e setTexture:depth atIndex:1];
    [e setTexture:v->code atIndex:2];[e setTexture:v->depth atIndex:3];[e setTexture:image atIndex:4];
    [e setTexture:reference?:v->farColor atIndex:5];[e setTexture:v->farColor atIndex:6];
    [e dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [e endEncoding];
    return YES;
}
// Never touch the client's untracked color attachment after forwarding
// its fence. Compare only the private resolved colors from attachPhoto.
static void vistaMeasureMovement(VistaState* v,LightPass* p,id<MTLTexture> normal,
                                 id<MTLTexture> depth,id<MTLTexture> image,NSString* dir,
                                 id<MTLTexture> reference){
    id<MTLBuffer> prior=v->marks,previousBins=v->movementBins;
    NSString* path=v->movementFolder;
    v->marks=nil;v->movementBins=nil;v->movementFolder=nil;
    if(!v->movement||!image||!v->volumes||!v->drewSurface||!p->fieldActive||
       !v->relocalized||p->gliding||image.width!=normal.width||image.height!=normal.height)return;
    id<MTLDevice> gpu=p->color.device;
    NSUInteger width=normal.width/3,height=normal.height/3;
    if(!width||!height||width*height>1200000)return;
    BOOL second=prior!=nil;
    if(second&&(!path||v->movementMode!=(unsigned)p->mode||v->sequence!=v->movementSequence+1u||
               prior.length!=width*height*16))return;
    if(!second&&(!dir||!reference))return;
    id<MTLBuffer> points=prior?:[gpu newBufferWithLength:width*height*16 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bins=second?previousBins:[gpu newBufferWithLength:VistaMovementBytes+VistaWaterBytes+VistaViewBytes+VistaLightBytes options:MTLResourceStorageModeShared];
    if(!points||!bins)return;
    if(!second)memset(bins.contents,0,bins.length);
    VistaFrame f=v->frame;
    V4 z=(V4){p->projection.columns[3].z,p->projection.columns[2].z,(float)second,0};
    if(!vistaMotionPass(p->command,v,f,z,normal,depth,image,reference,points,bins,0))return;
    if(v->measureOutput){
        v->scaleSequence=v->sequence;v->scaleInfo=z;
        if(!second){v->scaleFolder=nil;v->scaleMarks[0]=nil;v->scaleMarks[1]=nil;v->scaleBins=nil;}
    }
    if(!second){
        vistaCompareApproach(v,p,f,z,normal,depth,image,points,dir);
        v->marks=points;v->movementBins=bins;v->movementFolder=dir;
        v->movementSequence=v->sequence;v->movementMode=(unsigned)p->mode;
        v->movementEye=f.now.eye;v->movementAhead=f.now.ahead;
        return;
    }
    NSDictionary* motion=@{@"sequence":@(v->sequence),
        @"delta":@(simd_distance(v->movementEye.xyz,f.now.eye.xyz)),
        @"turn":@(simd_distance(v->movementAhead.xyz,f.now.ahead.xyz)),
        @"elapsed":@(f.now.eye.w-v->movementEye.w)};
    [p->command addCompletedHandler:^(id<MTLCommandBuffer> cb){
        if(cb.status!=MTLCommandBufferStatusCompleted)return;
        @autoreleasepool{
            NSData* water=[NSData dataWithBytesNoCopy:(char*)bins.contents+VistaMovementBytes
                                                length:VistaWaterBytes freeWhenDone:NO];
            [water writeToFile:[path stringByAppendingPathComponent:@"water.bin"]
                       options:NSDataWritingWithoutOverwriting error:nil];
            NSData* view=[NSData dataWithBytesNoCopy:(char*)bins.contents+VistaMovementBytes+VistaWaterBytes
                                               length:VistaViewBytes freeWhenDone:NO];
            [view writeToFile:[path stringByAppendingPathComponent:@"water-view.bin"]
                      options:NSDataWritingWithoutOverwriting error:nil];
            NSData* light=[NSData dataWithBytesNoCopy:(char*)bins.contents+VistaMovementBytes+VistaWaterBytes+VistaViewBytes
                                                length:VistaLightBytes freeWhenDone:NO];
            [light writeToFile:[path stringByAppendingPathComponent:@"falloff.bin"]
                       options:NSDataWritingWithoutOverwriting error:nil];
            NSData* bytes=[NSData dataWithBytesNoCopy:bins.contents length:VistaMovementBytes freeWhenDone:NO];
            if([bytes writeToFile:[path stringByAppendingPathComponent:@"movement.bin"]
                         options:NSDataWritingWithoutOverwriting error:nil]){
                NSData* meta=[NSJSONSerialization dataWithJSONObject:motion options:0 error:nil];
                [meta writeToFile:[path stringByAppendingPathComponent:@"movement.json"]
                          options:NSDataWritingWithoutOverwriting error:nil];
            }
        }
    }];
}
#endif
static void vistaSkyline(VistaState *v,LightPass *p,id<MTLTexture> normal,id<MTLTexture> projected) {
    v->fieldAudit=nil;
    v->drewSurface=NO;
    if(!v->anchored||!v->table||(!v->map.columns&&!v->updated))return;
    VistaFrame frame=v->frame;
    if(v->explore){
        vistaInstallMemory(v);
        float now=frame.now.eye.w;
        float step=2.f*fminf(.25f,fmaxf(0.f,now-v->fogTime));
        v->fogHeight+=fminf(step,fmaxf(-step,v->fogTarget-v->fogHeight));
        v->fogTime=now;
    }
    BOOL hasRemote=v->explore&&v->shell&&v->remotePages>0;
    if(hasRemote)frame.counts.z|=64u;
    vistaSetSurface(v,&frame);
    vistaStream(v,p->command,frame);
    BOOL same=vistaSameField(v,p,frame);
    if(!same||p->checkView){
        id<MTLTexture> prior=nil,z=nil;
        if(same&&v->checkField){
            id<MTLBlitCommandEncoder> blit=[p->command blitCommandEncoder];
            if(blit){
                prior=vistaFieldCopy(v->code,blit);
                z=vistaFieldCopy(v->depth,blit);
                [blit endEncoding];
            }
        }
        v->fieldReady=NO;
        // A clipped projection depends on the exact submitted depth
        // buffer. Use it on moving frames only and never cache it. On
        // stopping, project the complete field before enabling reuse.
        BOOL changed=simd_any(frame.now.eye.xyz!=v->fieldFrame.now.eye.xyz)||
                     simd_any(frame.now.ahead.xyz!=v->fieldFrame.now.ahead.xyz)||
                     simd_any(frame.now.right.xyz!=v->fieldFrame.now.right.xyz);
        BOOL clip=changed&&normal&&p->projected&&p->draws&&!p->gliding&&!p->checkView&&
                  (frame.counts.z&(256u|512u|1024u))==(256u|1024u);
        if(!vistaRaster(v,p,frame,hasRemote,clip?normal:nil))return;
        v->fieldDraws++;
        if(prior&&z)vistaFieldAudit(v,p,prior,z);
        vistaRememberField(v,p,frame);
        if(clip)v->fieldReady=NO;
    }else{
        v->fieldHits++;v->fieldSequence=v->sequence;
    }
    v->drewSurface=(frame.counts.z&256u)!=0;
    if(!vistaLightTerrain(v,p,frame,normal,projected,v->farColor,NO))return;
    id<MTLComputeCommandEncoder> compute;
    if(v->explore&&v->coast&&frame.sun.y>-.115f){
        compute=[p->command computeCommandEncoder];
        if(!compute)return;
        [compute setComputePipelineState:v->coast];
        [compute setTexture:v->farColor atIndex:0];[compute setTexture:v->marine atIndex:1];
        [compute dispatchThreads:MTLSizeMake(v->marine.width,v->marine.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
        [compute endEncoding];
        id<MTLBlitCommandEncoder> blur=[p->command blitCommandEncoder];
        if(!blur)return;
        [blur generateMipmapsForTexture:v->marine];
        [blur endEncoding];
    }
    v->horizon=v->farColor;
    p->fieldActive=1;p->surfaceActive=v->drewSurface;p->reliefFaces=v->reliefInfo.faces;
    // An opt-in timing trial records only integral camera chunks.
    // The private field identity separates a verified disk from a map
    // learned in play, including when both use the same radius setting.
    p->routeKind=p->gliding?3u:v->explore?2u:(v->automatic&&v->relocalized&&!v->anchorSerial?1u:0u);
    p->routeRadius=v->map.radius;p->routeSequence=frame.counts.x;
    p->chunkX=(int32_t)floorf(frame.now.eye.x/16.f);
    p->chunkZ=(int32_t)floorf(frame.now.eye.z/16.f);
    memcpy(p->routeStamp,v->map.checksum,sizeof(p->routeStamp));
}

static V4 vistaChart(VistaState* v){
    return (V4){v->camera.x-16.f*v->map.grid[0],v->camera.z-16.f*v->map.grid[1],
                1.f/(16.f*v->map.grid[2]),1.f/(16.f*v->map.grid[3])};
}
static id<MTLBuffer> vistaEvidence(VistaState* v,LightPass* p,id<MTLTexture> raw,
                                    id<MTLTexture> normal,id<MTLTexture> projected) {
    if(!v->evidence||!p->fieldActive)return nil;
    NSUInteger bytes=64+raw.width*raw.height*sizeof(float);
    id<MTLBuffer> stats=[p->color.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if(!stats)return nil;
    memset(stats.contents,0,stats.length);
    id<MTLComputeCommandEncoder> enc=[p->command computeCommandEncoder];
    if(!enc)return nil;
    V4 depth=(V4){p->projection.columns[3].z,p->projection.columns[2].z,p->mode==BLCompare?.5f:0.f,0.f};
    V4 chart=vistaChart(v);
    [enc setComputePipelineState:v->evidence];
    [enc setBytes:&v->frame length:sizeof(v->frame) atIndex:0];
    [enc setBytes:&depth length:sizeof(depth) atIndex:1];
    [enc setBuffer:stats offset:0 atIndex:2];
    [enc setBytes:&chart length:sizeof(chart) atIndex:3];
    [enc setBuffer:stats offset:64 atIndex:4];
    [enc setBytes:p->sampleOffsets length:sizeof(p->sampleOffsets) atIndex:5];
    [enc setBuffer:p->medium offset:0 atIndex:6];
    [enc setTexture:v->farColor atIndex:0];[enc setTexture:raw atIndex:1];
    [enc setTexture:normal atIndex:2];[enc setTexture:projected atIndex:3];
    [enc setTexture:v->explore?v->confidence:v->zero atIndex:4];
    [enc setTexture:v->depth atIndex:5];
    [enc setTexture:v->code atIndex:6];
    [enc dispatchThreads:MTLSizeMake(raw.width,raw.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [enc endEncoding];
    return stats;
}
// Airborne views have no submitted mesh. Keep them separate from every
// terrain proof and from the ordinary frame-rate checks.
static void vistaFlightProof(VistaState* v,LightPass* p,id<MTLTexture> raw,
                             id<MTLTexture> normal,id<MTLTexture> projected,NSString* dir){
    id<MTLBuffer> stats=vistaEvidence(v,p,raw,normal,projected);
    if(!stats||!p->gliding||p->draws||p->routeKind!=3u)return;
    VistaView frame=v->frame.now;
    VistaFlight track=v->flight;
    unsigned stamp=v->sequence;
    unsigned radius=v->map.radius;
    [p->command addCompletedHandler:^(id<MTLCommandBuffer> cb){
        if(cb.status!=MTLCommandBufferStatusCompleted)return;
        const uint32_t* counts=stats.contents;
        NSMutableArray* pose=[NSMutableArray new];
        for(int i=0;i<16;i++)[pose addObject:@(((const float*)&frame)[i])];
        NSDictionary *report=@{@"cloudView":pose,@"sequence":@(stamp),@"wind":@(track.rate),
            @"samples":@(track.measurements),@"elapsed":@((track.stamp-track.ground)*1.e-9),
            @"radius":@(radius),@"terrain":@(counts[0]),@"overSky":@(counts[1]),
            @"horizontal":@(counts[4]),@"over8000":@(counts[7])};
        NSData* proof=[NSJSONSerialization dataWithJSONObject:report options:0 error:nil];
        NSData* ranges=[NSData dataWithBytesNoCopy:(uint8_t*)stats.contents+64 length:stats.length-64 freeWhenDone:NO];
        if([ranges writeToFile:[dir stringByAppendingPathComponent:@"range.f32"]
                             options:NSDataWritingWithoutOverwriting error:nil])
            [proof writeToFile:[dir stringByAppendingPathComponent:@"altitude.json"]
                           options:NSDataWritingWithoutOverwriting error:nil];
    }];
}
static void vistaArchive(VistaState* v,LightPass* p,id<MTLBuffer> records,NSUInteger count,
                         NSData* sections,NSString* dir,BOOL traced,id<MTLTexture> raw,id<MTLBuffer> response,
                         id<MTLTexture> projected,id<MTLTexture> normal) {
    id<MTLBuffer> stats=vistaEvidence(v,p,raw,normal,projected);
    id<MTLBuffer> comparison=vistaContinuity(v,p,normal,projected,NULL);
    VistaSnapshot snap={.magic=VShotMagic,.version=1,.count=(uint32_t)count,.width=(uint32_t)p->color.width,
        .height=(uint32_t)p->color.height,.draws=(uint32_t)p->draws,
        .sections=(uint32_t)(sections.length/sizeof(VistaSection)),.anchored=v->anchored};
    memcpy(snap.eye,&v->frame.now.eye,16);
    memcpy(snap.forward,&v->frame.now.ahead,16);
    memcpy(snap.right,&v->frame.now.right,16);
    memcpy(snap.up,&v->frame.now.up,16);
    memcpy(snap.light,&v->frame.sun,16);
    memcpy(snap.projection,&p->projection,64);
    memcpy(snap.view,&p->view,64);
    snap.reserved[0]=traced;snap.reserved[1]=v->horizon!=v->zero?v->map.columns:0;
    snap.reserved[2]=v->sequence;snap.reserved[3]=v->anchorSerial;
    unsigned pages,links,linkedPages;
    @synchronized(v){
        pages=(unsigned)v->saved.count;
        links=v->linked;linkedPages=v->linkedPages;
    }
    id<MTLBuffer> probe=v->subsurface!=v->zero?p->waterProbe:nil;
    id<MTLBuffer> audit=v->fieldAudit,grouped=v->batchAudit,mirror=p->mirrorAudit;
    NSDictionary *facts=@{@"restored":@(v->restored),@"applied":@(v->updated),
        @"verticalRejected":@(v->volumes?v->volumes->failed:0),
        @"verticalPages":@(v->volumes?v->volumes->pages:0),
        @"atlasLevels":@(p->atlas.mipmapLevelCount),@"surfaceLoaded":@(v->surface!=nil),@"surfaceUsed":@(v->drewSurface&&v->horizon!=v->zero),
        @"groupedUpdates":@(v->batchCount),@"fieldReused":@(v->fieldHits),@"fieldDraws":@(v->fieldDraws),
        @"waterProbeStride":@(probe?8:0),@"waterIndexed":@(probe&&v->rayRecords==v->paged),
        @"fogRGB":@[@(p->haze.x),@(p->haze.y),@(p->haze.z)],
        @"transit":@[@(v->frame.transit.x),@(v->frame.transit.y),@(v->frame.transit.z),@(v->frame.transit.w)],
        @"exploring":@(v->explore),@"observedPages":@(pages),@"recenters":@(v->resets),
        @"area":@(v->area),@"switches":@(v->switches),@"links":@(links),@"linkedPages":@(linkedPages),
        @"restoredFaces":@(v->restoredFaces),@"heldPose":@(v->heldPose),
        @"remotePages":@(v->remotePages),@"remoteFaces":@(v->remoteFaces),
        @"observations":@(v->saved!=nil),@"relief":@(v->reliefInfo.faces),
        @"terrainMatch":@(v->relocalized),@"matchCount":@(v->lastFix.hits),@"wideMatch":@(v->lastFix.valid==3),@"seabedMatch":@(v->lastFix.valid==4),@"sideMatch":@(v->lastFix.valid==2),
        @"alternatives":@(v->lastFix.runnerUp),@"probes":@(v->lastFix.total),@"anchored":@(v->anchored),@"field":@(v->horizon!=v->zero)};
    NSData* header=[NSData dataWithBytes:&snap length:sizeof(snap)];
    V4 illumination=v->lightScale,air=v->airScale;
    air.z=v->frame.climate.x;
    // Export only linear scene depth for an independent registration test.
    NSUInteger stride=(raw.width*8+255)&~(NSUInteger)255;
    id<MTLBuffer> depth=[p->color.device newBufferWithLength:stride*raw.height options:MTLResourceStorageModeShared];
    NSUInteger packed=(raw.width*4+255)&~(NSUInteger)255;
    id<MTLBuffer> visible=[p->color.device newBufferWithLength:packed*raw.height options:MTLResourceStorageModeShared];
    id<MTLBuffer> brushes=nil;
    id<MTLBuffer> liquid=[p->color.device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    if(depth){
        id<MTLBlitCommandEncoder> enc=[p->command blitCommandEncoder];
        // The live medium is knowable even when no survey matches.
        if(liquid&&enc)[enc copyFromBuffer:p->medium sourceOffset:0 toBuffer:liquid destinationOffset:0 size:64];
        else liquid=nil;
        if(v->brushes && snap.anchored && enc){
            brushes=[p->color.device newBufferWithLength:v->brushes.length options:MTLResourceStorageModeShared];
            if(brushes)[enc copyFromBuffer:v->brushes sourceOffset:0 toBuffer:brushes destinationOffset:0 size:brushes.length];
        }
        [enc copyFromTexture:raw sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                 sourceSize:MTLSizeMake(raw.width,raw.height,1) toBuffer:depth destinationOffset:0
                 destinationBytesPerRow:stride destinationBytesPerImage:stride*raw.height];
        if(visible)[enc copyFromTexture:projected sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                 sourceSize:MTLSizeMake(raw.width,raw.height,1) toBuffer:visible destinationOffset:0
                 destinationBytesPerRow:packed destinationBytesPerImage:packed*raw.height];
        [enc endEncoding];
    }
    // No player data, textures, chat, account information or application
    // buffers other than the converted triangle attributes are recorded.
    [p->command addCompletedHandler:^(id<MTLCommandBuffer> cmd){
        if(cmd.status!=MTLCommandBufferStatusCompleted)return;
        @autoreleasepool {
            NSMutableDictionary* report=[facts mutableCopy];
            if(mirror){
                const uint32_t* counters=mirror.contents;
                report[@"mirrorAudit"]=@{@"pixels":@(counters[0]),@"changed":@(counters[1]),
                    @"covered":@(counters[2]),@"instances":@(counters[3])};
            }
            if(grouped){
                const uint32_t* counters=grouped.contents;
                report[@"groupedAudit"]=@{@"triangles":@(counters[0]),@"mismatches":@(counters[1])};
            }
            if(audit){
                const uint32_t* bins=audit.contents;
                report[@"fieldAudit"]=@{@"material":@(bins[0]),@"depth":@(bins[1]),@"pixels":@(bins[2])};
            }
            report[@"lighting"]=@[@(illumination.x),@(illumination.y),@(illumination.z),@(illumination.w),
                                  @(air.x),@(air.y),@(air.z),@(air.w)];
            if(probe){
                NSData* witness=[NSData dataWithBytesNoCopy:probe.contents length:probe.length freeWhenDone:NO];
                [witness writeToFile:[dir stringByAppendingPathComponent:@"refraction.f32"]
                             options:NSDataWritingWithoutOverwriting error:nil];
            }
            if(depth&&liquid){
                const uint32_t* w=liquid.contents;
                report[@"water"]=@{@"immersion":@(w[1]==UINT32_MAX?0.:w[1]/4096.),@"sectors":@(w[2]),
                    @"plane":@(w[0]!=UINT32_MAX),
                    @"estimated":@(w[3]/4096.),@"column":@(w[12]==UINT32_MAX?0.:w[12]/4096.),
                    @"ceiling":@(w[13]==UINT32_MAX?0.:w[13]/4096.),@"source":@(w[14])};
            }
            if(stats){
                const uint32_t* h=stats.contents;
                report[@"coverage"]=@{@"terrain":@(h[0]),@"overSky":@(h[1]),@"overSky128":@(h[2]),
                  @"overSky2048":@(h[3]),@"furthestHorizontal":@(h[4]),@"faded":@(h[5]),@"closures":@(h[6]),
                  @"overSky8000":@(h[7]),@"preciseDistant":@(h[8]),@"furthestPrecise":@(h[9]),
                  @"planeMatches":@(h[10])};
                // Absolute value is forward depth. A negative number
                // identifies an independently retained distant face.
                // Zero excludes sky, the original side and rejected pixels.
                NSData* ranges=[NSData dataWithBytesNoCopy:(uint8_t*)stats.contents+64
                                             length:stats.length-64 freeWhenDone:NO];
                [ranges writeToFile:[dir stringByAppendingPathComponent:@"range.f32"]
                            options:NSDataWritingWithoutOverwriting error:nil];
            }
            if(comparison){
                NSData* bins=[NSData dataWithBytesNoCopy:comparison.contents length:comparison.length freeWhenDone:NO];
                [bins writeToFile:[dir stringByAppendingPathComponent:@"continuity.bin"]
                          options:NSDataWritingWithoutOverwriting error:nil];
            }
            if(brushes){
                // Counts only. Never persist atlas coordinates or resources.
                const uint32_t* palette=brushes.contents;
                NSMutableArray* resolved=[NSMutableArray new];
                for(unsigned i=0;i<128;i++)if(palette[4*i+3])[resolved addObject:@(i)];
                report[@"matched"]=resolved;
            }
            NSData* counters=[NSJSONSerialization dataWithJSONObject:report options:0 error:nil];
            [counters writeToFile:[dir stringByAppendingPathComponent:@"vista.json"]
                     options:NSDataWritingWithoutOverwriting error:nil];
            NSMutableData* data=[header mutableCopy];
            [data appendData:sections];
            [data appendBytes:records.contents length:count*sizeof(VistaVertex)];
            NSError* error=nil;
            NSString* path=[dir stringByAppendingPathComponent:@"terrain.mesh"];
            if(response){
                NSData* probes=[NSData dataWithBytesNoCopy:response.contents length:response.length freeWhenDone:NO];
                [probes writeToFile:[dir stringByAppendingPathComponent:@"faces.bin"]
                         options:NSDataWritingWithoutOverwriting error:nil];
            }
            if(depth){
                NSMutableData* metric=[NSMutableData dataWithLength:(size_t)snap.width*snap.height*2];
                uint16_t* samples=metric.mutableBytes;
                for(unsigned y=0;y<snap.height;y++){
                    const uint16_t* row=(const uint16_t*)((const char*)depth.contents+y*stride);
                    for(unsigned x=0;x<snap.width;x++)samples[y*snap.width+x]=row[4*x+3];
                }
                [metric writeToFile:[dir stringByAppendingPathComponent:@"eye.f16"]
                    options:NSDataWritingWithoutOverwriting error:nil];
                if(visible){
                    __fp16* surface=metric.mutableBytes;
                    for(unsigned y=0;y<snap.height;y++){
                        const float* z=(const float*)((const char*)visible.contents+y*packed);
                        for(unsigned x=0;x<snap.width;x++){
                            float eye=snap.projection[14]/(z[x]+snap.projection[10]);
                            surface[(size_t)y*snap.width+x]=(__fp16)fminf(4096.f,fmaxf(.001f,eye));
                        }
                    }
                    [metric writeToFile:[dir stringByAppendingPathComponent:@"surface.f16"]
                        options:NSDataWritingWithoutOverwriting error:nil];
                }
            }
            if(![data writeToFile:path options:NSDataWritingWithoutOverwriting error:&error])
                fprintf(stderr,"Could not save QA mesh\n");
        }
    }];
}
#include "Slots.inc"
static BOOL vistaIndex(VistaState *v,LightPass *p,id<MTLBuffer> records,NSUInteger count) {
    if(!v->allowRays||!count)return NO;
    id<MTLDevice> dev=p->color.device;
    MTLAccelerationStructureTriangleGeometryDescriptor *triangles=[MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    triangles.vertexBuffer=records;
    triangles.vertexStride=sizeof(VistaVertex);
    triangles.vertexFormat=MTLAttributeFormatFloat3;
    triangles.triangleCount=count/3;
    triangles.opaque=YES;
    MTLPrimitiveAccelerationStructureDescriptor* descriptor=[MTLPrimitiveAccelerationStructureDescriptor descriptor];
    descriptor.geometryDescriptors=@[triangles];
    descriptor.usage=MTLAccelerationStructureUsagePreferFastBuild;
    if(v->refittable)descriptor.usage|=MTLAccelerationStructureUsageRefit;
    MTLAccelerationStructureSizes sizes=[dev accelerationStructureSizesWithDescriptor:descriptor];
    if(!sizes.accelerationStructureSize||sizes.accelerationStructureSize>128u<<20||
       sizes.buildScratchBufferSize>112u<<20||sizes.refitScratchBufferSize>112u<<20)return NO;
    // All consumers and the next rebuild are ordered on the same queue
    // and resources use tracked hazards. Grow the arenas for a new high
    // water mark. Retained commands keep the previous allocation alive.
    NSUInteger bytes=sizes.accelerationStructureSize;
    NSUInteger tmp=MAX(256,MAX(sizes.buildScratchBufferSize,sizes.refitScratchBufferSize));
    if(v->acceleration.size<bytes){
        id<MTLAccelerationStructure> larger=[dev newAccelerationStructureWithSize:MIN(128u<<20,bytes+bytes/8)];
        if(!larger)return NO;
        v->acceleration=larger;
        v->builtVertices=0;
    }
    if(v->scratch.length<tmp){
        id<MTLBuffer> larger=[dev newBufferWithLength:MIN(112u<<20,tmp+tmp/8) options:MTLResourceStorageModePrivate];
        if(!larger)return NO;
        v->scratch=larger;
    }
    id<MTLAccelerationStructureCommandEncoder> b=blAccel(p);
    if(!b)return NO;
    // The gather writes a flat list of disjoint, non-indexed triangles.
    // As long as its length is unchanged there is exactly one geometry
    // with the identical topology. Refit every bounding box from today's
    // vertices, including the case of an equal-sized block edit. Refresh
    // the partition on camera cuts and periodically to avoid degradation.
    if(v->refittable&&count==v->builtVertices&&v->frame.options.w>0.f&&v->refits<240){
        [b refitAccelerationStructure:v->acceleration descriptor:descriptor destination:nil
                        scratchBuffer:v->scratch scratchBufferOffset:0];
        v->refits++;p->refit=1;
    }else{
        [b buildAccelerationStructure:v->acceleration descriptor:descriptor
                        scratchBuffer:v->scratch scratchBufferOffset:0];
        v->builtVertices=count;v->refits=0;
    }
    [b endEncoding];
    v->rayRecords=records;v->rayView=v->frame.now;v->rayTime=v->lastFrame;
    v->rayGeneration=v->generation;v->rayAtlas=p->atlas;
    return YES;
}
// Secondary transport can use the preceding measured scene between
// simulation updates. The current eye moves relative to the frozen
// triangle origins. Direct shadows, surface depth, albedo and normals
// are always fresh. No reuse on a camera discontinuity, proof, atlas
// change or a large shift of the visible frustum.
static BOOL vistaCanReuse(VistaState* v,LightPass* p){
    return v->allowRays&&!v->perDraw&&v->rayRecords&&v->rayGeneration==v->generation&&
           v->frame.options.w>0.f&&v->lastFrame-v->rayTime<50000000ull&&
           simd_distance(v->camera,v->rayView.eye.xyz)<.875f&&
           simd_dot(v->frame.now.ahead.xyz,v->rayView.ahead.xyz)>.993f&&
           fabsf(v->frame.now.ahead.w-v->rayView.ahead.w)<.025f&&v->rayAtlas==p->atlas;
}
static unsigned vistaPeriod(VistaState* v,VistaFrame frame,BOOL between){
    if(v->everyRay||v->perDraw||!between||!v->anchored||frame.options.w<=0.f||v->historyLength<4)return 1;
    // A ray snapshot expires at 50 ms. Never carry samples through a
    // pause, a large camera turn or a lens change within that interval.
    float dt=frame.now.eye.w-frame.previous.eye.w;
    float move=simd_distance_squared(frame.now.eye.xyz,frame.previous.eye.xyz);
    float turn=simd_dot(frame.now.ahead.xyz,frame.previous.ahead.xyz);
    if(dt<=0.f||dt>.025f||move>.13f||turn<.999f||fabsf(frame.now.ahead.w-frame.previous.ahead.w)>.003f)return 1;
    return dt<=.013f&&move<.024f&&turn>.9999f?4:2;
}
static void vistaCheckAge(VistaState* v,LightPass* p,unsigned n,unsigned period) {
    id<MTLBuffer> bins=[p->color.device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    if(!bins)return;
    memset(bins.contents,0,32);
    id<MTLComputeCommandEncoder> check=[p->command computeCommandEncoder];
    if(!check)return;
    [check setComputePipelineState:v->auditAge];
    [check setBuffer:bins offset:0 atIndex:0];
    [check setTexture:v->receiver[n] atIndex:0];
    [check setTexture:v->irradiance[n] atIndex:1];
    [check dispatchThreads:MTLSizeMake(v->receiver[n].width,v->receiver[n].height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [check endEncoding];
    [p->command addCompletedHandler:^(id<MTLCommandBuffer> done){
        if(done.status!=MTLCommandBufferStatusCompleted)return;
        const uint32_t* a=bins.contents;
        fprintf(stderr,"[Vista] age %u %u %u %u %u %u\n",period,a[0],a[1],a[2],a[3],a[4]);
    }];
}
#include "Refraction.inc"
static BOOL vistaTrace(VistaState* v,LightPass* p,id<MTLTexture> normal,id<MTLTexture> raw,BOOL between){
    if(!v->rayRecords)return NO;
    id<MTLComputeCommandEncoder> enc=blCompute(p,TIndirect);
    if(!enc)return NO;
    unsigned n=v->sequence&1;
    id<MTLTexture> output=v->irradiance[n];
    VistaFrame frame=v->frame;
    if(v->historySequence+1!=v->sequence||v->historyGeneration!=v->generation||v->historyAtlas!=p->atlas)
        frame.options.w=0.f;
    if(frame.options.w<=0.f)v->historyLength=0;
    frame.counts.y=vistaPeriod(v,frame,between);
    [enc setComputePipelineState:v->indirect];
    [enc setBytes:&frame length:sizeof(frame) atIndex:0];
    [enc setBuffer:v->rayRecords offset:0 atIndex:1];
    [enc setAccelerationStructure:v->acceleration atBufferIndex:2];
    V3 shift=v->camera-v->rayView.eye.xyz;
    [enc setBytes:&shift length:sizeof(shift) atIndex:3];
    [enc setTexture:normal atIndex:0];[enc setTexture:raw atIndex:1];
    [enc setTexture:output atIndex:2];[enc setTexture:v->irradiance[1-n] atIndex:3];
    [enc setTexture:v->receiver[n] atIndex:4];[enc setTexture:v->receiver[1-n] atIndex:5];
    [enc dispatchThreads:MTLSizeMake(output.width,output.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [enc endEncoding];
    v->historySequence=v->sequence;v->historyGeneration=v->generation;
    v->historyAtlas=p->atlas;v->historyLength=MIN(8u,v->historyLength+1u);
    if(v->auditAge)vistaCheckAge(v,p,n,frame.counts.y);
    v->bounce=output;
    vistaRefract(v,p,normal,raw);
    p->rayTriangles=(uint32_t)(v->rayVertices/3);
    return YES;
}
#include "Batches.inc"
// The launcher must distinguish a requested setting from what was
// actually presented. One short heartbeat, no coordinates or account
// identifiers. Never make a draw wait on disk or a status read.
static NSString* vistaTerrainState(VistaState* v,LightPass* p){
    if(!p->fieldActive||!v->relocalized)return @"search";
    if(v->coarseOnly)return @"levels";
    const VistaWide* w=&v->volumes->lookup;
    int x=(int)floorf(v->camera.x/16.f),z=(int)floorf(v->camera.z/16.f);
    int a=x-w->region[0],b=z-w->region[1],width=w->region[2],height=w->region[3];
    if(a<0||b<0||a>=width||b>=height)return @"outside";
    int i=b*width+a;
    if(!w->index[2*i]){
        const VistaOuter* original=v->table.contents;
        return original[i].bounds?@"surface":@"outside";
    }
    if(!p->surfaceActive)return @"levels";
    int slot=(x&63)+64*(z&63);
    // A lifetime upload count can still refer to a different island.
    // Use the current page, then check for a boundary within 16 chunks.
    if(v->volumes->resident[slot]!=(unsigned)i+1u){
        VistaVolumes* volumes=v->volumes;
        @synchronized(volumes){
            if(!volumes->loading&&volumes->rejected[slot]==(unsigned)i+1u)return @"compact";
        }
        return @"loading";
    }
    for(int dz=-16;dz<=16;dz++)for(int dx=-16;dx<=16;dx++){
        if(dx*dx+dz*dz>256)continue;
        int u=a+dx,r=b+dz;
        if(u<0||r<0||u>=width||r>=height||!w->index[2*(r*width+u)])return @"edge";
    }
    return @"active";
}
static void vistaReportState(VistaState* v,LightPass* p){
    if(!v->volumes||!v->worker||v->lastFrame<v->statusAt||!getenv("BEDROCK_VISTA_PHOTOS"))return;
    v->statusAt=v->lastFrame+1000000000ull;
    NSString* path=[v->folder stringByAppendingPathComponent:@"terrain.status"];
    NSString* status=vistaTerrainState(v,p);
    [p->command addCompletedHandler:^(id<MTLCommandBuffer> cb){
        if(cb.status!=MTLCommandBufferStatusCompleted)return;
        dispatch_async(v->worker,^{
            @autoreleasepool{
                [status writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:nil];
            }
        });
    }];
}
// When a separate research archive is requested, retain its inputs
// through the horizon pass. Ordinary frames never allocate an archive.
typedef struct {
    id<MTLBuffer> vertices,probes;
    NSData* sections;
    NSUInteger count;
    BOOL traced;
} VistaArchiveInput;
static void vistaCollect(VistaState* v,LightPass* p,id<MTLTexture> normal,id<MTLTexture> raw,
                         NSString* dir,BOOL observe,VistaArchiveInput* photo){
    if(!dir&&!v->allowRays&&!observe)return;
    NSUInteger total=0;
    for(int i=0;i<p->draws;i++){
        Batch b=p->batches[i];
        if(!b.vertexCount||b.vertexCount>UINT32_MAX/20||b.count>VMaxRecords-total)return;
        total+=b.count;
    }
    if(!total)return;
    if(!dir&&!observe&&vistaCanReuse(v,p)){
        if(vistaTrace(v,p,normal,raw,YES))p->reused=1;
        return;
    }
    v->rayRecords=nil;
    id<MTLDevice> device=p->color.device;
    NSUInteger bytes=total*sizeof(VistaVertex);
    id<MTLBuffer> output=nil;
    // The extra byte per triangle exists only during CPU observation.
    // It never changes the vertex stride used by Metal ray tracing or
    // the public geometry layout of a diagnostic frame.
    NSUInteger levels=observe&&v->explore?(bytes+255)&~(NSUInteger)255:0;
    BOOL preserve=dir||observe;
    BOOL order=v->allowRays&&!v->sourceOrder;
    if((!preserve||order)&&v->privateGeometry.length<bytes){
        NSUInteger capacity=MIN(VMaxRecords*sizeof(VistaVertex),bytes+bytes/8);
        id<MTLBuffer> larger=[device newBufferWithLength:capacity options:MTLResourceStorageModePrivate];
        if(!larger&&!preserve)return;
        if(larger)v->privateGeometry=larger;
        else order=NO;
    }
    if(preserve){
        // The original ordered mesh, close probes and light sidecar
        // have the same indexing as the submitted draws. Never change
        // the order seen by the game, archive, or observation worker.
        NSUInteger length=levels?levels+total/3:bytes;
        if(observe&&!dir&&length<=(16u<<20)){
            if(v->observationArena.length<length){
                NSUInteger capacity=MIN((16u<<20),(length+(1u<<20)-1)&~(NSUInteger)((1u<<20)-1));
                v->observationArena=[device newBufferWithLength:capacity options:MTLResourceStorageModeShared];
            }
            output=v->observationArena;
        }else output=[device newBufferWithLength:length options:MTLResourceStorageModeShared];
    }else output=v->privateGeometry;
    if(!output)return;
    uint32_t* offsets=NULL;
    if(order){
        if(!v->raySchedule)v->raySchedule=[NSMutableData data];
        v->raySchedule.length=p->draws*(sizeof(VistaRayBatch)+sizeof(uint32_t));
        VistaRayBatch* list=v->raySchedule.mutableBytes;
        if(!list)return;
        offsets=(uint32_t*)(list+p->draws);
        for(int i=0;i<p->draws;i++){
            Batch b=p->batches[i];
            V3 key=(v->camera+b.offset.xyz)/16.f;
            list[i]=(VistaRayBatch){(int32_t)lroundf(key.x),(int32_t)lroundf(key.y),(int32_t)lroundf(key.z),
                                    b.surface,(uint32_t)b.count,(unsigned)i};
        }
        if(vistaOrderRays(list,p->draws,offsets)!=total)return;
    }
    id<MTLBuffer> rays=order?v->privateGeometry:output;
    BOOL wet=vistaWaterMaterials(v,p,total);
    id<MTLBuffer> probes=nil;
    if(dir&&total/3<=300000)
        probes=[device newBufferWithLength:total/3*sizeof(VistaResponse) options:MTLResourceStorageModeShared];
    NSMutableData *sections=(dir||observe)?[NSMutableData dataWithLength:sizeof(VistaSection)*p->draws]:nil;
    VistaSection *meta=sections.mutableBytes;
    id<MTLComputeCommandEncoder> enc=blCompute(p,TGather);
    if(!enc)return;
    [enc waitForFence:p->finished];
    [enc setComputePipelineState:v->gather];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc setBuffer:output offset:levels atIndex:4];
    [enc setBuffer:rays offset:0 atIndex:5];
    [enc setBuffer:wet?v->optical:rays offset:0 atIndex:6];
    [enc setTexture:p->atlas atIndex:0];
    BOOL combined=!dir&&vistaBatches(v,p,enc,offsets,total,preserve,levels!=0,wet,NO);
    if(combined)v->batchCount++;
    uint32_t start=0;
    for(int i=0;(!combined||meta)&&i<p->draws;i++){
        Batch b=p->batches[i];
        if(!combined){
            VistaSubmission job=vistaPacket(b,start,offsets,(unsigned)i,preserve,levels!=0,wet);
            [enc setBuffer:b.vertices offset:b.vertexOffset&~(NSUInteger)255 atIndex:0];
            [enc setBuffer:b.indices offset:b.indexOffset&~(NSUInteger)255 atIndex:1];
            [enc setBytes:&job length:sizeof(job) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(b.count/3,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            if(probes){
                [enc setComputePipelineState:v->response];
                [enc setBuffer:probes offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(b.count/3,32,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
                [enc setComputePipelineState:v->gather];
                [enc setBuffer:output offset:0 atIndex:2];
            }
        }
        if(meta){
            V3 key=(v->camera+b.offset.xyz)/16.f;
            meta[i]=(VistaSection){(int)lroundf(key.x),(int)lroundf(key.y),(int)lroundf(key.z),
                                    start,(uint32_t)b.count,b.surface,0,0};
        }
        start+=(uint32_t)b.count;
    }
    // An explicit proof uses individual dispatches first. Reread
    // every result through the grouped schedule on that same frame.
    if(dir)vistaBatches(v,p,enc,offsets,total,preserve,levels!=0,wet,YES);
    NSUInteger capacity=total;
    id<MTLBuffer> placed=order?vistaPlace(v,enc,rays,&capacity,v->raySchedule.bytes,p->draws):nil;
    [enc endEncoding];
    v->rayVertices=total;
    BOOL traced=vistaIndex(v,p,placed?:rays,capacity)&&vistaTrace(v,p,normal,raw,NO);
    if(observe&&sections){
        BOOL working=v->anchored,review=v->conflicts!=0;
        unsigned generation=v->generation;
        @synchronized(v){
            v->recording=YES;v->observeAt=v->lastFrame+(working?820000000ull:174000000ull);
        }
        V3 eye=v->camera;
        simd_int4 detail=v->frame.detail;
        [p->command addCompletedHandler:^(id<MTLCommandBuffer> done){
            if(done.status==MTLCommandBufferStatusCompleted){
                dispatch_async(v->worker,^{
                    @autoreleasepool{
                        BOOL commit=working;
                        if(v->automatic){
                            float pos[3]={eye.x,eye.y,eye.z};
                            VistaMatch fix;
                            unsigned location=v->area;
                            if(v->explore){
                                fix=vistaFindArea(v,output.contents,total,pos,working,&location);
                            }else{
                                const uint32_t* fine=(const uint32_t*)((const char*)v->table.contents+v->nearOffset);
                                BOOL contradiction=NO;
                                if(working&&v->surface&&v->volumes){
                                    fix=vistaWideTrack(output.contents,total,pos,&v->volumes->lookup);
                                    contradiction=vistaSurveyConflict(fix);
                                }else fix=(VistaMatch){0};
                                if(!fix.valid&&!contradiction){
                                    VistaMatch local=vistaRegister(output.contents,total,pos,fine,v->map.detail);
                                    // An unsupported local patch must not turn
                                    // the lakebed into a new observation.
                                    if(local.valid||!fix.submerged)fix=local;
                                }
                                // A return flight can start beyond the 80×80 reference.
                                // Recover from known terrain, never a guessed spawn or
                                // a stored camera coordinate. Avoid searching on every frame.
                                if(!fix.valid&&v->surface&&(!working||vistaSurveyConflict(fix))){
                                    if(v->volumes){
                                        VistaMatch global=vistaWideLocate(output.contents,total,pos,&v->volumes->lookup);
                                        if(global.valid)fix=global;
                                    }
                                    if(!fix.valid){
                                        VistaMatch remembered=vistaReview(v,output.contents,total,pos);
                                        if(remembered.valid)fix=remembered;
                                    }
                                }
                            }
                            if(working&&!v->explore&&!fix.valid&&v->surface&&v->volumes&&vistaSurveyConflict(fix)){
                                VistaUnderlay agreement={0};
                                fix.underlay=vistaBelowSurface(v->volumes,output.contents,total,pos,&agreement);
                                commit=NO;
                                if(getenv("BEDROCK_LIGHT_TIMING"))
                                    fprintf(stderr,"[Vista] floors in %d %d hit %u/%u wet %u/%u low %u patches %u levels %d accepted %u\n",
                                            (int)floorf(pos[0]/16.f),(int)floorf(pos[2]/16.f),agreement.hits,agreement.land,agreement.water,
                                            agreement.displaced,agreement.submerged,agreement.patches,
                                            __builtin_popcount(agreement.levels),fix.underlay);
                            }
                            // Distinctive bed and matching liquid levels can recover
                            // a cold start or a verified cut with no land in view.
                            if(!v->explore&&!fix.valid&&(!fix.underlay||review)&&v->surface&&v->volumes&&v->volumes->soundings&&
                               (!working||vistaSurveyConflict(fix))){
                                VistaVolumes* layers=v->volumes;
                                VistaMatch sea=vistaLocateBed(output.contents,total,pos,&layers->lookup,
                                                             layers->soundings,(__bridge void*)layers,vistaReadSeabed);
                                if(sea.valid){
                                    fix=sea;
                                    if(getenv("BEDROCK_LIGHT_TIMING"))
                                        fprintf(stderr,"[Vista] seabed matched %u of %u on %u pages\n",
                                                fix.hits,fix.total,fix.tiles);
                                }
                            }
                            @synchronized(v){
                                v->pending=fix;v->fixGeneration=generation;v->pendingArea=location;
                            }
                            // Never fuse a teleport into the old page while
                            // the position correction waits for the next draw.
                            if((fix.valid&&(fix.shift[0]||fix.shift[1]||fix.shift[2]))||
                               (fix.overlap>=64&&fix.agreed*3<fix.overlap))commit=NO;
                        }
                        if(commit)vistaObserved(v,output,sections,eye,detail,dir!=nil,
                                                levels?(const uint8_t*)output.contents+levels:NULL);
                        else @synchronized(v){v->recording=NO;}
                    }
                });
            }else @synchronized(v){v->recording=NO;}
        }];
    }
    if(dir)*photo=(VistaArchiveInput){output,probes,sections,total,traced};
}
static void vistaApply(VistaState* v,LightPass* p,id<MTLTexture> normal,
                       id<MTLTexture> raw,id<MTLTexture> projected,NSString* dir){
    v->horizon=v->zero;v->bounce=v->zero;v->subsurface=v->zero;
    p->checkView=dir!=nil;v->batchAudit=nil;
    if(!p->cameraReady)return;
    BOOL observe=NO;
    if(v->table&&(v->anchored||v->automatic)){
        if(v->anchored)vistaUpload(v,p->command);
        @synchronized(v){
            // Paused and hovering clients may submit the same geometry
            // indefinitely. Do not repeatedly copy and scan an unchanged
            // mesh. Keep periodic validation for in-place block edits.
            BOOL due=v->lastFrame>=v->observeAt;
            if(due&&v->unchangedDraws&&v->anchored&&v->relocalized&&!v->explore)
                due=v->lastFrame-v->observeAt>=3200000000ull;
            observe=!v->recording && (dir||due);
        }
    }
    // The survey shades a water ray once, including the actual
    // refracted face when one was submitted. Never read the preceding
    // frame's refraction. Missing rays still leave the skyline intact.
    VistaArchiveInput photo={0};
    vistaCollect(v,p,normal,raw,dir,observe,&photo);
    vistaSkyline(v,p,normal,projected);
    vistaReportState(v,p);
    if(photo.vertices)vistaArchive(v,p,photo.vertices,photo.count,photo.sections,dir,photo.traced,
                                   raw,photo.probes,projected,normal);
}
