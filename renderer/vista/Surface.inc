// An optional extension of the fixed, registered private survey.
// Keep its lifetime tied to the exact field. Exploration, game depth,
// atlas sampling and the normal five-level fallback stay independent.
#import "ProfileBook.h"
static BOOL vistaValidateSurface(const VistaSurface* h,const uint32_t* words,
                                 const VistaOuter* outer,size_t slots,BOOL encoded){
    uint32_t found=0;
    for(size_t i=0;i<slots;i++){
        size_t start=words[i*2];
        uint32_t spec=words[i*2+1];
        if(spec&128u)return NO; // Reserved for queue-owned overrides.
        if(!start){
            if(spec||outer[i].bounds)return NO;
            continue;
        }
        uint32_t bits=spec&15u,n=1u+((spec>>8)&255u);
        unsigned required=n>1?32u-(unsigned)__builtin_clz(n-1u):0u;
        unsigned size=encoded?(n*vistaPaletteWidth(spec)+31u)/32u:n;
        if(!outer[i].bounds||bits!=required||start<slots*2||start+8*bits+size>h->words)return NO;
        found++;
    }
    return found==h->columns;
}
#include "Strata.inc"
enum {VPlantSpan=512,VPlacementBytes=48,VBrushCount=144};
static void vistaLoadPlants(VistaState* v,id<MTLDevice> dev,id<MTLLibrary> lib){
    if(!v->volumes||!v->volumes->catalog)return;
    MTLRenderPipelineDescriptor* d=[MTLRenderPipelineDescriptor new];
    d.vertexFunction=[lib newFunctionWithName:@"vistaStem"];
    d.fragmentFunction=[lib newFunctionWithName:@"vistaPetal"];
    if(!d.vertexFunction||!d.fragmentFunction)return;
    d.colorAttachments[0].pixelFormat=MTLPixelFormatR32Uint;
    d.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
    NSError* error=nil;
    id<MTLRenderPipelineState> render=[dev newRenderPipelineStateWithDescriptor:d error:&error];
    id<MTLComputePipelineState> list=vistaKernel(dev,lib,@"vistaVegetation");
    if(!list||!render)return;
    id<MTLBuffer> positions=[dev newBufferWithLength:512*512*VPlacementBytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> cards=[dev newBufferWithLength:VPlantSpan*VPlantSpan*16 options:MTLResourceStorageModePrivate];
    MTLDrawPrimitivesIndirectArguments draw={18,0,0,0};
    id<MTLBuffer> indirect=[dev newBufferWithBytes:&draw length:sizeof(draw) options:MTLResourceStorageModeShared];
    if(!positions||!cards||!indirect)return;
    v->plantCells=positions;v->plantCards=cards;v->plantDraw=indirect;
    v->plantList=list;v->plants=render;
}
static void vistaLoadSurface(VistaState* v,id<MTLDevice> dev,id<MTLLibrary> lib){
    if(!v->map.columns||!v->automatic||!v->shell||v->explore||
       v->code.width>4096||v->code.height>2400||
       ![lib.functionNames containsObject:@"intersectSurface"])return;
    int fd=vistaOpen(v->folder,"vista.surface",sizeof(VistaSurface),
                     sizeof(VistaSurface)+sizeof(uint32_t)*VSurfaceWords);
    if(fd<0)return;
    VistaSurface h={0};
    size_t slots=(size_t)v->map.grid[2]*v->map.grid[3];
    struct stat st;
    if(!vistaRead(fd,&h,sizeof(h))||h.magic!=VSurfaceMagic||h.version!=VSurfaceVersion||
       h.words<slots*2||h.words>VSurfaceWords||h.columns!=v->map.columns||
       memcmp(h.grid,v->map.grid,sizeof(h.grid))||memcmp(h.field,v->map.checksum,sizeof(h.field))||
       memcmp(h.world,v->map.world,sizeof(h.world))||fstat(fd,&st)||
       (size_t)st.st_size!=sizeof(h)+(size_t)h.words*sizeof(uint32_t)){
        close(fd);return;
    }
    id<MTLBuffer> data=vistaReadVolumes(v,dev,&h);
    if(data)close(fd);
    else{
        size_t bytes=(size_t)h.words*sizeof(uint32_t),prefix=slots*sizeof(VistaOuter);
        // Reserve one uncompressed page per possible observation. No growth
        // or replacement of an in-flight buffer, even over a long flight.
        size_t capacity=prefix+bytes+ObservedLimit*ObservedWords*sizeof(uint32_t);
        if(capacity>dev.maxBufferLength){close(fd);return;}
        data=[dev newBufferWithLength:capacity options:MTLResourceStorageModeShared];
        uint32_t* words=data?(uint32_t*)((char*)data.contents+prefix):NULL;
        BOOL ok=words&&vistaRead(fd,words,bytes);
        close(fd);
        if(!ok)return;
        uint8_t stamp[32],digest[32];
        memcpy(stamp,h.checksum,sizeof(stamp));
        memset(h.checksum,0,sizeof(h.checksum));
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx,&h,sizeof(h));
        CC_SHA256_Update(&ctx,words,(CC_LONG)bytes);
        CC_SHA256_Final(digest,&ctx);
        if(memcmp(stamp,digest,sizeof(stamp))||!vistaValidateSurface(&h,words,v->table.contents,slots,NO))return;
        memcpy(data.contents,v->table.contents,prefix);
    }

    MTLRenderPipelineDescriptor* d=[MTLRenderPipelineDescriptor new];
    d.vertexFunction=[lib newFunctionWithName:@"vistaSurfaceTriangle"];
    d.fragmentFunction=[lib newFunctionWithName:@"intersectSurface"];
    if(!d.vertexFunction||!d.fragmentFunction)return;
    d.colorAttachments[0].pixelFormat=MTLPixelFormatR32Uint;
    d.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
    NSError* error=nil;
    id<MTLRenderPipelineState> pipeline=[dev newRenderPipelineStateWithDescriptor:d error:&error];
    if(!pipeline)return;
    // Depth placeholder for full projections, including geometry tests
    // that have no game pass. A zero camera scale disables the read.
    v->noOcclusion=image(dev,MTLPixelFormatDepth32Float,1,1,MTLTextureUsageShaderRead);
    if(!v->noOcclusion)return;
    // One command queue owns the clear, projection and draw, in order.
    size_t bins=1024*1200+256*300+64*75+16*19;
    id<MTLBuffer> spans=[dev newBufferWithLength:2*bins*sizeof(uint32_t) options:MTLResourceStorageModePrivate];
    if(!spans)return;
    const uint32_t* near=(const uint32_t*)((const char*)v->table.contents+v->nearOffset);
    int left=80,right=-1,top=80,bottom=-1,count=0;
    for(int z=0;z<80;z++)for(int x=0;x<80;x++){
        if((near[(z*80+x)*321+320]&3u)<2u)continue;
        left=MIN(left,x);right=MAX(right,x);top=MIN(top,z);bottom=MAX(bottom,z);count++;
    }
    if(count&&count==(right-left+1)*(bottom-top+1))
        v->solidBox=(simd_int4){v->map.detail[0]+left,v->map.detail[1]+top,
                               v->map.detail[0]+right,v->map.detail[1]+bottom};
    else v->solidBox=(simd_int4){0,0,-1,-1};
    v->surfaceSlots=[NSMutableDictionary new];
    v->surfaceWords=h.words;
    [v->changes addObjectsFromArray:v->saved.allKeys];
    v->surface=data;v->intervals=spans;v->intersect=pipeline;
    vistaLoadPlants(v,dev,lib);
}

static void vistaSetSurface(VistaState* v,VistaFrame* frame){
    // Normally a geometric registration is required. A private replay
    // may supply the existing explicit camera cue instead. Its route
    // kind stays zero and cannot be counted as measured gameplay.
    if(!v->surface||v->coarseOnly||!v->anchored||!v->automatic||
       (!v->relocalized&&!v->anchorSerial)||v->explore)return;
    int x=(int)floorf(frame->now.eye.x/16.f),z=(int)floorf(frame->now.eye.z/16.f);
    if(x<frame->grid.x||z<frame->grid.y||x>=frame->grid.x+frame->grid.z||z>=frame->grid.y+frame->grid.w)return;
    frame->counts.z|=256u;
    if(v->volumes){
        frame->counts.z|=1024u;
        if(v->volumes->profiled)frame->counts.z|=2048u;
        if(v->volumes->catalog)frame->counts.z|=4096u;
        if(v->volumes->lookup.encoded)frame->counts.z|=16384u;
    }
    if(x>=v->solidBox.x&&z>=v->solidBox.y&&x<=v->solidBox.z&&z<=v->solidBox.w)
        frame->counts.z|=512u;
}
