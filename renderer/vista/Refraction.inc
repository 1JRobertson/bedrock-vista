// All material associations are private to the lighting acceleration
// structure. The renderer never stores the UVs in a proof or cache.
static BOOL vistaWaterMaterials(VistaState* v,LightPass* p,NSUInteger records){
    v->opticalCount=0;v->opticalSpans=nil;
    if(!v->throughWater||v->straight||!p->counts[BLTranslucent]||!v->allowRays||records%3)return NO;
    NSUInteger count=records/3,bytes=count*16;
    if(v->optical.length<bytes){
        NSUInteger size=MIN((VMaxRecords/3)*16,bytes+bytes/8);
        v->optical=[p->color.device newBufferWithLength:size options:MTLResourceStorageModePrivate];
    }
    if(!v->optical)return NO;
    v->opticalCount=(unsigned)count;
    return YES;
}
static void vistaRefract(VistaState* v,LightPass* p,id<MTLTexture> normal,id<MTLTexture> raw){
    if(!v->opticalCount||v->straight||!p->counts[BLTranslucent]||!p->waveSlope||!p->projected||
       !v->rayRecords||v->rayAtlas!=p->atlas||v->opticalCount!=v->rayVertices/3)return;
    BOOL pages=v->rayRecords==v->paged;
    if(pages&&(!v->opticalSpans||v->opticalSpans.length!=v->builtVertices/192*8))return;
    id<MTLDevice> dev=p->color.device;
    NSUInteger w=raw.width,h=raw.height;
    if(!v->waterImage)
        v->waterImage=image(dev,MTLPixelFormatRGBA16Float,w,h,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
    if(!v->waterImage)return;
    uint32_t stride=0;
    if(p->checkView){
        NSUInteger bytes=((w+7)/8)*((h+7)/8)*16;
        p->waterProbe=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if(p->waterProbe){memset(p->waterProbe.contents,0,bytes);stride=8;}
    }
    id<MTLComputeCommandEncoder> enc=blCompute(p,TWater);
    if(!enc)return;
    VistaFrame frame=v->frame;
    vistaSetSurface(v,&frame);
    BOOL surveyed=(frame.counts.z&1024u)&&frame.transit.w==0.f;
    struct {V4 shift,lens,sun;simd_uint4 count;} view={
        simd_make_float4(v->camera-v->rayView.eye.xyz,0.f),
        {p->projection.columns[3].z,p->projection.columns[2].z,p->waveAnchor.x,p->waveAnchor.y},
        p->waveSun,{v->opticalCount,pages?(uint32_t)(v->builtVertices/3):0,stride,(uint32_t)surveyed}
    };
    [enc setComputePipelineState:v->throughWater];
    [enc setBytes:&v->frame length:sizeof(v->frame) atIndex:0];
    [enc setBuffer:v->rayRecords offset:0 atIndex:1];
    [enc setAccelerationStructure:v->acceleration atBufferIndex:2];
    [enc setBytes:&view length:sizeof(view) atIndex:3];
    [enc setBuffer:p->medium offset:0 atIndex:4];
    [enc setBuffer:v->optical offset:0 atIndex:5];
    [enc setBuffer:pages?v->opticalSpans:v->optical offset:0 atIndex:6];
    [enc setBuffer:p->waterProbe?:p->medium offset:0 atIndex:7];
    [enc setTexture:normal atIndex:0];[enc setTexture:raw atIndex:1];
    [enc setTexture:p->projected atIndex:2];[enc setTexture:p->atlas atIndex:3];
    [enc setTexture:p->waveSlope atIndex:4];[enc setTexture:p->waveFlux atIndex:5];
    [enc setTexture:v->waterImage atIndex:6];
    [enc dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [enc endEncoding];
    v->subsurface=v->waterImage;
}
