// A cutout one block below clear water and a two-color bottom at
// three blocks. Test the real client vertex decoder, triangle reorder,
// texture interpolation, intersection and displacement through water.
#define BL_TEST 0
#define BL_CAPTURE 1
#define BL_VISTA 1
#include "../renderer/light/Light.m"
#define ENSURE(x) do{if(!(x)){fprintf(stderr,"Ray water check failed at %d\n",__LINE__);exit(1);}}while(0)
enum { W=96,H=64 };
typedef _Float16 Pixel[4];
typedef struct { _Float16 x,y,z,pad; uint8_t tint[4]; uint16_t u,v; uint8_t hole[2],light,end; } Vertex;
static_assert(sizeof(Vertex)==20,"test vertex size");

static id<MTLTexture> surfaceData(id<MTLDevice> gpu,MTLPixelFormat fmt,unsigned w,unsigned h,
                                   const void* content,NSUInteger pitch){
    MTLTextureDescriptor* d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
        width:w height:h mipmapped:NO];
    d.storageMode=MTLStorageModeShared;d.usage=MTLTextureUsageShaderRead;
    id<MTLTexture> t=[gpu newTextureWithDescriptor:d];
    ENSURE(t);
    [t replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:content bytesPerRow:pitch];
    return t;
}
static void trial(id<MTLCommandQueue> queue,id<MTLLibrary> lib,BOOL paged,V3 shift,int control){
    BOOL thin=control==3;
    BOOL negative=control==1||control==2;
    id<MTLDevice> dev=queue.device;
    VistaState* v=[VistaState new];
    v->allowRays=YES;v->refittable=YES;
    v->fillSlots=vistaKernel(dev,lib,@"vistaFillSlots");
    v->gather=vistaKernel(dev,lib,@"vistaTriangles");
    v->throughWater=vistaKernel(dev,lib,@"vistaThroughWater");
    ENSURE(v->fillSlots&&v->gather&&v->throughWater);
    LightPass* p=[LightPass new];
    p->command=queue.commandBuffer;
    p->color=image(dev,MTLPixelFormatRGBA8Unorm,W,H,MTLTextureUsageRenderTarget);
    p->projected=image(dev,MTLPixelFormatDepth32Float,W,H,MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead);
    MTLRenderPassDescriptor* desc=[MTLRenderPassDescriptor renderPassDescriptor];
    desc.depthAttachment.texture=p->projected;
    desc.depthAttachment.loadAction=MTLLoadActionClear;
    desc.depthAttachment.storeAction=MTLStoreActionStore;
    desc.depthAttachment.clearDepth=.5;
    id<MTLRenderCommandEncoder> clear=[p->command renderCommandEncoderWithDescriptor:desc];
    [clear endEncoding];
    p->projection.columns[3].z=1.f; // z = 1 / 0.5
    p->counts[BLTranslucent]=1;p->checkView=YES;
    p->waveSun=(V4){0,1,0,1};
    p->medium=[dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    uint32_t* state=p->medium.contents;
    state[0]=32768-2*64;state[1]=control==1?4096u:UINT32_MAX;
    uint8_t atlas[8][8][4]={0};
    for(int j=0;j<8;j++)for(int i=0;i<8;i++){
        if(j<4&&i>=4)continue;
        atlas[j][i][j<4?1:i<4?0:2]=255;
        atlas[j][i][3]=255;
    }
    p->atlas=surfaceData(dev,MTLPixelFormatRGBA8Unorm,8,8,atlas,sizeof(atlas[0]));
    static Pixel source[H][W]={0};
    for(int j=0;j<H;j++)for(int i=0;i<W;i++)source[j][i][3]=4.5f;
    id<MTLTexture> normals=surfaceData(dev,MTLPixelFormatRGBA16Float,W,H,source,sizeof(source[0]));
    for(int j=0;j<H;j++)for(int i=0;i<W;i++)source[j][i][3]=control==2?1.f:8.f;
    id<MTLTexture> raw=surfaceData(dev,MTLPixelFormatRGBA16Float,W,H,source,sizeof(source[0]));
    _Float16 zero[2]={0};
    p->waveSlope=surfaceData(dev,MTLPixelFormatRG16Float,1,1,zero,sizeof(zero));
    MTLTextureDescriptor* volume=[MTLTextureDescriptor new];
    volume.textureType=MTLTextureType3D;volume.pixelFormat=MTLPixelFormatR16Float;
    volume.storageMode=MTLStorageModeShared;volume.usage=MTLTextureUsageShaderRead;
    volume.width=volume.height=volume.depth=1;
    p->waveFlux=[dev newTextureWithDescriptor:volume];
    _Float16 one=1;
    [p->waveFlux replaceRegion:MTLRegionMake3D(0,0,0,1,1,1) mipmapLevel:0 slice:0
              withBytes:&one bytesPerRow:2 bytesPerImage:2];
    v->frame.now=(VistaView){{0,0,0,2},{0,-1,0,.53f},{1,0,0,.77f},{0,0,-1,1}};
    v->frame.sample=(V4){0,0,1.f/W,1.f/H};
    Vertex input[8]={0};
    uint16_t indices[12]={0,1,2,2,1,3,4,5,6,6,5,7};
    for(int layer=0;layer<2;layer++)for(int i=0;i<4;i++){
        int x=(i&1)?6:-6,z=(i&2)?6:-6;
        Vertex* t=input+4*layer+i;
        t->x=x;t->z=z;t->y=layer&&!thin?-3:-5;
        memset(t->tint,255,4);t->light=15;
        t->u=16384+2048*(layer?x:z);t->v=layer?8192:24576;
    }
    id<MTLBuffer> vb=[dev newBufferWithBytes:input length:sizeof(input) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ib=[dev newBufferWithBytes:indices length:sizeof(indices) options:MTLResourceStorageModeShared];
    id<MTLBuffer> rawOutput=[dev newBufferWithLength:12*16 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> positions=[dev newBufferWithLength:12*16 options:MTLResourceStorageModePrivate];
    ENSURE(vistaWaterMaterials(v,p,12));
    id<MTLComputeCommandEncoder> e=p->command.computeCommandEncoder;
    [e setComputePipelineState:v->gather];
    [e setTexture:p->atlas atIndex:0];
    [e setBuffer:vb offset:0 atIndex:0];[e setBuffer:ib offset:0 atIndex:1];
    [e setBuffer:rawOutput offset:0 atIndex:2];[e setBuffer:rawOutput offset:0 atIndex:4];
    [e setBuffer:positions offset:0 atIndex:5];[e setBuffer:v->optical offset:0 atIndex:6];
    // Reverse the two batches in the ray tree only.
    for(unsigned j=0;j<2;j++){
        VistaSubmission job={{0,0,0,6*(1-j)},{8,6,j*6,1+j},{0,12*j,2,3u<<17}};
        // A sheet of seagrass 1/512 block above the floor. The old
        // .004 restart skipped the solid behind its transparent half.
        if(j&&thin)job.origin.y=1.f/512.f;
        [e setBytes:&job length:sizeof(job) atIndex:3];
        [e dispatchThreads:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(2,1,1)];
    }
    NSUInteger count=12;
    if(paged){
        VistaRayBatch jobs[2]={{0,0,0,2,6,0},{1,0,0,1,6,1}};
        positions=vistaPlace(v,e,positions,&count,jobs,2);
        ENSURE(positions&&count>=2*64*3);
    }
    [e endEncoding];
    v->rayVertices=12;
    ENSURE(vistaIndex(v,p,positions,count));
    v->camera=shift;v->frame.now.eye.xyz=shift;
    vistaRefract(v,p,normals,raw);
    ENSURE(v->waterImage&&v->waterImage==v->subsurface&&p->waterProbe);
    id<MTLBuffer> output=[dev newBufferWithLength:W*H*sizeof(Pixel) options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> read=p->command.blitCommandEncoder;
    [read copyFromTexture:v->waterImage sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
               sourceSize:MTLSizeMake(W,H,1) toBuffer:output destinationOffset:0
               destinationBytesPerRow:W*sizeof(Pixel) destinationBytesPerImage:W*H*sizeof(Pixel)];
    [read endEncoding];[p->command commit];[p->command waitUntilCompleted];
    ENSURE(p->command.status==MTLCommandBufferStatusCompleted);
    const Pixel* got=output.contents;
    unsigned counts[3]={0};
    double peak=0;
    for(int j=0;j<H;j++)for(int i=0;i<W;i++){
        const _Float16* color=got[j*W+i];
        if(negative){ENSURE(!color[0]&&!color[1]&&!color[2]&&!color[3]);continue;}
        double x=(2.*(i+.5)/W-1.)*.77,z=(2.*(j+.5)/H-1.)*.53;
        double scale=.75/sqrt(1.+x*x+z*z);
        double vertical=sqrt(1.-scale*scale*(x*x+z*z));
        double height=thin?3.-1./512.:1.;
        double u=2.*x+shift.x+height*x*scale/vertical;
        double w=2.*z+shift.z+3.*z*scale/vertical;
        int k=u<0.?1:w<0.?0:2;
        double range=(k==1?height:3.)/vertical;
        peak=fmax(peak,fabs(color[3]-range));
        ENSURE(color[k]>color[(k+1)%3]&&color[k]>color[(k+2)%3]);
        counts[k]++;
    }
    ENSURE(negative||(counts[0]&&counts[1]&&counts[2]&&peak<.0011));
    printf("Transmission %s offset %.2f/%.2f control %d, colors %u %u %u, peak range error %.6f\n",
           paged?"paged":"packed",shift.x,shift.z,control,counts[0],counts[1],counts[2],peak);
}
int main(){
    @autoreleasepool{
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        ENSURE(dev);
        if(!dev.supportsRaytracing){puts("No hardware rays for transmission test");return 0;}
        MTLCompileOptions* opt=[MTLCompileOptions new];
        opt.preprocessorMacros=@{@"HZ_RAYS":@1,@"HZ_CLIENT":@1,@"HZ_MID_SPAN":@(VMidSpan)};
        NSError* error=nil;
        id<MTLLibrary> program=[dev newLibraryWithSource:[NSString stringWithUTF8String:VistaShader] options:opt error:&error];
        if(!program)fprintf(stderr,"%.720s\n",error.localizedDescription.UTF8String);
        ENSURE(program);
        id<MTLCommandQueue> queue=[dev newCommandQueue];
        trial(queue,program,NO,(V3){0,0,0},0);
        trial(queue,program,YES,(V3){0,0,0},0);
        trial(queue,program,YES,(V3){.371f,0,-.26f},0);
        trial(queue,program,NO,(V3){0,0,0},1);
        trial(queue,program,YES,(V3){0,0,0},2);
        trial(queue,program,NO,(V3){0,0,0},3);
        trial(queue,program,YES,(V3){0,0,0},3);
    }
    return 0;
}
