// No saved world is needed. Compare every child pixel with a known
// input. Include changed UI, missing coverage, a depth step, sky,
// water and clipping at both ends of the output color range.
#define BL_TEST 0
#define BL_VISTA 1
#define BL_CAPTURE 1
#define BL_FINAL_MATERIAL 1
#import "Output.m"
#include "../renderer/light/Light.m"
#define CHECK_PIXEL(x) do{ if(!(x)){fprintf(stderr,"Material check failed at %d\n",__LINE__);exit(1);} }while(0)
typedef _Float16 Real4[4];
typedef uint8_t RGB8[4];
enum { W=1280,H=720 };

static id<MTLTexture> uploadImage(id<MTLDevice> gpu,NSUInteger w,NSUInteger h,
                              MTLPixelFormat fmt,const void* bytes,NSUInteger stride){
    MTLTextureDescriptor* t=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    t.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
    t.storageMode=MTLStorageModeShared;
    id<MTLTexture> result=[gpu newTextureWithDescriptor:t];
    CHECK_PIXEL(result);
    if(bytes)[result replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:bytes bytesPerRow:w*stride];
    return result;
}
// Each row pair advances a subpixel across black and white texels.
// Both paths see the same derivatives. Poison the adjoining tile blue.
static NSString* stripeSource(void){
    return @"kernel void isolatedTexel(texture2d<float> rgb [[texture(0)]],texture2d<float> g [[texture(1)]],"
            "texture2d<float> ink [[texture(2)]],constant Scene& s [[buffer(0)]],device float* out [[buffer(1)]],uint i [[thread_position_in_grid]]){"
            "uint2 q=uint2(i*3+1,1);"
            "out[i]=stableTexel(q,rgb.read(q),g.read(q),24.f,float2(18,3),rgb,g,s,ink).g;}"
            "fragment float4 stripeSample(float4 pos [[position]],texture2d<float> atlas [[texture(0)]]){"
            "float2 st=float2(pos.x*.8f+(floor(pos.y*.5f)-8.f)*.048f,7.f+.8f*fmod(pos.y,2.f));"
            "Point p;p.local=float3(st/16.f,0.f);p.uv=st/float2(32,16);"
            "float4 result=blockSample(p,atlas);"
            "constexpr sampler old(coord::normalized,filter::nearest);"
            // Contradict the opaque base alpha with a filtered gap.
            "p.surface=2u;p.relative=float3(0,0,10);"
            "bool keep=!cutoutHole(p,0.f,atlas);"
            "p.relative.z=80.f;bool hole=cutoutHole(p,0.f,atlas);"
            "p.surface=1u;bool solid=!cutoutHole(p,0.f,atlas);"
            "return float4(result.r,atlas.sample(old,p.uv,level(0)).r,result.b,float(keep&&hole&&solid));}";
}
static void testNear(id<MTLDevice> gpu,id<MTLLibrary> lib){
    V4 colors[54]={0},faces[54]={0};
    for(int i=0;i<18;i++){
        colors[i+18]=(V4){.2f,i%3==1?.4f:.3f,.2f,24.f};
        faces[i+18]=(V4){0,0,.2f,1.5f};
    }
    colors[22].w=19.f;
    faces[25].w=3.f;
    faces[29].y=1.f;
    colors[32].y=.4f;
    faces[33].w=2.f;
    Params s={0};s.view=s.projection=matrix_identity_float4x4;
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> e=[cmd computeCommandEncoder];
    id<MTLBuffer> r=[gpu newBufferWithLength:24 options:MTLResourceStorageModeShared];
    [e setComputePipelineState:vistaKernel(gpu,lib,@"isolatedTexel")];
    [e setTexture:uploadImage(gpu,18,3,MTLPixelFormatRGBA32Float,colors,sizeof(V4)) atIndex:0];
    [e setTexture:uploadImage(gpu,18,3,MTLPixelFormatRGBA32Float,faces,sizeof(V4)) atIndex:1];
    V4 empty={0};
    [e setTexture:uploadImage(gpu,1,1,MTLPixelFormatRGBA32Float,&empty,sizeof(V4)) atIndex:2];
    [e setBytes:&s length:sizeof(s) atIndex:0];[e setBuffer:r offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(6,1,1) threadsPerThreadgroup:MTLSizeMake(6,1,1)];
    [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
    CHECK_PIXEL(cmd.status==MTLCommandBufferStatusCompleted);
    const float* samples=r.contents;
    for(int i=0;i<6;i++)CHECK_PIXEL(fabsf(samples[i]-(i?.4f:.346f))<.001f);
    puts("Isolated texel suppressed. Depth step, glass, different plane, color edge and cutout boundary preserved.");
}
static void testStripes(id<MTLDevice> gpu,id<MTLLibrary> lib){
    RGB8 stripe[32*16],output[20*34];
    for(unsigned i=0;i<32*16;i++){
        stripe[i][0]=255*(i&1);stripe[i][1]=0;stripe[i][2]=(i&16)?255:0;stripe[i][3]=255;
    }
    id<MTLTexture> atlas=uploadImage(gpu,32,16,MTLPixelFormatRGBA8Unorm,stripe,4);
    MTLTextureDescriptor* d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                         width:20 height:34 mipmapped:NO];
    d.storageMode=MTLStorageModeShared;d.usage=MTLTextureUsageRenderTarget;
    id<MTLTexture> target=[gpu newTextureWithDescriptor:d];
    MTLRenderPipelineDescriptor* desc=[MTLRenderPipelineDescriptor new];
    desc.vertexFunction=[lib newFunctionWithName:@"blTriangle"];
    desc.fragmentFunction=[lib newFunctionWithName:@"stripeSample"];
    desc.colorAttachments[0].pixelFormat=target.pixelFormat;
    id<MTLRenderPipelineState> pipe=[gpu newRenderPipelineStateWithDescriptor:desc error:nil];
    CHECK_PIXEL(pipe&&target);
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    MTLRenderPassDescriptor* pass=[MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture=target;
    pass.colorAttachments[0].storeAction=MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e=[cmd renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pipe];[e setFragmentTexture:atlas atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
    CHECK_PIXEL(cmd.status==MTLCommandBufferStatusCompleted);
    [target getBytes:output bytesPerRow:80 fromRegion:MTLRegionMake2D(0,0,20,34) mipmapLevel:0];
    int peak=0,old=0;
    for(int i=0;i<20*34;i++){
        CHECK_PIXEL(!output[i][2]&&output[i][3]==255);
        if(i<40)continue;
        peak=MAX(peak,abs(output[i][0]-output[i-40][0]));
        old=MAX(old,abs(output[i][1]-output[i-40][1]));
    }
    printf("Stripe sweep peak %d -> %d, zero neighboring tile blue\n",old,peak);
    CHECK_PIXEL(old==255&&peak>=12&&peak<20);
}
// At the last row the center ray hits a vertical bank at z=8.
// The upper tap crosses a grass top at y=-2, visible in the row above.
// Its depth is 3.2. Neither a closer object nor glass can supply it.
static NSString* ledgeSource(void){
    return @"kernel void checkLedges(texture2d<float> raw [[texture(0)]],"
            "texture2d<float> g [[texture(1)]],depth2d<float> z [[texture(2)]],"
            "constant Scene& s [[buffer(0)]],device uint* out [[buffer(1)]],"
            "uint i [[thread_position_in_grid]]){"
            "float2 p=float2(3*i+1.25f,3.25f);"
            "float4 front=float4(.25f,.42f,.18f,i==1u?2.8f:3.2f);"
            "float4 rear=float4(.34f,.23f,.12f,8.f);"
            "float4 top=0.f,wall=0.f;"
            "uint2 first=0u,second=0u;"
            "bool a=ledgeFace(p,front,float2(18,4),raw,g,z,s,top,first);"
            "bool b=ledgeFace(p+.5f,rear,float2(18,4),raw,g,z,s,wall,second);"
            "out[i]=uint(a&&top.y==1.f&&all(first==uint2(3*i+1,2)))+"
                   "2u*uint(b&&wall.y==0.f&&all(second==uint2(3*i+1,3)));}";
}
static void testLedges(id<MTLDevice> gpu,id<MTLLibrary> lib){
    enum { X=18,Y=4 };
    V4 rgb[X*Y]={0},faces[X*Y]={0};
    for(int i=0;i<6;i++){
        unsigned k=2*X+3*i+1;
        rgb[k]=(V4){.25f,.42f,.18f,8};
        faces[k]=(V4){0,1,0,1.5f};
        rgb[k+X]=(V4){.295f,.325f,.15f,3.2f};
        faces[k+X]=(V4){0,0,0,1.5f};
        if(i==2)rgb[k].x=.85f;
        if(i==3)faces[k].w=3.f;
        if(i==4)faces[k].w=0.f;
        if(i==5)faces[k].w=2.f;
    }
    id<MTLTexture> raw=uploadImage(gpu,X,Y,MTLPixelFormatRGBA32Float,rgb,sizeof(V4));
    id<MTLTexture> g=uploadImage(gpu,X,Y,MTLPixelFormatRGBA32Float,faces,sizeof(V4));
    id<MTLTexture> z=image(gpu,MTLPixelFormatDepth32Float,X,Y,MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead);
    MTLRenderPassDescriptor* pass=[MTLRenderPassDescriptor renderPassDescriptor];
    pass.depthAttachment.texture=z;pass.depthAttachment.clearDepth=.5;
    pass.depthAttachment.loadAction=MTLLoadActionClear;pass.depthAttachment.storeAction=MTLStoreActionStore;
    Params s={0};
    s.view=s.projection=matrix_identity_float4x4;
    s.projection.columns[2].z=0;s.projection.columns[3].z=4;
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    [[cmd renderCommandEncoderWithDescriptor:pass] endEncoding];
    id<MTLBuffer> result=[gpu newBufferWithLength:6*sizeof(unsigned) options:MTLResourceStorageModeShared];
    id<MTLComputeCommandEncoder> e=[cmd computeCommandEncoder];
    id<MTLComputePipelineState> pipeline=vistaKernel(gpu,lib,@"checkLedges");
    CHECK_PIXEL(result&&pipeline&&z);
    [e setComputePipelineState:pipeline];
    [e setTexture:raw atIndex:0];[e setTexture:g atIndex:1];[e setTexture:z atIndex:2];
    [e setBytes:&s length:sizeof(s) atIndex:0];[e setBuffer:result offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(6,1,1) threadsPerThreadgroup:MTLSizeMake(6,1,1)];
    [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
    CHECK_PIXEL(cmd.status==MTLCommandBufferStatusCompleted);
    const unsigned* samples=result.contents;
    for(int i=0;i<6;i++)CHECK_PIXEL(samples[i]==((i==0||i==5)?3u:2u));
    puts("Grass and cutout taps matched. Closer object, wrong color, glass and empty gap rejected.");
}
static void testMirror(id<MTLDevice> gpu,id<MTLLibrary> lib){
    LightResources *resources=[LightResources new];
    resources->planMirror=vistaKernel(gpu,lib,@"blPlanMirror");
    resources->checkMirror=vistaKernel(gpu,lib,@"blCheckMirror");
    resources->choice=[gpu newBufferWithLength:256 options:MTLResourceStorageModeShared];
    CHECK_PIXEL(resources->planMirror&&resources->checkMirror&&resources->choice);
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    // Non-aligned dimensions include a partial SIMD group and one changed bit.
    enum {X=139,Y=73};
    uint16_t pixels[X*Y*4]={0};
    pixels[3]=pixels[4*X*Y-1]=0x3c00;
    id<MTLTexture> control=uploadImage(gpu,X,Y,MTLPixelFormatRGBA16Float,pixels,8);
    pixels[193]=0x3c00;
    resources->reflected=uploadImage(gpu,X,Y,MTLPixelFormatRGBA16Float,pixels,8);
    for(int i=0;i<4;i++)@autoreleasepool{
        uint32_t* choice=resources->choice.contents;
        choice[0]=i&1?17:UINT32_MAX;
        choice[1]=i&2?512:UINT32_MAX;
        unsigned expected=i&2?2:i&1;
        LightPass* p=[LightPass new];
        p->command=[queue commandBuffer];
        p->draws=i?MaxDraws-1:1;
        p->counts[BLTranslucent]=1;
        p->batches=calloc(p->draws,sizeof(Batch));
        CHECK_PIXEL(p->batches&&p->command);
        for(int j=0;j<p->draws;j++)p->batches[j].count=3*(j+1);
        id<MTLComputeCommandEncoder> enc=[p->command computeCommandEncoder];
        planMirror(p,resources,enc);
        [enc endEncoding];
        checkMirror(p,resources,control);
        [p->command commit];[p->command waitUntilCompleted];
        CHECK_PIXEL(p->command.status==MTLCommandBufferStatusCompleted&&p->mirrorPlan&&p->mirrorAudit);
        const MTLDrawIndexedPrimitivesIndirectArguments* args=p->mirrorPlan.contents;
        for(int j=0;j<p->draws;j++){
            CHECK_PIXEL(args[j].instanceCount==expected&&args[j].indexCount==p->batches[j].count&&
                        !args[j].baseVertex&&!args[j].baseInstance&&!args[j].indexStart);
        }
        const unsigned* data=p->mirrorAudit.contents;
        CHECK_PIXEL(data[0]==X*Y&&data[1]==1&&data[2]==2&&data[3]==expected);
    }
    printf("Mirror plans: %d indexed draws over four medium states, all changed samples detected\n",1+3*(MaxDraws-1));
}
// Render real indexed draws through the production mirror pipeline.
// The two planes sit on opposite sides of the immersed water level.
// Test the two hemispheres independently so an empty draw cannot pass.
static void drawMirrors(id<MTLDevice> gpu,id<MTLLibrary> lib){
    enum {X=320,Y=180,Row=8*X};
    LightResources* r=[LightResources new];
    id<MTLCommandQueue> q=[gpu newCommandQueue];
    r->mirrorPSO=newPSO(gpu,lib,@"blMirror",@"blMirrorColor",MTLPixelFormatRGBA16Float,MTLPixelFormatDepth32Float,1);
    r->planMirror=vistaKernel(gpu,lib,@"blPlanMirror");
    r->checkMirror=vistaKernel(gpu,lib,@"blCheckMirror");
    r->choice=[gpu newBufferWithLength:256 options:MTLResourceStorageModeShared];
    MTLDepthStencilDescriptor* depth=[MTLDepthStencilDescriptor new];
    depth.depthWriteEnabled=YES;depth.depthCompareFunction=MTLCompareFunctionLess;
    r->depthState=[gpu newDepthStencilStateWithDescriptor:depth];
    MTLTextureUsage usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
    r->shadow=image(gpu,MTLPixelFormatDepth32Float,32,32,usage);
    r->reflected=image(gpu,MTLPixelFormatRGBA16Float,X,Y,usage);
    r->refDepth=image(gpu,MTLPixelFormatDepth32Float,X,Y,MTLTextureUsageRenderTarget);
    CHECK_PIXEL(q&&r->mirrorPSO&&r->choice&&r->reflected&&r->refDepth&&r->shadow&&r->depthState);
    const RGB8 dye={191,204,97,255};
    id<MTLTexture> atlas=uploadImage(gpu,1,1,MTLPixelFormatRGBA8Unorm,&dye,4);
    id<MTLBuffer> readback=[gpu newBufferWithLength:Row*Y options:MTLResourceStorageModeShared];
    id<MTLBuffer> vertices=[gpu newBufferWithLength:256 options:MTLResourceStorageModeShared];
    CHECK_PIXEL(vertices&&readback);
    for(int i=0;i<8;i++){
        uint8_t* d=(uint8_t*)vertices.contents+20*(1+i);
        Real4 pt={i&1?.8f:-.8f,i>=4?-.25f:2.f,i&2?.8f:-.8f,0.f};
        memcpy(d,pt,8);
        memset(d+8,255,4);memset(d+12,0,6);d[18]=0x1f;
    }
    Params scene={0};
    scene.view=matrix_identity_float4x4;
    scene.projection.columns[0]=(V4){1,0,0,0};
    scene.projection.columns[1]=(V4){0,0,.1f,0};
    scene.projection.columns[2]=(V4){0,1,0,0};
    scene.projection.columns[3]=(V4){0,0,.5f,1};
    scene.right=(V4){.12,0,0,.5};
    scene.up=(V4){0,0,.12,.5};
    scene.sun=(V4){0,1,0,1};
    scene.frame=(V4){X,Y,1,1};
    for(int wide=0;wide<2;wide++)for(int state=0;state<4;state++)@autoreleasepool{
        uint32_t* choice=r->choice.contents;
        choice[0]=state&1?32768:UINT32_MAX;
        choice[1]=state&2?4096:UINT32_MAX;
        LightPass* p=[LightPass new];
        p->command=[q commandBuffer];
        p->finished=[gpu newFence];p->atlas=atlas;
        p->draws=2;p->counts[BLTranslucent]=1;
        p->batches=calloc(p->draws,sizeof(Batch));
        const uint32_t quad[]={0,1,2,2,1,3};
        id<MTLBuffer> idx=[gpu newBufferWithLength:64 options:MTLResourceStorageModeShared];
        CHECK_PIXEL(idx&&p->batches&&p->finished&&p->command);
        for(int j=0;j<6;j++){
            if(wide)((uint32_t*)idx.contents)[j+2]=quad[j];
            else ((uint16_t*)idx.contents)[j+4]=(uint16_t)quad[j];
        }
        for(int i=0;i<2;i++)p->batches[i]=(Batch){.vertices=vertices,.indices=idx,.vertexOffset=20+80*i,
            .vertexCount=4,.indexOffset=8,.count=6,.type=wide?MTLIndexTypeUInt32:MTLIndexTypeUInt16,
            .surface=i?BLLeaves:BLOpaque};
        MTLRenderPassDescriptor* pass=[MTLRenderPassDescriptor renderPassDescriptor];
        pass.depthAttachment.texture=r->shadow;
        pass.depthAttachment.loadAction=MTLLoadActionClear;pass.depthAttachment.clearDepth=1;
        pass.depthAttachment.storeAction=MTLStoreActionStore;
        id<MTLRenderCommandEncoder> blank=[p->command renderCommandEncoderWithDescriptor:pass];
        [blank updateFence:p->finished afterStages:MTLRenderStageFragment];[blank endEncoding];
        id<MTLComputeCommandEncoder> plan=[p->command computeCommandEncoder];
        planMirror(p,r,plan);[plan endEncoding];
        CHECK_PIXEL(p->mirrorPlan&&geometryPass(p,r,scene,MirrorReference));
        id<MTLBlitCommandEncoder> copy=[p->command blitCommandEncoder];
        id<MTLTexture> old=vistaFieldCopy(r->reflected,copy);
        [copy endEncoding];
        CHECK_PIXEL(old&&geometryPass(p,r,scene,MirrorPass));
        checkMirror(p,r,old);
        copy=[p->command blitCommandEncoder];
        [copy copyFromTexture:r->reflected sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                    sourceSize:MTLSizeMake(X,Y,1) toBuffer:readback destinationOffset:0
                    destinationBytesPerRow:Row destinationBytesPerImage:Row*Y];
        [copy endEncoding];[p->command commit];[p->command waitUntilCompleted];
        CHECK_PIXEL(p->command.status==MTLCommandBufferStatusCompleted&&p->mirrorAudit);
        unsigned half[2]={0};
        const uint16_t* pixels=readback.contents;
        for(int k=0;k<X*Y;k++)half[(k%X)>=X/2]+=pixels[4*k+3]!=0;
        const unsigned* n=p->mirrorAudit.contents;
        CHECK_PIXEL(n[0]==X*Y&&!n[1]&&n[2]==half[0]+half[1]&&n[3]==(state>=2?2u:(unsigned)state));
        CHECK_PIXEL(state?(half[0]>100&&half[1]>100):!n[2]);
        printf("Mirror draw %u-bit state %d, covered %u + %u, %u differences\n",wide?32:16,state,half[0],half[1],n[1]);
    }
}
// Move a fence by half a pixel per draw. The first two bands represent
// submitted geometry and the horizon. A third changes depth each frame.
static void checkTemporal(id<MTLDevice> gpu,id<MTLLibrary> lib){
    enum { SX=64,SY=28,N=SX*SY };
    Real4 live[N]={},geom[N]={},field[N]={},readback[N]={};
    RGB8 frame[N]={};
    id<MTLTexture> history[2];
    for(int i=0;i<2;i++)history[i]=uploadImage(gpu,SX,SY,MTLPixelFormatRGBA16Float,NULL,0);
    id<MTLComputePipelineState> pipeline=vistaKernel(gpu,lib,@"blStableTerrain");
    id<MTLRenderPipelineState> publish=newPSO(gpu,lib,@"blTriangle",@"blPublish",MTLPixelFormatRGBA8Unorm,0,4);
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    CHECK_PIXEL(pipeline&&publish&&queue);
    double before=0,after=0;
    int n=0;
    for(unsigned i=0;i<28;i++)@autoreleasepool{
        for(unsigned j=0;j<N;j++){
            unsigned y=j/SX,x=j%SX;
            live[j][3]=y<5?512:y<11?32:y<16?(i&1?32:24):y<21?18:600;
            geom[j][3]=y<5?0:y<16?1:y<21?4:0;
            field[j][3]=y<5?32:0;
            unsigned value=(x+(i/2))%2?178:78;
            if(i==25)value=32;
            frame[j][0]=value;frame[j][1]=128;frame[j][2]=128;frame[j][3]=255;
        }
        VistaView view={{0,0,0,1},{0,0,-1,1},{1,0,0,1},{0,1,0,1}};
        VistaView views[2]={view,view};
        views[0].eye.x=.5f;
        unsigned valid=i!=0&&i!=24;
        unsigned medium[2]={0,i==26?0:UINT32_MAX};
        id<MTLTexture> src=uploadImage(gpu,SX,SY,MTLPixelFormatRGBA8Unorm,frame,sizeof(RGB8));
        id<MTLTexture> raw=uploadImage(gpu,SX,SY,MTLPixelFormatRGBA16Float,live,sizeof(Real4));
        id<MTLTexture> g=uploadImage(gpu,SX,SY,MTLPixelFormatRGBA16Float,geom,sizeof(Real4));
        id<MTLTexture> far=uploadImage(gpu,SX,SY,MTLPixelFormatRGBA16Float,field,sizeof(Real4));
        id<MTLCommandBuffer> cmd=queue.commandBuffer;
        id<MTLComputeCommandEncoder> e=cmd.computeCommandEncoder;
        [e setComputePipelineState:pipeline];[e setTexture:src atIndex:0];
        [e setTexture:raw atIndex:1];[e setTexture:g atIndex:2];[e setTexture:far atIndex:3];
        [e setTexture:history[(i+1)%2] atIndex:4];[e setTexture:history[i%2] atIndex:5];
        [e setBytes:views length:sizeof(views) atIndex:0];[e setBytes:&valid length:4 atIndex:1];
        [e setBytes:medium length:sizeof(medium) atIndex:2];
        [e dispatchThreads:MTLSizeMake(SX,SY,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
        [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
        CHECK_PIXEL(cmd.status==MTLCommandBufferStatusCompleted);
        [history[i%2] getBytes:readback bytesPerRow:SX*sizeof(Real4) fromRegion:MTLRegionMake2D(0,0,SX,SY) mipmapLevel:0];
        for(int y=2;y<SY-2;y++)for(int x=4;x<SX-4;x++){
            unsigned j=y*SX+x;
            int shown=(int)roundf(readback[j][0]*255.f),input=frame[j][0];
            if(!valid||y>=11||i>=25)CHECK_PIXEL(shown==input);
            if(i==26||y>=16)CHECK_PIXEL(readback[j][3]==0);
            if(y<11&&i>2&&i<24){
                before+=abs(input-128);after+=abs(shown-128);n++;
            }
        }
    }
    CHECK_PIXEL(n>0&&after<.3*before);
    printf("Moving fence alias error %.2f -> %.2f. Sky, water, cut, edits and disocclusion unchanged.\n",before/n,after/n);
}

static void testPattern(id<MTLDevice> gpu,MTLPixelFormat fmt,int samples,unsigned width,unsigned height,BOOL useMap){
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    RGB8* basis=calloc(width*height,sizeof(*basis));
    RGB8* overlay=calloc(width*height,sizeof(*overlay));
    RGB8* pigment=calloc(4*W*H,sizeof(*pigment));
    RGB8* rgb=calloc(4*W*H,sizeof(*rgb));
    RGB8* received=calloc(4*W*H,sizeof(*received));
    Real4* observed=calloc(width*height,sizeof(*observed));
    Real4* normal=calloc(width*height,sizeof(*normal));
    CHECK_PIXEL(queue&&basis&&overlay&&pigment&&rgb&&received&&observed&&normal);
    for(unsigned row=0;row<height;row++)for(unsigned col=0;col<width;col++){
        int i=row*width+col;
        unsigned x=col*W/width,y=row*H/height;
        observed[i][3]=y>=600?13:7;
        normal[i][3]=x<150?0:(x<300?4:(y<200?2:1));
        if(width!=W&&x==961)normal[i][1]=1;
        for(int c=0;c<4;c++){
            basis[i][c]=c==3?255:(c+1)*43;
            overlay[i][c]=basis[i][c];
        }
        if(x>=405&&x<911&&y>=313&&y<493)overlay[i][1]+=1;
        // A one-pixel overlay on the far edge of the footprint must
        // be protected even if the native center is unchanged.
        if(width!=W&&col==width/3&&y<300)overlay[i][0]+=1;
    }
    for(unsigned y=0;y<H;y++)for(unsigned x=0;x<W;x++){
        int i=y*W+x;
        for(unsigned k=0;k<4;k++){
            unsigned j=(y*2+(k>>1))*2*W+x*2+(k&1);
            for(unsigned c=0;c<3;c++){
                unsigned lane=fmt==MTLPixelFormatBGRA8Unorm?2-c:c;
                rgb[j][lane]=x<1000?basis[0][c]:(i*23+j*37+c*19)%256;
                pigment[j][c]=(k==1||k==3)?151:59;
            }
            rgb[j][3]=(i+k)%256;
            pigment[j][3]=(y>=511&&y<529&&k==2)?0:97;
        }
    }
    if(useMap){
        for(unsigned row=0;row<height;row++)for(unsigned col=0;col<width;col++){
            unsigned at=row*width+col;
            for(unsigned lane=0;lane<3;lane++)pigment[at][lane]=(col&1)?151:59;
            pigment[at][3]=row*H/height>=511&&row*H/height<529?0:97;
        }
    }
    id<MTLTexture> world=uploadImage(gpu,width,height,MTLPixelFormatRGBA8Unorm,basis,sizeof(*basis));
    id<MTLTexture> input=uploadImage(gpu,width,height,MTLPixelFormatRGBA8Unorm,overlay,sizeof(*overlay));
    id<MTLTexture> base=uploadImage(gpu,2*W,2*H,fmt,rgb,sizeof(*rgb));
    id<MTLTexture> target=uploadImage(gpu,2*W,2*H,fmt,NULL,0);
    id<MTLTexture> raw=uploadImage(gpu,width,height,MTLPixelFormatRGBA16Float,observed,sizeof(*observed));
    id<MTLTexture> g=uploadImage(gpu,width,height,MTLPixelFormatRGBA16Float,normal,sizeof(*normal));
    NSError* error=nil;
    MTLCompileOptions* options=[MTLCompileOptions new];
    options.mathMode=MTLMathModeSafe;
    options.preprocessorMacros=@{@"BL_SAMPLES":@(samples),@"BL_DIAGNOSTIC":@1};
    NSString* source=[NSString stringWithUTF8String:BLShader];
    if(samples==2)source=[[source stringByAppendingString:ledgeSource()] stringByAppendingString:stripeSource()];
    id<MTLLibrary> lib=[gpu newLibraryWithSource:source options:options error:&error];
    if(!lib)fprintf(stderr,"Surface compile %.512s\n",error.localizedDescription.UTF8String);
    CHECK_PIXEL(lib);
    if(samples==2&&width==W){testLedges(gpu,lib);testStripes(gpu,lib);testNear(gpu,lib);}
    if(samples==4)checkTemporal(gpu,lib);
    if(samples==1){testMirror(gpu,lib);drawMirrors(gpu,lib);}
    BLDetail* d=makeFineSurface(gpu,lib,samples,width,height);
    CHECK_PIXEL(d&&d->world.width==width&&d->world.height==height);
    CHECK_PIXEL((d->terrain!=nil)==(width==W&&height==H));
    d->fine=uploadImage(gpu,useMap?width:2*W,useMap?height:2*H,MTLPixelFormatRGBA8Unorm,pigment,sizeof(*pigment));
    id<MTLBuffer> stats=[gpu newBufferWithLength:32 options:MTLResourceStorageModeShared];
    CHECK_PIXEL(stats);
    memset(stats.contents,0,32);
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    CHECK_PIXEL(!applyMaterial(cmd,d,g,raw,input,world,base,base,nil));
    CHECK_PIXEL(!applyMaterial(cmd,d,g,raw,base,world,base,target,nil));
    CHECK_PIXEL(applyMaterial(cmd,d,g,raw,input,world,base,target,stats));
    [cmd commit];[cmd waitUntilCompleted];
    CHECK_PIXEL(cmd.status==MTLCommandBufferStatusCompleted);
    [target getBytes:received bytesPerRow:W*2*sizeof(*received) fromRegion:MTLRegionMake2D(0,0,W*2,H*2) mipmapLevel:0];
    const unsigned* count=stats.contents;
    unsigned changed=0,blocked=0,equal=0,ui=0;
    for(unsigned y=0;y<H;y++)for(unsigned x=0;x<W;x++){
        unsigned x0=(unsigned)floor((x+.25)*width/W),x1=(unsigned)floor((x+.75)*width/W);
        unsigned y0=(unsigned)floor((y+.25)*height/H),y1=(unsigned)floor((y+.75)*height/H);
        unsigned center=(unsigned)floor((y+.5)*height/H)*width+(unsigned)floor((x+.5)*width/W);
        equal+=!memcmp(overlay[center],basis[center],3);
        bool edge=!x0||!y0||x1+1>=width||y1+1>=height;
        if(!edge)for(unsigned a=y0-1;a<=y1+1;a++)for(unsigned b=x0-1;b<=x1+1;b++)
            edge|=!!memcmp(overlay[a*width+b],basis[a*width+b],3);
        ui+=edge;
        bool protect=edge||(!useMap&&y>=511&&y<529)||(useMap&&x0==x1);
        for(unsigned a=y0;a<=y1;a++)for(unsigned b=x0;b<=x1;b++){
            unsigned at=a*width+b;
            if(useMap&&!pigment[at][3])protect=true;
            protect|=normal[at][3]<1||normal[at][3]>=3||observed[at][3]!=7||
                     normal[at][1]!=normal[center][1]||normal[at][3]!=normal[center][3];
        }
        int sum[3]={};
        bool modified=false;
        for(unsigned k=0;k<4;k++){
            unsigned j=(y*2+(k>>1))*2*W+x*2+(k&1);
            for(int c=0;c<3;c++){
                int delta=(int)received[j][c]-rgb[j][c];
                CHECK_PIXEL(abs(delta)<=33);
                sum[c]+=delta;
                modified|=delta!=0;
                if(!protect&&x<1000)CHECK_PIXEL(((k&1)^(useMap&&(x0&1)))?delta>0:delta<0);
            }
            CHECK_PIXEL(received[j][3]==rgb[j][3]);
        }
        CHECK_PIXEL(!sum[0]&&!sum[1]&&!sum[2]);
        if(protect){CHECK_PIXEL(!modified);blocked++;}
        else changed+=modified;
    }
    CHECK_PIXEL(changed>(useMap?250000:400000)&&count[3]==changed&&!count[4]);
    CHECK_PIXEL(count[0]==equal&&count[7]==ui);
    if(width==W)CHECK_PIXEL(equal==W*H-506*180);
    printf("Source %u x %u, %u interface exclusions, %s. ",width,height,ui,useMap?"shared":"redrawn");
    printf("Surface %lu format, %d samples, %u changes, %u protected groups, all sums and alpha exact\n",
           (unsigned long)fmt,samples,changed,blocked);
    free(basis);free(overlay);free(pigment);free(rgb);free(received);free(observed);free(normal);
}
int main(void){
    id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    CHECK_PIXEL(gpu);
    for(int n=1;n<=4;n*=2)@autoreleasepool{
        testPattern(gpu,n==1?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm,n,W,H,NO);
    }
    @autoreleasepool{testPattern(gpu,MTLPixelFormatBGRA8Unorm,2,1683,944,NO);}
    @autoreleasepool{testPattern(gpu,MTLPixelFormatBGRA8Unorm,2,1683,944,YES);}
    @autoreleasepool{testPattern(gpu,MTLPixelFormatRGBA8Unorm,2,1920,1080,NO);}
    @autoreleasepool{testPattern(gpu,MTLPixelFormatRGBA8Unorm,2,1920,1080,YES);}
    return 0;
}
