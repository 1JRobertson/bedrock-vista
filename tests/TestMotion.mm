// Sweep the actual solid-block composition and shadow lookup across a
// controlled scene. Supply identical inputs to both renderer versions.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include "Shader.h"
#include "Vista.h"
#include "Format.h"
#define REQUIRE(x) do { if(!(x)){fprintf(stderr,"Motion check failed at %d\n",__LINE__);exit(1);} }while(0)
using RGBA=simd_float4;
static const char* test=R"metal(
struct MotionDepth { float depth [[depth(any)]]; };
fragment MotionDepth motionDepth(float4 p [[position]]){
    // Horizontal slab, low sun, and a vertical row of narrow casters.
    float z=.5f-(p.y/256.f-.5f)*13.f*sqrt(1.f-.38f*.38f)/(.38f*256.f);
    if(p.x>96.f&&p.x<160.f&&uint(p.x)%5==0)z-=.08f;
    return MotionDepth{z};
}
kernel void sweep(texture2d<float> raw [[texture(0)]],texture2d<float> g [[texture(1)]],
                  texture2d<float> bounce [[texture(2)]],texture2d<float> empty [[texture(3)]],
                  depth2d<float> shadow [[texture(4)]],constant Scene& s [[buffer(0)]],
                  device float4* result [[buffer(1)]],uint i [[thread_position_in_grid]]){
    uint2 q=uint2(i%256u,i/256u);
    float2 size=float2(256,64);
    float4 hit=raw.read(q);
    float4 face=g.read(q);
    float3 ray=cameraRay((float2(q)+.5f)/size,s);
    VistaBlend out=vistaBlend(float4(float2(q)+.5f,0,1),raw,g,hit.a,0.f,0.f,bounce,
                            0.f,s.sun,ray,empty,0.f,0.f,empty);
    float3 p=float3((float(q.x)-128.f)*13.f/1024.f,0,(float(q.y)-32.f)*.022f);
    float3 normal=float3(0,1,0);
#if PREVIOUS
    float sun=visible(p,normal,shadow,s);
#else
    float sun=solidSun(p,normal,shadow,s);
#endif
#if BL_DYE_FILTER
    float3 color=stableTexel(q,hit,face,hit.a,size,raw,g,s,empty);
#else
    float3 color=stableTexel(q,hit,face,hit.a,size,raw,g,s);
#endif
    result[i]=float4(out.gain.r,sun,color.g,hit.g);
}
#if BL_DYE_FILTER
kernel void fittedSweep(texture2d<float> raw [[texture(0)]],texture2d<float> g [[texture(1)]],
                        texture2d<float> pigment [[texture(2)]],constant Scene& s [[buffer(0)]],
                        device float4* result [[buffer(1)]],uint i [[thread_position_in_grid]]){
    uint2 q=uint2(i%256u,i/256u);
    float4 hit=raw.read(q);
    result[i]=float4(stableTexel(q,hit,g.read(q),hit.a,float2(256,64),raw,g,s,pigment),1);
}
#endif
#if !PREVIOUS
// Paired opaque and cutout submissions. Duplicate lighting probes
// on a vertical trunk, a stem, a pair of crossed quads and a leaf.
kernel void foliageTrial(device float4* result [[buffer(0)]], uint i [[thread_position_in_grid]]){
    uint batch=1u+(i&1u),kind=i>>1;
    float3 n=float3(0,0,1),p=float3(.5f,.2f,8.f);
    float3 tint=1.f,color=float3(.26f,.49f,.13f);
    if(kind==0u)p.z=8.375f;
    if(kind==1u)tint=float3(.2f,.58f,.19f);
    if(kind==2u)n=normalize(float3(-1,0,1));
    if(kind==3u)n=normalize(float3(1,0,1));
    if(kind==4u)color=float3(.32f,.18f,.1f);
    if(kind==5u){p.z=8.25f;color=float3(.26f,.32f,.37f);}
    if(kind==6u){n=float3(0,1,0);tint=color;}
    if(kind==7u){batch=3u;tint=color;}
    uint tag=vistaPlantTag(n,p,tint,color,batch);
    float encoded=float(half(float(tag)/255.f));
    uint k=vistaPlantKind(encoded,n);
    result[i]=float4(float(k),float(tag),float(vistaPlantKind(224.f/255.f,float3(1,0,0))),
                     float(vistaPlantKind(1.f,float3(1,0,0))));
    for(int j=0;j<64;j++){
        float t=.09817477f*float(j);
        float3 sun=normalize(float3(sin(t),.25f+.65f*abs(sin(t*2.f)),cos(t)));
        result[16u+uint(j)*16u+i]=float4(vistaShadowNormal(k,n,sun),vistaPlantSun(k,n,sun));
    }
}
// Each three-pixel tile has a single bright neighbor. Probe both edge
// orientations and cases where the adjacent color must stay separate.
kernel void stepTrial(texture2d<float> terrain [[texture(0)]], texture2d<float> raw [[texture(1)]],
                      texture2d<float> geometry [[texture(2)]], device float4* result [[buffer(0)]],
                      uint i [[thread_position_in_grid]]){
    uint2 q=uint2(3*i+1,1);
    float4 center=terrain.read(q);
    float3 color=vistaStepColor(q,center,center.w,.1f,terrain,raw,geometry);
    // The waterfall must take over before fog, but only for a matching
    // translucent water face in front of the opaque scene.
    float z=i==0?30.f:i==1?47.5f:90.f;
    float4 flow=float4(.1f,i==3?.3f:-.3f,.5f,-z);
    float weight=vistaWeight(flow,i==4?10.f:100.f,3.5f,i==5?z+2.f:z,
                             float3(0,0,1),raw,float4(0),terrain,q);
    result[i]=float4(color,weight);
}
#endif
)metal";
// Keep the resource layout identical to Scene up to the last constant.
struct Camera {simd_float4x4 projection,view;RGBA cloud,sun,right,up,tuning,frame,weather,offset[2],liquid,transit;};
static id<MTLTexture> grid(id<MTLDevice> gpu,int w,int h,const RGBA* input){
    auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:w height:h mipmapped:NO];
    d.storageMode=MTLStorageModeShared;d.usage=MTLTextureUsageShaderRead;
    auto t=[gpu newTextureWithDescriptor:d];REQUIRE(t);
    [t replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:input bytesPerRow:w*sizeof(RGBA)];
    return t;
}
static void steps(id<MTLDevice> gpu,id<MTLCommandQueue> queue,id<MTLLibrary> lib){
    constexpr int count=13,W=3*count,H=3;
    RGBA terrain[H*W],raw[H*W]={},geometry[H*W]={};
    for(int i=0;i<H*W;i++){
        terrain[i]=RGBA{.25f,.25f,.25f,90.f};
        raw[i].w=600.f;
    }
    for(int i=0;i<count;i++){
        int q=W+3*i+1,neighbor=q+(i==1?W:1);
        terrain[neighbor]=RGBA{.875f,.875f,.875f,92.f};
        switch(i){
            case 2: terrain[neighbor].w=90.f;break; // texture only
            case 3: terrain[neighbor].w=-92.f;break; // water
            case 4: raw[neighbor].w=8.f;break; // foreground
            case 5: geometry[neighbor].w=3.5f;break; // translucent
            case 6: terrain[q].w=30.f;break; // near
            case 7: terrain[q-1].w=88.f;break; // constant depth slope
            case 8: terrain[neighbor].w=310.f;break; // canopy in front of bright hill
            case 9: terrain[neighbor].w=53.f;break; // reverse occlusion
            case 10: terrain[neighbor].w=93.f;break; // range falloff
            case 11: terrain[neighbor].w=94.f;break;
            case 12: terrain[neighbor].w=94.5f;break;
        }
    }
    auto pipe=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stepTrial"] error:nil];
    auto out=[gpu newBufferWithLength:count*sizeof(RGBA) options:MTLResourceStorageModeShared];
    REQUIRE(pipe&&out);
    auto cmd=queue.commandBuffer;
    auto c=cmd.computeCommandEncoder;
    [c setComputePipelineState:pipe];
    [c setTexture:grid(gpu,W,H,terrain) atIndex:0];
    [c setTexture:grid(gpu,W,H,raw) atIndex:1];
    [c setTexture:grid(gpu,W,H,geometry) atIndex:2];
    [c setBuffer:out offset:0 atIndex:0];
    [c dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(count,1,1)];
    [c endEncoding];[cmd commit];[cmd waitUntilCompleted];
    REQUIRE(cmd.status==MTLCommandBufferStatusCompleted);
    auto result=static_cast<const RGBA*>(out.contents);
    const float expected[count]={0,.5f,1,0,0,0,1,1,1,1,1,1,1};
    for(int i=0;i<count;i++){
        REQUIRE(fabsf(result[i].w-expected[i])<.001f);
        float value=result[i].x;
        REQUIRE((i<2||i==10||i==11)?(value>.25f&&value<.5625f):value==.25f);
    }
    REQUIRE(result[0].x==result[1].x);
    REQUIRE(result[0].x>result[10].x&&result[10].x>result[11].x);
    printf("Step gain %.4f, silhouette gain %.4f\n",result[0].x-.25f,result[8].x-.25f);
    puts("Waterfall transition, occlusion and horizontal and vertical edge controls passed.");
    auto check=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"foliageTrial"] error:nil];
    auto pairs=[gpu newBufferWithLength:65*16*sizeof(RGBA) options:MTLResourceStorageModeShared];
    REQUIRE(check&&pairs);
    cmd=queue.commandBuffer;c=cmd.computeCommandEncoder;
    [c setComputePipelineState:check];
    [c setBuffer:pairs offset:0 atIndex:0];
    [c dispatchThreads:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];
    [c endEncoding];[cmd commit];[cmd waitUntilCompleted];
    REQUIRE(cmd.status==MTLCommandBufferStatusCompleted);
    auto values=static_cast<const RGBA*>(pairs.contents);
    const float kinds[]={7,5,7,7,0,0,0,0};
    for(int i=0;i<16;i++){
        REQUIRE(values[i].x==kinds[i/2]&&values[i].z==0&&values[i].w==0);
        REQUIRE(simd_all(values[i]==values[i^1]));
    }
    for(int j=1;j<=64;j++){
        const auto* sample=values+16*j;
        for(int i=0;i<8;i++)REQUIRE(simd_all(sample[i]==sample[i^1]));
        // A cylindrical stalk can become two crossed quads in one
        // frame. Its shadow origin and angular response stay identical.
        REQUIRE(simd_all(sample[0]==sample[4])&&simd_all(sample[0]==sample[6]));
        REQUIRE(sample[0].w>.14f&&sample[0].w<.4f);
    }
    puts("Plant response stable over two draw types, three stem planes and 64 sun angles. Wood, rock, grass tops and glass excluded.");
}
// Move a point-sampled stripe pattern in 1/32-texel increments. The
// normal pass supplies the exact box integral across a 0.4-texel pixel.
// Check the output against that integral and the original light level.
static void fitted(id<MTLDevice> gpu,id<MTLCommandQueue> queue,id<MTLLibrary> lib){
    constexpr int W=256,H=64,N=W*H;
    std::vector<RGBA> raw(N),material(N),g(N);
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        int i=y*W+x;
        float pos=.4f*(x+.5f)+y/32.f;
        float sign=(int(pos)&1)?1.f:-1.f;
        float side=pos-floorf(pos);
        float box=fminf(1.f,fminf(side,1.f-side)*5.f);
        float point=.48f+.11f*sign;
        float area=.48f+.11f*sign*box;
        float reference=.72f*area;
        raw[i]=RGBA{.72f*point,reference,.33f,14.f};
        material[i]=RGBA{area,area,.55f,1.f};
        g[i]=RGBA{0,0,0,(y<56?1.5f:4.5f)};
    }
    Camera s={};s.view=s.projection=matrix_identity_float4x4;
    s.projection.columns[0].x=4.375f;s.projection.columns[1].y=128.f;
    auto pipe=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fittedSweep"] error:nil];
    auto out=[gpu newBufferWithLength:N*16 options:MTLResourceStorageModeShared];
    REQUIRE(pipe&&out);
    auto cmd=queue.commandBuffer;auto c=cmd.computeCommandEncoder;
    [c setComputePipelineState:pipe];
    [c setTexture:grid(gpu,W,H,raw.data()) atIndex:0];[c setTexture:grid(gpu,W,H,g.data()) atIndex:1];
    [c setTexture:grid(gpu,W,H,material.data()) atIndex:2];
    [c setBytes:&s length:sizeof(s) atIndex:0];[c setBuffer:out offset:0 atIndex:1];
    [c dispatchThreads:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [c endEncoding];[cmd commit];[cmd waitUntilCompleted];
    REQUIRE(cmd.status==MTLCommandBufferStatusCompleted);
    auto result=static_cast<const RGBA*>(out.contents);
    double before=0,after=0,bias=0,peak=0,control=0;
    int samples=0;
    for(int y=2;y<H-1;y++)for(int x=4;x<W-4;x++){
        int i=x+y*W;
        if(y>=56){REQUIRE(simd_all(result[i].xyz==raw[i].xyz));continue;}
        float err=result[i].x-raw[i].y;
        after+=err*err;bias+=err;samples++;
        before+=std::pow(raw[i].x-raw[i].y,2);
        peak=std::max(peak,std::abs(double(result[i].x-result[i-W].x)));
        control=std::max(control,std::abs(double(raw[i].x-raw[i-W].x)));
        REQUIRE(fabsf(result[i].y-raw[i].y)<.0001f&&fabsf(result[i].z-.33f)<.0001f);
    }
    printf("Area exposure RMS %.6f -> %.6f, peak step %.6f -> %.6f, bias %.6f\n",
           sqrt(before/samples),sqrt(after/samples),control,peak,bias/samples);
    REQUIRE(after<before*.22&&peak<control*.32&&fabs(bias/samples)<.001);
}
static const char* movement=R"metal(
kernel void pan(texture2d<half,access::read> prior [[texture(0)]],
                texture2d<uint,access::read> tags [[texture(1)]],
                device float4* values [[buffer(0)]],uint i [[thread_position_in_grid]]){
    // Project one point on a wall 14 blocks away. Either translate the
    // camera sideways or yaw it, with the same fixed lighting pattern.
    float t=(float(i%256)-127.5f)/127.5f;
    float a=i>=256u?.082f*t:0.f;
    HView v;
    v.eye=float4(i<256u?1.2f*t:0.f,0,0,0);
    v.ahead=float4(sin(a),0,cos(a),1);
    v.right=float4(cos(a),0,-sin(a),1);
    v.up=float4(0,1,0,0);
    float3 p=project(v,float3(0,0,14)-v.eye.xyz);
    float2 uv=p.xy/p.z*float2(.5f,-.5f)+.5f;
    float2 address=(uv*float2(256,32)-.5f)*.5f;
    float raw=float(prior.read(uint2(address)).r);
#if PREVIOUS
    values[i]=float4(raw,raw,0,0);
#else
    float4 lit=solidHistory(address,p.z,14.f,17u,prior,tags);
    float wrong=solidHistory(address,p.z,14.f,91u,prior,tags).a;
    float hidden=solidHistory(address,p.z-2.f,14.f,17u,prior,tags).a;
    values[i]=float4(lit.r,raw,wrong+hidden,lit.a);
#endif
}
)metal";
static void pan(id<MTLDevice> gpu,id<MTLCommandQueue> queue, bool previous){
    auto options=[MTLCompileOptions new];
    options.preprocessorMacros=@{@"HZ_RAYS":@1,@"HZ_CLIENT":@1,@"HZ_MID_SPAN":@(VMidSpan),@"PREVIOUS":@(previous)};
    NSError* error=nil;
    auto lib=[gpu newLibraryWithSource:[NSString stringWithFormat:@"%s\n%s",VistaShader,movement]
                             options:options error:&error];
    if(!lib)fprintf(stderr,"%.720s\n",error.localizedDescription.UTF8String);
    REQUIRE(lib);
    auto pipe=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pan"] error:&error];
    REQUIRE(pipe);
    auto cmd=queue.commandBuffer;
    auto c=[cmd computeCommandEncoder];
    [c setComputePipelineState:pipe];
    _Float16 prior[16*128][4]={};
    unsigned tags[16*128];
    for(int i=0;i<16*128;i++){
        prior[i][0]=i%2?.54f:.66f;
        prior[i][3]=14;tags[i]=17;
    }
    for(int k=0;k<2;k++){
        auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:k?MTLPixelFormatR32Uint:MTLPixelFormatRGBA16Float
                   width:128 height:16 mipmapped:NO];
        desc.storageMode=MTLStorageModeShared;
        auto t=[gpu newTextureWithDescriptor:desc];REQUIRE(t);
        [t replaceRegion:MTLRegionMake2D(0,0,128,16) mipmapLevel:0 withBytes:k?(void*)tags:(void*)prior bytesPerRow:k?512:1024];
        [c setTexture:t atIndex:k];
    }
    auto out=[gpu newBufferWithLength:512*sizeof(RGBA) options:MTLResourceStorageModeShared];
    [c setBuffer:out offset:0 atIndex:0];
    [c dispatchThreads:MTLSizeMake(512,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [c endEncoding];[cmd commit];[cmd waitUntilCompleted];REQUIRE(cmd.status==MTLCommandBufferStatusCompleted);
    auto result=static_cast<const RGBA*>(out.contents);
    for(int j:{0,256}){
        float high=0,old=0;
        for(int i=j+1;i<j+256;i++){
            REQUIRE(result[i].z==0&&(previous||result[i].w>.999f));
            high=std::max(high,fabsf(result[i].x-result[i-1].x));
            old=std::max(old,fabsf(result[i].y-result[i-1].y));
        }
        printf("%s largest indirect step %.6f, point control %.6f\n",j?"Yaw":"Strafe",high,old);
        REQUIRE(old>.11f&&(previous||high<.007f));
    }
}
int main(int argc,const char**){
    @autoreleasepool{
        bool previous=argc==2;
        auto gpu=MTLCreateSystemDefaultDevice();REQUIRE(gpu);
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        options.preprocessorMacros=@{@"BL_SAMPLES":@2,@"BL_DIAGNOSTIC":@1,@"PREVIOUS":@(previous)};
        NSError* error=nil;
        auto source=[NSString stringWithFormat:@"%s\n%s",BLShader,test];
        auto lib=[gpu newLibraryWithSource:source options:options error:&error];
        if(!lib)fprintf(stderr,"%.720s\n",error.localizedDescription.UTF8String);
        REQUIRE(lib);
        auto pass=[MTLRenderPipelineDescriptor new];
        pass.vertexFunction=[lib newFunctionWithName:@"blTriangle"];
        pass.fragmentFunction=[lib newFunctionWithName:@"motionDepth"];
        pass.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
        auto depth=[gpu newRenderPipelineStateWithDescriptor:pass error:nil];
        auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:256 height:256 mipmapped:NO];
        d.storageMode=MTLStorageModePrivate;d.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
        auto shadow=[gpu newTextureWithDescriptor:d];REQUIRE(depth&&shadow);
        auto queue=[gpu newCommandQueue];auto cmd=queue.commandBuffer;
        auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture=shadow;rp.depthAttachment.loadAction=MTLLoadActionClear;
        rp.depthAttachment.clearDepth=1;rp.depthAttachment.storeAction=MTLStoreActionStore;
        auto e=[cmd renderCommandEncoderWithDescriptor:rp];
        auto ds=[MTLDepthStencilDescriptor new];ds.depthWriteEnabled=YES;ds.depthCompareFunction=MTLCompareFunctionAlways;
        [e setDepthStencilState:[gpu newDepthStencilStateWithDescriptor:ds]];
        [e setDepthBias:.1f slopeScale:.75f clamp:.0005f];
        [e setRenderPipelineState:depth];[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[e endEncoding];
        constexpr int W=256,H=64,N=W*H;
        std::vector<RGBA> raw(N),faces(N),bounces(N/4);
        for(int y=0;y<H;y++)for(int x=0;x<W;x++){
            int i=y*W+x;
            raw[i]=RGBA{.25f,.4f+.065f*std::sin(2.73f*x+.2f*y),.19f,14.f};
            faces[i]=RGBA{0,0,0,1.5f};
            if(y>47)faces[i].w=4.5f;
        }
        for(int y=0;y<H/2;y++)for(int x=0;x<W/2;x++){
            // The stochastic rays see brighter and darker neighbors of a
            // uniformly lit surface. A second band has unrelated depths.
            float b=.59f+.23f*std::sin(2.67f*x+.9f*y);
            if(y>=16)b=.95f;
            bounces[y*(W/2)+x]=RGBA{b,b,b,y>=16&&y<24&&x%2?37.f:14.f};
        }
        RGBA zero={};
        auto out=[gpu newBufferWithLength:N*sizeof(RGBA) options:MTLResourceStorageModeShared];
        auto compute=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sweep"] error:nil];
        REQUIRE(compute&&out);
        auto c=[cmd computeCommandEncoder];[c setComputePipelineState:compute];
        [c setTexture:grid(gpu,W,H,raw.data()) atIndex:0];[c setTexture:grid(gpu,W,H,faces.data()) atIndex:1];
        [c setTexture:grid(gpu,W/2,H/2,bounces.data()) atIndex:2];[c setTexture:grid(gpu,1,1,&zero) atIndex:3];
        [c setTexture:shadow atIndex:4];
        Camera s={};s.view=s.projection=matrix_identity_float4x4;
        s.projection.columns[0].x=1.5f;s.projection.columns[1].y=6.f;
        float a=std::sqrt(1.f-.38f*.38f);
        s.sun=RGBA{0,.38f,a,1};s.right=RGBA{1/6.5f,0,0,0};s.up=RGBA{0,a/6.5f,-.38f/6.5f,0};
        [c setBytes:&s length:sizeof(s) atIndex:0];[c setBuffer:out offset:0 atIndex:1];
        [c dispatchThreads:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [c endEncoding];[cmd commit];[cmd waitUntilCompleted];REQUIRE(cmd.status==MTLCommandBufferStatusCompleted);
        const RGBA* r=(const RGBA*)out.contents;
        double change[3]={},mean[2]={};int n=0;
        for(int y=3;y<28;y++)for(int x=8;x<248;x++){
            int i=y*W+x;
            for(int k=0;k<3;k++)change[k]+=std::pow(r[i][k]-r[i-1][k],2);
            mean[0]+=r[i].x;mean[1]+=r[i].y;n++;
        }
        printf("RMS per step, bounce %.6f shadow %.6f pigment %.6f, mean gain %.6f visibility %.6f\n",
          sqrt(change[0]/n),sqrt(change[1]/n),sqrt(change[2]/n),mean[0]/n,mean[1]/n);
        REQUIRE(fabs(mean[0]/n-1.004)<.008&&fabs(mean[1]/n-.8)<.035);
        // Allow GPU rounding noise but catch the 155 sampling behavior.
        if(!previous){
            REQUIRE(sqrt(change[0]/n)<.018&&sqrt(change[1]/n)<.055);
            REQUIRE(sqrt(change[2]/n)<.049&&fabs(mean[1]/n-.8)<.01);
        }
        for(int x=5;x<251;x++){
            int i=55*W+x;
            REQUIRE(r[i].x==1.f&&r[i].z==r[i].w);
            if(!previous)REQUIRE(fabs(r[39*W+x].x-1.1155f)<.002f);
        }
        puts("Water unchanged, steady light level retained");
        if(!previous)steps(gpu,queue,lib);
        if(!previous&&[lib.functionNames containsObject:@"fittedSweep"])fitted(gpu,queue,lib);
        pan(gpu,queue,previous);
    }
}
