#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <array>
#include <algorithm>
#include "Format.h"
#include "FarProfiles.h"
#include "Vista.h"
#define VERIFY(x) do{if(!(x)){fprintf(stderr,"Brush test failed at %d\n",__LINE__);exit(1);}}while(0)

using Texel=simd_uchar4;
using Brush=simd_uint4;
using Result=simd_float4;
static const char* validation=R"metal(
kernel void checkColumn(constant Frame& f [[buffer(0)]],constant Frame& lower [[buffer(3)]],
                        device const uint* source [[buffer(1)]],
                        device float4* out [[buffer(2)]],uint i [[thread_position_in_grid]]){
    uint mode=i&7u;
    uint profile=source[i>>3];
    bool inside=false;
    float start=mode==0?19.f:mode==1?21.f:mode==2?24.f:mode==3?34.f:
                mode==4?36.5f:mode==5?23.1f:mode==6?25.f:18.f;
    float stop=mode==0?21.f:mode==3?37.f:mode==6?26.f:start+.01f;
    float3 ray=float3(.5f,-1.f,.3f);
    ColumnHit hit;
    if(mode==6){
        // Sweep upward into the bottom of the crown from the gap.
        ray.y=1.f;
        hit=vistaIntersectColumn(nullptr,nullptr,0u,profile,4.f,6.f,ray,1.f,4u,inside,lower);
    }else hit=vistaIntersectColumn(nullptr,nullptr,0u,profile,start,stop,ray,1.f/ray.y,1u,inside,f);
    out[i]=float4(hit.t,float(hit.tag&63u),float((hit.tag>>21)&7u),float(vistaDeferred(hit.tag)));
}
kernel void checkBrush(device const Brush* vote [[buffer(0)]],device const Brush* sky [[buffer(1)]],
                       device float4* out [[buffer(2)]],texture2d<float> atlas [[texture(0)]],
                       uint i [[thread_position_in_grid]]) {
    float width=(float(i&255u)+.21f)/256.f;
    float2 uv=float2((i>>8)&1u,(i>>9)&1u);
    out[i]=brushColor((i&1024u)?sky[0]:vote[0],uv,width,atlas);
}
kernel void checkTerrain(device const Brush* vote [[buffer(0)]],device const Brush* sky [[buffer(1)]],
                       device float4* out [[buffer(2)]],texture2d<float> atlas [[texture(0)]],
                       uint i [[thread_position_in_grid]]) {
    uint k=i<256?5u:i<512?18u:2u;
    uint rgb=k==5?0x619444u:k==18?0x91b340u:0x93be59u;
    uint m=surface(dye(rgb),k==18u?5u:k,2u,1u);
    float3 world=float3(20.25f,84.f,36.25f);
    float w=float(i&255u)/255.f;
    float3 nearColor=terrainColor(m,k,world,float2(.25f),w,vote,sky,atlas);
    float3 farColor=surveyPigment(m,world,w,vote,sky,atlas);
    float3 oriented=nearColor*vistaFaceLight(k==18u?5u:k,2u,.80f);
    float3 same=oriented*oriented*(.78f+.22f*oriented);
    out[i]=float4(abs(same-farColor),nearColor.g);
}
kernel void checkBed(texture3d<half> flux [[texture(0)]],device float *out [[buffer(0)]],
                     uint i [[thread_position_in_grid]]){
    float3 p=float3(i==1?12.f:i==2?-12.f:4.f,63.f,4.f),n=float3(0,1,0);
    float3 eye=p+float3(0,i==3?19.f:2.f,0);
    BasinHit hit={i==4?10.f:2.f,i==5?0u:4u};
    float3 d=i==9?normalize(float3(1.f,-1.f,0.f)):-n;
    out[i]=vistaBedLight(flux,p,d,n,eye,i==6?-n:n,hit,i==7?0.f:i==8?.5f:1.f);
}
kernel void checkRim(texture2d<float> raw [[texture(0)]],texture2d<float> face [[texture(1)]],
                     texture2d<float> terrain [[texture(2)]],texture2d<uint> nearest [[texture(3)]],
                     device float4* result [[buffer(0)]],uint i [[thread_position_in_grid]]){
    uint2 q=uint2(i*3+1,1);
    float3 color=0.f;
    if(i>=12&&i<19){
        result[i]=vistaBackground(q,int2(1,1),80.f,float3(.8f,.77f,.6f),raw,face,terrain);
        return;
    }
    bool ok;
    if(i<7||i>=19)ok=vistaEdge(raw.read(q),180.f,q,float3(0,0,1),raw,face,terrain,nearest,
                        float3(1,0,0),float3(0,1,0),0.f,0.f,color);
    else ok=vistaPair(q,raw.read(q),nearest.read(q),120.f,float3(0,0,1),
                      raw,face,terrain,nearest,float3(1,0,0),float3(0,1,0),0.f,0.f,color);
    result[i]=float4(color,float(ok));
})metal";
static void checkBedLight(id<MTLDevice> dev,id<MTLLibrary> lib){
    // Two equal areas losing and gaining half their original energy.
    // Advancing the bed by a whole wave period must reproduce the sample.
    auto desc=[MTLTextureDescriptor new];
    desc.textureType=MTLTextureType3D;desc.pixelFormat=MTLPixelFormatR16Float;
    desc.width=desc.height=2;desc.depth=1;
    desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead;
    auto flux=[dev newTextureWithDescriptor:desc];
    __fp16 values[]={1.5f,.5f,1.5f,.5f};
    [flux replaceRegion:MTLRegionMake3D(0,0,0,2,2,1) mipmapLevel:0 slice:0
               withBytes:values bytesPerRow:4 bytesPerImage:8];
    auto result=[dev newBufferWithLength:10*sizeof(float) options:MTLResourceStorageModeShared];
    auto pipeline=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"checkBed"] error:nil];
    VERIFY(flux&&result&&pipeline);
    auto queue=[dev newCommandQueue];auto cmd=queue.commandBuffer;auto enc=cmd.computeCommandEncoder;
    [enc setComputePipelineState:pipeline];[enc setTexture:flux atIndex:0];
    [enc setBuffer:result offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(10,1,1) threadsPerThreadgroup:MTLSizeMake(10,1,1)];
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    VERIFY(cmd.status==MTLCommandBufferStatusCompleted);
    auto light=static_cast<const float*>(result.contents);
    VERIFY(light[0]==.5f&&light[1]==-.5f&&light[2]==light[0]);
    for(int i=3;i<=7;i++)VERIFY(light[i]==0.f);
    VERIFY(light[8]==.25f);
    float sine=.75f/sqrtf(2.f);
    float shifted=.5f-2.f*sine/sqrtf(1.f-sine*sine)/8.f;
    VERIFY(fabsf(light[9]-shifted)<.003f);
    puts("Shallow water redistributed light at refracted coordinates. Deep, missing, distant, night and traced receivers stayed neutral.");
}
static void checkEdges(id<MTLDevice> dev,id<MTLLibrary> lib){
    // Matching warm edge, closer occluder, different nearest color,
    // empty sky, glass, blue fog and a mixed edge in the transition.
    constexpr int N=26,W=3*N;
    std::array<Result,3*W> raw{},normals{},field{};
    std::array<Texel,3*W> nearest{};
    for(int i=0;i<N;i++){
        int j=W+i*3+1;
        float z=i==6?40.f:80.f;
        raw[j]=i==5?Result{.4f,.5f,.7f,z}:Result{.61f,.47f,.33f,z};
        raw[j+1]=raw[j];
        if(i==1)raw[j].w=76.f;
        if(i==3)raw[j].w=4096.f;
        if(i==4)normals[j].w=3.f;
        normals[j+1].w=i==6?1.2f:2.4f;
        field[j+1]=Result{.15f,.32f,.06f,z};
        nearest[j]=nearest[j+1]=Texel{91,102,49,0};
        if(i==2)nearest[j].x=211;
        if(i>=12&&i<19){
            int k=j+W+1;
            raw[k]=Result{.8f,.77f,.6f,4096.f};
            normals[j]=Result{0.f,0.f,0.f,1.5f};
            if(i==13)field[k]=Result{.3f,.4f,.2f,238.f};
            if(i==14)raw[k].w=64.f;
            if(i==15)normals[k].w=3.f;
            if(i==16)field[k].w=-103.f;
            if(i==17)raw[k].x=.5f;
            if(i==18)field[k].w=79.f;
        }else if(i>=19){
            // A misted green leaf falls just outside the blue-fog gate.
            // Require two matching planes and retain actual glass edges.
            raw[j]=raw[j-1]=raw[j+1]=Result{.43f,.67f,.62f,z};
            nearest[j]=Texel{110,171,159,0};
            nearest[j-1]=nearest[j+1]=Texel{75,136,124,0};
            normals[j-1]=normals[j+1]=Result{0.f,0.f,0.f,1.5f};
            field[j-1]=field[j+1];
            if(i==20)normals[j-1].w=0.f;
            if(i==21)normals[j-1].x=.34f;
            if(i==22)raw[j-1].w=field[j-1].w=z-1.f;
            if(i==23)nearest[j-1].x=232;
            if(i==24)normals[j].w=4.f;
            if(i==25)nearest[j]=Texel{120,135,119,0};
        }else if(i>=7){
            // Warm dusk. Only the row above has a matching front tap.
            normals[j].w=1.5f;field[j]=Result{.35f,.12f,.08f,120.f};
            normals[j-W]=normals[j+1];normals[j+1].w=0;
            field[j-W]=field[j+1];raw[j-W]=raw[j];nearest[j-W]=nearest[j];
            if(i==8)raw[j].w=74.f;
            if(i==9)nearest[j-W].x=189;
            if(i==10)normals[j-W].w=3.f;
            if(i==11)field[j].w=180.f;
        }
    }
    id<MTLBuffer> results=[dev newBufferWithLength:N*16 options:MTLResourceStorageModeShared];
    auto queue=[dev newCommandQueue];auto cmd=queue.commandBuffer;
    auto enc=cmd.computeCommandEncoder;
    auto pipeline=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"checkRim"] error:nil];
    VERIFY(pipeline&&results);
    [enc setComputePipelineState:pipeline];[enc setBuffer:results offset:0 atIndex:0];
    const void* planes[]={raw.data(),normals.data(),field.data(),nearest.data()};
    for(int i=0;i<4;i++){
        auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:i==3?MTLPixelFormatRGBA8Uint:MTLPixelFormatRGBA32Float width:W height:3 mipmapped:NO];
        desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead;
        auto image=[dev newTextureWithDescriptor:desc];VERIFY(image);
        [image replaceRegion:MTLRegionMake2D(0,0,W,3) mipmapLevel:0 withBytes:planes[i] bytesPerRow:W*(i==3?4:16)];
        [enc setTexture:image atIndex:i];
    }
    [enc dispatchThreads:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(N,1,1)];
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    VERIFY(cmd.status==MTLCommandBufferStatusCompleted);
    auto samples=static_cast<const Result*>(results.contents);
    for(int i=0;i<N;i++){
        if(i>=12&&i<19){
            VERIFY(samples[i].w==(i==12?-1.f:i==13?238.f:0.f));
            continue;
        }
        bool hit=i==0||i==5||i==6||i==7||i==19;
        VERIFY(samples[i].w==float(hit));
        if(hit)VERIFY(fabsf(samples[i].y-(i==7?.22f:.32f))<.001f);
    }
    puts("Warm, cool and transition edges matched. Sky separated from hills. Water, foreground and glass rejected.");
}
static void test(id<MTLDevice> dev,id<MTLLibrary> lib,bool mip){
    auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
       width:64 height:64 mipmapped:mip];
    d.storageMode=MTLStorageModeShared;d.usage=MTLTextureUsageShaderRead;
    id<MTLTexture> atlas=[dev newTextureWithDescriptor:d];
    VERIFY(atlas);
    for(unsigned j=0;j<(mip?4u:1u);j++){
        unsigned n=64>>j;
        std::array<Texel,4096> tile{};
        for(unsigned y=0;y<n;y++)for(unsigned x=0;x<n;x++){
            bool inside=x>=n/4&&x<n/2&&y>=n/4&&y<n/2;
            tile[x+n*y]=inside?Texel{0,(uint8_t)(138+j*31),0,(uint8_t)(x<n*3/8?255:0)}
                                :Texel{255,0,255,255};
        }
        [atlas replaceRegion:MTLRegionMake2D(0,0,n,n) mipmapLevel:j withBytes:tile.data() bytesPerRow:4*n];
    }
    id<MTLBuffer> input=[dev newBufferWithLength:64*257*16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> vote=[dev newBufferWithLength:64*16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> sky=[dev newBufferWithLength:64*16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> output=[dev newBufferWithLength:2048*16 options:MTLResourceStorageModeShared];
    VERIFY(input&&vote&&sky&&output);
    memset(input.contents,0,input.length);memset(vote.contents,0,vote.length);memset(sky.contents,0,sky.length);
    auto candidates=static_cast<Brush*>(input.contents);
    for(int h=0;h<2;h++){
        auto row=candidates+257*h;row[0].x=12;
        for(int j=0;j<12;j++){
            bool winner=j<(h?6:8);
            row[j+1]=Brush{winner?0x20002000u:0x40004000u,winner?0x40004000u:0x60006000u,0xffffffu,1};
        }
    }
    id<MTLCommandQueue> queue=[dev newCommandQueue];
    auto cmd=queue.commandBuffer;
    auto e=cmd.computeCommandEncoder;
    for(NSString* name in @[@"vistaResolve",@"checkBrush"]){
        auto function=[lib newFunctionWithName:name];
        auto pipeline=[dev newComputePipelineStateWithFunction:function error:nil];
        VERIFY(pipeline);
        [e setComputePipelineState:pipeline];
        [e setTexture:atlas atIndex:0];
        BOOL first=[name isEqual:@"vistaResolve"];
        [e setBuffer:first?input:vote offset:0 atIndex:0];
        [e setBuffer:first?vote:sky offset:0 atIndex:1];
        [e setBuffer:first?sky:output offset:0 atIndex:2];
        [e dispatchThreads:MTLSizeMake(first?64:2048,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
    VERIFY(cmd.status==MTLCommandBufferStatusCompleted);
    auto live=static_cast<const Brush*>(vote.contents),held=static_cast<const Brush*>(sky.contents);
    // All eight winning votes specify a mirrored U coordinate.
    VERIFY(live[0].w==(8u|(1u<<16))&&!live[1].w&&!held[1].w);
    VERIFY(!held[0].x&&!held[0].y&&held[0].z==0x008a00u&&held[0].w==0x80000080u);
    auto out=static_cast<const Result*>(output.contents);
    float error=0;
    for(unsigned i=0;i<2048;i++){
        Result value=out[i];
        VERIFY(!value.x&&!value.z);
        float level=mip&&i<1024?std::clamp(log2f(((i&255)+.21f)/16.f),0.f,3.f):0.f;
        error=fmaxf(error,fabsf(value.y*255.f-(138.f+31.f*level)));
        if(i>=1024)VERIFY(fabsf(value.w-128.f/255.f)<.001f);
    }
    VERIFY(error<.65f);
    // Identical UVs and footprint in the shell and on a survey roof.
    auto votes=static_cast<Brush*>(vote.contents),means=static_cast<Brush*>(sky.contents);
    for(int slot:{2,5,18}){
        votes[slot]=votes[0];means[slot]=held[0];
    }
    means[18].z=0x004000u;means[2].z=0x006100u;
    cmd=queue.commandBuffer;e=cmd.computeCommandEncoder;
    auto pipeline=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"checkTerrain"] error:nil];
    VERIFY(pipeline);[e setComputePipelineState:pipeline];
    [e setBuffer:vote offset:0 atIndex:0];[e setBuffer:sky offset:0 atIndex:1];
    [e setBuffer:output offset:0 atIndex:2];[e setTexture:atlas atIndex:0];
    [e dispatchThreads:MTLSizeMake(768,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
    VERIFY(cmd.status==MTLCommandBufferStatusCompleted);
    for(int j=0;j<768;j++)VERIFY(!out[j].x&&!out[j].z&&out[j].y<.055f);
    VERIFY(fabsf(out[255].w*255-138.f*174/255)<.01f&&fabsf(out[511].w*255-64.f*167/255)<.01f&&
           fabsf(out[767].w*255-97.f*183/255)<.01f);
    puts("768 oak, birch and grass footprints matched across the mesh boundary");
    printf("%s 1024 corners, 1024 held samples, zero neighbor channels, peak error %.5f codes\n",
           mip?"Filtered":"Base",error);
}

static void checkProfiles(id<MTLDevice> gpu,id<MTLLibrary> lib){
    // Seven tree species, a three-block crown and a thirteen-block gap.
    // Build with the real CPU packer, read with the actual GPU tracer.
    unsigned ids[]={5,18,19,20,21,29,30};
    uint32_t meta[7]={};
    for(int k=0;k<7;k++){
        uint32_t page[VStrataWords]={};
        page[4]=144u|(5u<<9);page[260]=516u|(2u<<12);
        page[516]=144u|(141u<<9)|(ids[k]<<18)|(27u<<24);
        page[517]=128u|(127u<<9)|(2u<<18)|(27u<<24);
        meta[k]=vistaProfile(page,0);
    }
    Result frame[16]={};
    frame[0].y=100.f;
    auto q=gpu.newCommandQueue;auto cmd=q.commandBuffer;
    auto out=[gpu newBufferWithLength:56*16 options:MTLResourceStorageModeShared];
    auto pipeline=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"checkColumn"] error:nil];
    VERIFY(out&&pipeline);
    auto e=cmd.computeCommandEncoder;
    [e setComputePipelineState:pipeline];
    [e setBytes:frame length:sizeof(frame) atIndex:0];[e setBytes:meta length:sizeof(meta) atIndex:1];
    frame[0].y=72.f;
    [e setBytes:frame length:sizeof(frame) atIndex:3];
    [e setBuffer:out offset:0 atIndex:2];
    [e dispatchThreads:MTLSizeMake(56,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];
    [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
    VERIFY(cmd.status==MTLCommandBufferStatusCompleted);
    auto values=static_cast<const Result*>(out.contents);
    for(unsigned i=0;i<56;i++){
        unsigned mode=i&7;
        Result v=values[i];
        if(mode==0||mode==1){
            VERIFY(v.x==(mode==0?20.f:21.f)&&v.y==ids[i>>3]&&v.z==(mode==0?2.f:1.f)&&v.w==1);
        }else if(mode==3||mode==4){
            VERIFY(v.x==(mode==3?36.f:36.5f)&&v.y==2&&v.z==(mode==3?2.f:1.f)&&v.w==1);
        }else if(mode==6){
            VERIFY(v.x==5.f&&v.y==ids[i>>3]&&v.z==3.f&&v.w==1);
        }else VERIFY(!v.x&&!v.y&&!v.z&&!v.w);
    }
    puts("Seven species preserved their crowns, open intervals and ground");
}

int main(){
    @autoreleasepool{
        auto dev=MTLCreateSystemDefaultDevice();VERIFY(dev);
        auto opt=[MTLCompileOptions new];
        opt.preprocessorMacros=@{@"HZ_RAYS":@0,@"HZ_CLIENT":@1,@"HZ_MID_SPAN":@(VMidSpan)};
        auto source=[NSString stringWithFormat:@"%s\n%s",VistaShader,validation];
        NSError* error=nil;
        auto lib=[dev newLibraryWithSource:source options:opt error:&error];
        if(!lib)fprintf(stderr,"%.720s\n",error.localizedDescription.UTF8String);
        VERIFY(lib);checkProfiles(dev,lib);checkBedLight(dev,lib);checkEdges(dev,lib);test(dev,lib,false);test(dev,lib,true);
    }
    return 0;
}
