// Exercise the actual in-game blend even when two outputs are visually
// close. No client, server, atlas or readback of game data is needed.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <simd/simd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "Shader.h"
#include "Vista.h"
#include "Format.h"
#include <initializer_list>
#define VERIFY(x) do { if(!(x)){fprintf(stderr,"Weather failed at %d\n",__LINE__);return 1;} } while(0)

static constexpr auto trials=R"METAL(
kernel void skyTrial(device float4* output [[buffer(0)]],texture2d<float> tile [[texture(0)]],
                     uint i [[thread_position_in_grid]],uint count [[threads_per_grid]]){
    // A night replay can legitimately match the frame without hardware
    // rays. A nearby cutout with a valid indirect sample distinguishes
    // the daylight gate from accidentally disabling bounce everywhere.
    if(i==0u){
        float4 pixel=float4(.5f,.5f,0,1);
        float3 ray=float3(0,0,-1);
        VistaBlend night=vistaBlend(pixel,tile,tile,2.5f,0.f,0.f,tile,0.f,float4(0,1,0,0),ray,tile,0.f,0.f,tile);
        VistaBlend noon=vistaBlend(pixel,tile,tile,2.5f,0.f,0.f,tile,0.f,float4(0,1,0,1),ray,tile,0.f,0.f,tile);
        output[2*count]=float4(night.gain,noon.gain.x);
    }
    float a=6.2831853f*float(i%256u)/256.f,h=float(i/256u)/128.f;
    float x=sqrt(1.f-h*h);
    float3 d=float3(cos(a)*x,h,sin(a)*x);
    float3 down=float3(d.x,-d.y,d.z);
    float time=137.f;
    float3 c=northern(d,time);
    float3 reflected=northern(reflect(down,float3(0,1,0)),time);
    float3 next=northern(d,time+1.f/60.f);
    float3 later=northern(d,time+1.f);
    output[2*i]=float4(c,length(c-reflected)+length(northern(down,time)));
    float3 blue=float3(.4f,.6f,.9f);
    float3 warm=eveningShoulder(eveningSky(blue,d,1.f));
    float3 cool=eveningShoulder(eveningSky(blue,d,0.f));
    output[2*i+1]=float4(length(next-c),length(later-c),warm.g-cool.g,warm.r);
}
kernel void weatherTrial(device float4* output [[buffer(0)]],
                         texture2d<float> raw [[texture(0)]],
                         texture2d<float> geo [[texture(1)]],
                         texture2d<float> chartImage [[texture(2)]],
                         uint i [[thread_position_in_grid]]) {
    uint2 q=uint2(0);
    float4 signal=float4(.10f,.48f,.62f,-91.5f);
    float4 sun=float4(normalize(float3(1.f,.69f,-.4f)),1.f);
    float3 ray=float3((float(i%256)-128.f)*.006f,-.617f,-.64f);
    float4 chart=float4(float(i%97)*13.f+403.f,720.f,.0005f,.0005f);
    float4 tuning=float4(1,0,0,85);
    float4 pixel=float4(.5f,.5f,0.f,1.f);
    // Equal surface, different bottom. The two colors span the
    // actual jump across an underwater fog boundary in a client draw.
    float w=vistaWeight(signal,105.25f,4.5f,91.5f,ray,chartImage,chart,raw,q);
    VistaBlend blend=vistaBlend(pixel,raw,geo,91.5f,signal,w,raw,tuning,sun,ray,chartImage,chart,6.f,chartImage);
    float4 a=vistaMix(float4(.118f,.412f,.573f,.54f),blend);
    float4 b=vistaMix(float4(.651f,.8f,.969f,.54f),blend);
    float blocked=vistaWeight(signal,6.f,1.f,6.f,ray,chartImage,chart,raw,q);
    float replaced=vistaWeight(-signal,107.f,4.5f,91.5f,ray,chartImage,chart,raw,q);
    output[3*i]=float4(w,length(a.rgb-b.rgb),blocked+replaced,abs(a.a-.54f)+abs(b.a-.54f));

    float3 eye=float3(17,83,-129);
    float3 d=normalize(float3((float(i%256)-128.f)/128.f,(float(i/256)-64.f)/108.f,1.f));
    float t=12.89f;
    float fall=frontRain(eye,d,60.f,t,.0011f);
    float close=frontRain(eye,d,.2f,t,.0011f);
    float near=frontRain(eye,d,4.f,t,.0011f);
    float next=frontRain(eye,d,60.f,t+.0625f,.0011f);
    output[3*i+1]=float4(fall,near,close,abs(fall-next));

    // Points separated along the light ray must see the same column.
    // Keep the first projection clear of a quantization boundary.
    float3 surface=eye+float3(float(i%256)*4.f,0,float(i/256)*4.f);
    float3 light=float3(.5f,.5f,-.25f);
    float shade=frontSun(surface,light,t);
    float peer=frontSun(surface+light*22.f,light,t);
    float3 cloud=frontSky(eye,d,sun.xyz,t,float3(.41f,.5f,.57f));
    output[3*i+2]=float4(shade,abs(shade-peer),length(cloud),length(a.rgb));

    // Sweep a shore and a vertical wall, using 2x and 4x samples. The
    // ray starts 2.4 to 3.7 blocks off its plane. Generate each linear
    // depth independently, then round the resolve through half precision.
    bool wall=(i&1)!=0, four=(i&2)!=0;
    float offset=2.4f+.01f*float(i/256);
    float z=76.f+.25f*float(i%256);
    float4 dx=(four?float4(.375f,.875f,.125f,.625f):float4(.25f,.75f,.25f,.75f))-.5f;
    float4 dy=(four?float4(.125f,.375f,.625f,.875f):float4(.25f,.75f,.25f,.75f))-.5f;
    dx*=2.f/1280.f;dy*=-2.f/720.f;
    float3 r=wall?float3(offset/z,.007f,1.f):float3(.112f,-offset/z,1.f);
    float3 right=float3(1.305f,0,0),up=float3(0,.734f,0);
    float4 hit=offset/(wall?r.x+dx*right.x:-r.y-dy*up.y);
    float seen=float(half(min(min(hit.x,hit.y),min(hit.z,hit.w))));
    float4 face=wall?float4(-1,0,0,1.5f):float4(0,1,0,1.5f);
    float check=vistaCenterDepth(seen,z,face,r,right,up,dx,dy);
    float obstacle=vistaCenterDepth(seen-.61f,z,face,r,right,up,dx,dy);
    float mono=vistaCenterDepth(seen,z,face,r,right,up,float4(0),float4(0));
    face.w=4.f;
    float glass=vistaCenterDepth(seen,z,face,r,right,up,dx,dy);
    output[3*32768+i]=float4(check-z,obstacle-(seen-.61f),mono-seen,glass-seen);
}
kernel void transitTrial(device float4* values [[buffer(0)]],uint i [[thread_position_in_grid]]){
    float4 event=values[i*4],receiver=values[i*4+1];
    float3 sun=normalize(float3(.963f,.266f,.107f));
    TransitSite site=transitAt(receiver.xyz,sun,event);
    float3 axis=transitRight(sun);
    float3 d=normalize(sun+axis*receiver.w*transitAngle);
    float3 rgb=transitSky(d,sun,site,6.f,.001f);
    float3 opposite=transitSky(-d,sun,site,6.f,.001f);
    TransitSite moved=transitAt(receiver.xyz+float3(239.f,0.f,17.f),sun,
        event-float4(239,0,17,0));
    values[4*i]=float4(site.center,site.radius,site.flux);
    values[4*i+1]=float4(rgb,abs(site.flux-moved.flux));
    values[4*i+2]=float4(opposite,solarFraction(abs(receiver.w),1.145f));
    values[4*i+3]=float4(transitSun(site),transitDay(site));
}
kernel void waterTrial(device float4* values [[buffer(0)]],uint i [[thread_position_in_grid]]){
    float4 a=values[4*i],b=values[4*i+1];
    InterfaceRay split=bendSurface(b.xyz,float3(0,1,0));
    float4 upper=diskPosition(a.xyz,a.w,false);
    float3 below=float3(b.x,-b.y,b.z);
    float4 lower=diskPosition(below*64.f+float3(0,2.f*a.w,0),a.w,true);
    float2 uv=float2(.5f,-.5f);
    float diff=distance(lower.xy*uv+.5f,sampleDisk(below,true));
    float3 A=float3(-.25f,1.f,-.25f),B=float3(.75f,2.f,-.25f),C=float3(-.25f,3.f,.75f);
    float4 dye=float4(.1f,.44f,.76f,.72f);
    uint bad=uint(abs(overhead(A,B,C)-1.75f)>.0001f||abs(overhead(C,B,A)-1.75f)>.0001f||
        overhead(A+3.f,B+3.f,C+3.f)>0.f||overhead(A,A,C)>0.f||
        !flatWater(float3(14.890625f),dye)||flatWater(float3(14.f),dye)||
        flatWater(float3(14.890625f),float4(1))||flatWater(float3(14.890625f,14.4f,14.88f),dye));
    // No evidence, a ceiling, an untrusted map, one implausible vote,
    // a live ceiling behind the viewer, several views and a known bed.
    bad+=uint(waterDecision(0,32,0,0,0,3).x!=0||waterDecision(3,2,3,8,3,3).x!=0||
        waterDecision(0,32,0,0,3,2).x!=0||waterDecision(0,32,2,1,3,1).x!=0||
        any(waterDecision(3,32,0,0,0,2)!=float2(3,1))||
        any(waterDecision(0,32,2,3,0,0)!=float2(2,2))||
        any(waterDecision(0,32,0,0,3,3)!=float2(3,3)));
    values[4*i]=float4(split.air,split.transmission);
    values[4*i+1]=float4(upper.xy*uv+.5f,diff,float(bad));
    values[4*i+2]=float4(split.below,split.critical);
    values[4*i+3]=float4(throughWater(float3(1),float3(0),b.w),upper.w);
}
)METAL";

static id<MTLTexture> field(id<MTLDevice> device,simd_float4 a,simd_float4 b){
    MTLTextureDescriptor* desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                              width:2 height:2 mipmapped:NO];
    desc.usage=MTLTextureUsageShaderRead;
    desc.storageMode=MTLStorageModeShared;
    id<MTLTexture> texture=[device newTextureWithDescriptor:desc];
    simd_float4 values[]={a,b,a,b};
    [texture replaceRegion:MTLRegionMake2D(0,0,2,2) mipmapLevel:0 withBytes:values bytesPerRow:sizeof(values)/2];
    return texture;
}

static constexpr auto receiverChecks=R"METAL(
kernel void verifyReceivers(device uint4* bins [[buffer(0)]],uint i [[thread_position_in_grid]]){
    uint2 q=uint2(i%128,i/128);
    float3 p=float3(int(q.x)-45,int(i%52)+20,int(q.y)-104)+.5f;
    float3 n=0.f;
    n[i%3u]=i&1u?1.f:-1.f;
    float2 light=float2(float(i%15u)/15.f,1.16f);
    uint key=vistaReceiver(p,n,light);
    uint bad=uint(!key||key==vistaReceiver(p,-n,light)||key==vistaReceiver(p+n,n,light)||
        key==vistaReceiver(p,n,light+float2(1.f/15.f,0))||key==vistaReceiver(p,n,light+float2(0,1))||
        key==vistaReceiver(p,n,light+float2(0,.25f))||vistaReceiver(p,normalize(float3(1,1,0)),light)!=0u);
    uint keep2=0,keep4=0;
    for(uint j=0;j<4u;j++){
        keep2+=uint(vistaHold(key,key,19.2f,19.2f,q,j,2));
        keep4+=uint(vistaHold(key,key,19.2f,19.2f,q,j,4));
        bad+=uint(vistaHold(key,key+1u,19.2f,19.2f,q,j,4)||
                  vistaHold(key,key,19.2f,19.2f,q,j,1)||
                  vistaHold(key,key,19.2f,18.4f,q,j,4)||
                  vistaHold(key,key|(3u<<30),19.2f,19.2f,q,j,4)||
                  vistaHold(key,key|(1u<<30),19.2f,19.2f,q,j,2));
    }
    bins[i]=uint4(key,keep2,keep4,bad);
}
)METAL";
static int packets(id<MTLDevice> device,id<MTLCommandQueue> queue){
    MTLCompileOptions* options=[MTLCompileOptions new];
    options.preprocessorMacros=@{@"HZ_RAYS":@0,@"HZ_CLIENT":@1,@"HZ_MID_SPAN":@(VMidSpan)};
    NSError* error=nil;
    NSString* program=[NSString stringWithFormat:@"%s\n%s",VistaShader,receiverChecks];
    auto lib=[device newLibraryWithSource:program options:options error:&error];
    if(!lib)fprintf(stderr,"Ordering: %s\n",error.localizedDescription.UTF8String);
    VERIFY(lib);
    if(device.supportsRaytracing){
        options.preprocessorMacros=@{@"HZ_RAYS":@1,@"HZ_CLIENT":@1,@"HZ_MID_SPAN":@(VMidSpan)};
        auto lenses=[device newLibraryWithSource:program options:options error:&error];
        if(!lenses)fprintf(stderr,"Water surface %.780s\n",error.localizedDescription.UTF8String);
        VERIFY(lenses);
        auto bend=[lenses newFunctionWithName:@"vistaThroughWater"];
        VERIFY(bend&&[device newComputePipelineStateWithFunction:bend error:&error]);
    }
    auto receivers=[lib newFunctionWithName:@"verifyReceivers"];
    VERIFY(receivers);
    auto verify=[device newComputePipelineStateWithFunction:receivers error:&error];
    VERIFY(verify);
    constexpr unsigned cells=128*128;
    auto data=[device newBufferWithLength:cells*sizeof(simd_uint4) options:MTLResourceStorageModeShared];
    VERIFY(data);
    auto cmd=queue.commandBuffer;
    auto enc=cmd.computeCommandEncoder;
    [enc setComputePipelineState:verify];
    [enc setBuffer:data offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(cells,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];
    [cmd commit];[cmd waitUntilCompleted];
    VERIFY(cmd.status==MTLCommandBufferStatusCompleted);
    const auto r=static_cast<const simd_uint4*>(data.contents);
    for(unsigned j=0;j<cells;j++)VERIFY(r[j].x&&r[j].y==2&&r[j].z==3&&!r[j].w);
    printf("Checked %u receiver identities under four frame phases\n",cells);
    auto fn=[lib newFunctionWithName:@"orderRelief"];
    VERIFY(fn);
    auto pass=[device newComputePipelineStateWithFunction:fn error:&error];
    VERIFY(pass);
    for(unsigned n: {1u,31u,32u,33u,255u,256u,257u,29999u,30000u,89999u,90000u}) {
        auto indices=[device newBufferWithLength:8*n+4 options:MTLResourceStorageModeShared];
        auto args=[device newBufferWithLength:20 options:MTLResourceStorageModeShared];
        VERIFY(indices&&args);
        auto words=static_cast<uint32_t*>(indices.contents);
        auto command=static_cast<uint32_t*>(args.contents);
        for(unsigned k=0;k<3;k++){
            memset(command,0xff,20);
            memset(words,0xff,8*n+4);
            for(unsigned i=0;i<n;i++)words[n+i]=k==0?0:k==1?1:((i*145963u)%787u<251u);
            auto buffer=queue.commandBuffer;
            auto encoder=buffer.computeCommandEncoder;
            [encoder setComputePipelineState:pass];
            [encoder setBytes:&n length:sizeof(n) atIndex:0];
            [encoder setBuffer:indices offset:0 atIndex:3];
            [encoder setBuffer:args offset:0 atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [encoder endEncoding];
            [buffer commit];
            [buffer waitUntilCompleted];
            VERIFY(buffer.status==MTLCommandBufferStatusCompleted);
            unsigned total=0;
            for(unsigned i=0;i<n;i++)if(words[n+i]){VERIFY(words[total]==i);total++;}
            VERIFY(command[1]==total&&command[0]==UINT32_MAX&&command[2]==UINT32_MAX&&words[2*n]==UINT32_MAX);
            if(total<n)VERIFY(words[total]==UINT32_MAX);
        }
    }
    puts("33 exact packet order checks passed");
    return 0;
}

// A separate CPU integral, with no circle-overlap or acos formula.
// On each vertical slice the two circles have the same midline.
static double sliceFlux(double d,double r){
    constexpr int cells=8192;
    double covered=0.;
    for(int i=0;i<cells;i++){
        double x=(2.*i+1)/cells-1.;
        covered+=std::sqrt(std::max(0.,std::min(1.-x*x,r*r-(x-d)*(x-d))));
    }
    return 1.-covered*4./(cells*std::acos(-1.));
}
static int eclipse(id<MTLCommandQueue> queue,id<MTLLibrary> lib,id<MTLBuffer> data){
    constexpr unsigned count=8192;
    auto values=static_cast<simd_float4*>(data.contents);
    auto fn=[lib newFunctionWithName:@"transitTrial"];
    NSError* error=nil;
    auto pso=[queue.device newComputePipelineStateWithFunction:fn error:&error];
    VERIFY(pso&&data.length>=4*count*sizeof(simd_float4));
    simd_double3 sun=simd_normalize(simd_double3{.963,.266,.107});
    simd_double3 east=simd_normalize(simd_double3{-sun.z,0,sun.x});
    simd_double3 up=simd_cross(east,sun);
    for(unsigned i=0;i<count;i++){
        bool center=i<256;
        double phase=center?0.:(int(i%701)-350)*.007;
        simd_float4 event={center?0.f:34.25f,center?0.f:79.f,center?0.f:-78.3f,(float)(phase+4.)};
        float width=i<1024?37.f:8.f;
        simd_float4 receiver=center?simd_float4{0,0,0,0}:simd_float4{
            width*(int(i%413)-201),float(i%314)-76.f,width*(int((i*13)%331)-160),0.f};
        receiver.w=float(i%256)/100.f;
        values[4*i]=event;values[4*i+1]=receiver;
    }
    auto cmd=queue.commandBuffer;
    auto enc=cmd.computeCommandEncoder;
    [enc setComputePipelineState:pso];
    [enc setBuffer:data offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    VERIFY(cmd.status==MTLCommandBufferStatusCompleted);
    double worst=0.;
    unsigned partial=0,dark=0,full=0;
    for(unsigned i=0;i<count;i++){
        auto a=values[4*i],b=values[4*i+1],c=values[4*i+2],light=values[4*i+3];
        for(int k=0;k<4;k++)VERIFY(std::isfinite(a[k])&&std::isfinite(b[k])&&std::isfinite(c[k])&&std::isfinite(light[k]));
        VERIFY(b.w<.00002f&&a.w>=0.f&&a.w<=1.f&&simd_reduce_min(b.xyz)>=0.f&&simd_reduce_min(c.xyz)>=0.f);
        if(i<256){
            VERIFY(a.w==0.f&&light.w==0.f&&c.w>=0.f&&c.w<=1.f);
            if(i>0)VERIFY(c.w+.000005f>=values[4*(i-1)+2].w);
            if(i<=14)VERIFY(c.w==0.f);
            if(i>=215)VERIFY(c.w==1.f);
            continue;
        }
        double width=i<1024?37.:8.;
        simd_double3 p={width*(int(i%413)-201)+34.25,double(i%314)+3.,width*(int((i*13)%331)-160)-78.3};
        double phase=(int(i%701)-350)*.007;
        double distance=720.-.073*simd_dot(p,sun);
        if(distance<=.072){VERIFY(a.w==1.f);continue;}
        double x=(phase*720.-simd_dot(p,east))/distance;
        double y=-simd_dot(p,up)/distance;
        double d=std::hypot(x,y),r=1.145*720./distance;
        VERIFY(std::abs(a.x-x)<.00012*(1.+std::abs(x))&&std::abs(a.y-y)<.00012*(1.+std::abs(y)));
        if(d<r-1.){VERIFY(a.w==0.);dark++;}
        else if(d>r+1.){VERIFY(a.w==1.);full++;}
        else{
            double delta=std::abs(a.w-sliceFlux(d,r));
            worst=std::fmax(worst,delta);
            VERIFY(delta<.00008);partial++;
        }
    }
    VERIFY(partial>1000&&dark>10&&full>500);
    VERIFY(values[1].z<.01f&&values[116*4+1].z>.5f);
    printf("Eclipse %u receivers, %u full, %u partial, %u dark, max energy error %.8f\n",
           count,full,partial,dark,worst);
    return 0;
}

// Build rays from air in double precision. Snell and the rasterized
// projection independently have to invert the same two-segment path.
static int sky(id<MTLCommandQueue> queue,id<MTLLibrary> library,id<MTLBuffer> data){
    constexpr unsigned N=256*128;
    NSError *err=nil;
    auto fn=[library newFunctionWithName:@"skyTrial"];
    auto pass=[queue.device newComputePipelineStateWithFunction:fn error:&err];
    simd_float4 cutout={.30f,.30f,.30f,2.5f};
    auto tile=field(queue.device,cutout,cutout);
    VERIFY(pass&&tile&&data.length>=(N*2+1)*sizeof(simd_float4));
    auto cmd=queue.commandBuffer;auto enc=cmd.computeCommandEncoder;
    [enc setComputePipelineState:pass];[enc setBuffer:data offset:0 atIndex:0];
    [enc setTexture:tile atIndex:0];
    [enc dispatchThreads:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    VERIFY(cmd.status==MTLCommandBufferStatusCompleted);
    auto out=static_cast<const simd_float4*>(data.contents);
    auto gate=out[N*2];
    VERIFY(simd_all(gate.xyz==1.f)&&std::abs(gate.w-.914f)<.0001f);
    puts("Daylight bounce altered the lit control and left the night exposure unchanged.");
    double step=0,drift=0;
    unsigned green=0,violet=0;
    for(unsigned i=0;i<N;i++){
        auto c=out[2*i],v=out[2*i+1];
        VERIFY(simd_reduce_min(c)>=0.f&&simd_reduce_max(c)<2.f&&c.w<.0001f);
        VERIFY(std::isfinite(simd_reduce_add(c+v))&&v.z>.05f&&v.w>0.f&&v.w<1.04f);
        green+=c.y>.08f&&c.y>c.z;violet+=c.x>.015f&&c.z>c.y&&c.x>c.y;
        step+=v.x;drift+=v.y;
    }
    printf("Sky %u green and %u violet rays, mean 60 Hz step %.6f, one second %.6f\n",green,violet,step/N,drift/N);
    VERIFY(green>1000&&violet>500&&step<.01*N&&drift>8.*step);
    return 0;
}

static int water(id<MTLDevice> device,id<MTLCommandQueue> queue,id<MTLLibrary> library,id<MTLBuffer> data){
    constexpr unsigned count=32768;
    constexpr double eta=4./3.;
    const double pi=std::acos(-1.);
    auto bin=static_cast<simd_float4*>(data.contents);
    auto fn=[library newFunctionWithName:@"waterTrial"];
    NSError* error=nil;
    auto pass=[device newComputePipelineStateWithFunction:fn error:&error];
    VERIFY(pass&&data.length>=4*count*sizeof(simd_float4));
    double worst=0,angular=0;
    unsigned tir=0;
    for(int round=0;round<2;round++){
        for(unsigned i=0;i<count;i++){
            double air=(i%4096u)*pi/8192.;
            double theta=i>=count/2?air:std::asin(std::sin(air)/eta);
            double yaw=2*pi*std::fmod(i*.61803398875,1.);
            double dx=std::sin(yaw),dz=std::cos(yaw);
            double h=.032+26.*(i%293)/292.,a=.125+2048.*(i%173)/172.;
            double d=h*std::tan(theta)+a*std::tan(air);
            double st=std::sin(theta),ct=std::cos(theta);
            if(!round){
                bin[4*i]={(float)(d*dx),(float)(a+h),(float)(d*dz),(float)h};
                bin[4*i+1]={(float)(st*dx),(float)ct,(float)(st*dz),(float)h};
                continue;
            }
            auto result=bin[4*i],uv=bin[4*i+1],reflection=bin[4*i+2],absorbed=bin[4*i+3];
            VERIFY(uv.z<1.e-6f&&uv.w==0&&absorbed.w==1);
            VERIFY(std::abs(reflection.y+ct)<1.e-6&&std::abs(reflection.x-st*dx)<1.e-6&&
                   std::abs(reflection.z-st*dz)<1.e-6);
            VERIFY(std::abs(absorbed.x-std::exp(-.155*h))<2.e-6&&absorbed.x<absorbed.y&&absorbed.y<absorbed.z);
            if(i<count/2){
                double r=std::tan(air*.5);
                double du=(uv.x-.25)/.243-r*dx,dv=(.5-uv.y)/.486-r*dz;
                worst=std::fmax(worst,std::hypot(du,dv));
                VERIFY(std::hypot(du,dv)<.000125);
            }
            double k=1.-eta*eta*st*st;
            VERIFY(std::abs(reflection.w-k)<1.e-6&&result.w>=0.f&&result.w<=1.f);
            if(k<=0.){VERIFY(result.w==0);tir++;continue;}
            double ca=std::sqrt(k);
            double rs=(eta*ct-ca)/(eta*ct+ca),rp=(eta*ca-ct)/(eta*ca+ct);
            double error=std::abs(result.y-ca);
            angular=std::fmax(angular,error);
            VERIFY(error<.0006&&std::abs(result.x-eta*st*dx)<1.e-6&&std::abs(result.z-eta*st*dz)<1.e-6);
            VERIFY(std::abs(result.w-(1.-(rs*rs+rp*rp)/2.))<.0035);
        }
        if(!round){
            auto command=queue.commandBuffer;
            auto encoder=command.computeCommandEncoder;
            [encoder setComputePipelineState:pass];
            [encoder setBuffer:data offset:0 atIndex:0];
            [encoder dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [encoder endEncoding];[command commit];[command waitUntilCompleted];
            VERIFY(command.status==MTLCommandBufferStatusCompleted);
        }
    }
    VERIFY(tir>7000);
    printf("Snell %u rays, %u total reflections, worst vertical %.7f disk %.7f\n",count,tir,angular,worst);
    return 0;
}

int main(){
    @autoreleasepool {
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue=[device newCommandQueue];
        NSError* error=nil;
        NSString* code=[NSString stringWithFormat:@"%s\n%s",BLShader,trials];
        MTLCompileOptions* options=[MTLCompileOptions new];
        options.preprocessorMacros=@{@"BL_SAMPLES":@2,@"BL_DIAGNOSTIC":@1};
        id<MTLLibrary> library=[device newLibraryWithSource:code options:options error:&error];
        if(!library)fprintf(stderr,"Compile: %s\n",error.localizedDescription.UTF8String);
        VERIFY(library);
        auto fn=[library newFunctionWithName:@"weatherTrial"];
        auto pass=[device newComputePipelineStateWithFunction:fn error:&error];
        constexpr unsigned points=256*128;
        auto data=[device newBufferWithLength:sizeof(simd_float4)*4*points options:MTLResourceStorageModeShared];
        simd_float4 raw={0,0,0,105.25f},geo={.1f,.2f,0,4.5f};
        auto src=field(device,raw,raw),geometry=field(device,geo,geo);
        auto map=field(device,simd_float4{0,1,1,1},simd_float4{1,1,1,1});
        VERIFY(pass&&src&&geometry&&map&&data);
        auto command=queue.commandBuffer;
        auto encoder=command.computeCommandEncoder;
        [encoder setComputePipelineState:pass];
        [encoder setBuffer:data offset:0 atIndex:0];
        [encoder setTexture:src atIndex:0];
        [encoder setTexture:geometry atIndex:1];
        [encoder setTexture:map atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(points,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        VERIFY(command.status==MTLCommandBufferStatusCompleted);
        auto values=static_cast<const simd_float4*>(data.contents);
        unsigned changed=0,wet=0,shaded=0,bright=0,hazy=0;
        for(unsigned j=0;j<points;j++){
            auto water=values[3*j],rain=values[3*j+1],cloud=values[3*j+2];
            auto error=values[3*points+j];
            VERIFY(simd_length_squared(error)<1.e-9f);
            for(int k=0;k<4;k++)
                VERIFY(std::isfinite(water[k])&&std::isfinite(rain[k])&&std::isfinite(cloud[k]));
            if(water.y>=.0001f||water.z!=0||water.w>=.0001f)
                fprintf(stderr,"Shore %u, weight %.6f, residual %.6f, occlusion %.6f, alpha %.6f\n",
                        j,water.x,water.y,water.z,water.w);
            VERIFY(water.y<.0001f&&water.z==0&&water.w<.0001f);
            VERIFY(rain.x>=rain.y&&rain.y>=0&&rain.z==0&&rain.x<=1);
            VERIFY(cloud.y<.00001f&&cloud.z>0&&cloud.w>0);
            wet+=rain.x>.01f;changed+=rain.w>.01f;
            shaded+=cloud.x<.42f;bright+=cloud.x>.8f;
            hazy+=water.x>.07f&&water.x<.92f;
        }
        printf("Weather %u rays, %u drops, %u time changes, %u shaded, %u bright, %u mixed shore\n",
               points,wet,changed,shaded,bright,hazy);
        VERIFY(wet>70&&changed>100&&shaded>400&&bright>400&&hazy>400);
        printf("MSAA plane checks %u matches, %u rejected controls\n",points,3*points);
        VERIFY(sky(queue,library,data)==0);
        VERIFY(eclipse(queue,library,data)==0);
        VERIFY(water(device,queue,library,data)==0);
        VERIFY(packets(device,queue)==0);
    }
    return 0;
}
