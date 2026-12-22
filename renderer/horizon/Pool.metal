// Irradiance through a periodic free surface. Every observer uses the
// same normals, including the reflected sky and a swimmer below water.
#include <metal_stdlib>
using namespace metal;

inline float3 poolNormal(float2 uv,float t,float rain){
    float wind=ripples(uv*8.f+t*float2(.17f,-.09f),8);
    float crossWind=ripples(uv*16.f+t*float2(-.22f,.21f),16);
    float2 fine=float2(ripples(uv*64.f+wind+t*float2(.57f,.34f),64),
                       ripples(uv*128.f+crossWind+t*float2(-.78f,.32f),128));
    float4 omega=float4(dot(uv,float2(7,3)),dot(uv,float2(-3,11)),
                        dot(uv,float2(19,6)),dot(uv,float2(-8,23)))*6.28318531f;
    float4 d=sin(omega+float4(1.21f,.88f,-1.63f,1.41f)*t+
                 float4(wind,crossWind,crossWind,-wind)*float4(2.5f,2.1f,3.6f,4.9f));
    float2 slope=float2(dot(d,float4(.017f,-.008f,.009f,-.003f)),
                        dot(d,float4(.007f,.020f,.004f,.008f)));
    slope+=float2(wind,crossWind)*.021f+fine*.037f;
    slope+=rain*(.73f*slope+.051f*fine);
    return normalize(float3(slope.x,1.f,slope.y));
}

// Reconstruct the upward normal from two filtered signed components.
inline float3 poolSurface(texture2d<half> slopes,float2 uv){
    constexpr sampler linear(coord::normalized,address::repeat,filter::linear);
    float2 g=float2(slopes.sample(linear,uv,level(0)).xy);
    return float3(g.x,sqrt(max(0.f,1.f-dot(g,g))),g.y);
}
// Horizontal displacement per unit of vertical depth. The key points
// toward the sun. Snell's law sends the transmitted ray down into water.
inline float2 poolPath(float3 key,float3 normal){
    float3 ray=refract(-key,normal,.75f);
    return ray.xz/max(.25f,-ray.y);
}
inline float2 poolFlat(float3 key){
    return -.75f*key.xz*rsqrt(.4375f+.5625f*key.y*key.y);
}
constant uint poolWidth=128u;
constant uint poolLayers=8u;
constant uint poolOne=128u;
struct PoolState {float4 sun;float4 weather;};

inline void deposit(device atomic_uint* counts,uint2 q,uint value){
    uint2 at=q&(poolWidth-1u);
    atomic_fetch_add_explicit(counts+at.x+poolWidth*at.y,value,memory_order_relaxed);
}
// 256 x 256 equal packets across one 16-block repeat. Subtract the
// flat-water drift before interpolating through depth. Without this
// moving coordinate the light pattern jumps sideways at layer changes.
kernel void poolLight(device atomic_uint* counts [[buffer(0)]],
                      texture2d<half,access::write> slopes [[texture(0)]],
                      constant PoolState& state [[buffer(1)]],
                      uint2 q [[thread_position_in_grid]]){
    if(any(q>=2u*poolWidth))return;
    float2 uv=(float2(q)+.5f)/float(2u*poolWidth);
    float3 key=state.sun.xyz;
    float3 n=poolNormal(uv,state.weather.x,state.weather.y);
    slopes.write(half4(half2(n.xz),0.h,1.h),q);
    if(state.sun.y<=.015f||state.sun.w<=0.f)return;
    float2 delta=(poolPath(key,n)-poolFlat(key))*(float(poolWidth)/16.f)*state.weather.z;
    float2 base=uv*float(poolWidth)-.5f;
    // Seven fractional bits on each axis. Even if all 65,536 rays
    // arrive at one texel, the total 2^30 fits in a 32-bit word.
    for(uint i=0;i<poolLayers;i++){
        float2 target=base+delta*float(i+1u);
        uint2 cell=uint2(int2(floor(target)));
        uint2 f=uint2(round(fract(target)*float(poolOne)));
        uint2 b=poolOne-f;
        device atomic_uint* sheet=counts+i*poolWidth*poolWidth;
        deposit(sheet,cell,b.x*b.y);
        deposit(sheet,cell+uint2(1,0),f.x*b.y);
        deposit(sheet,cell+uint2(0,1),b.x*f.y);
        deposit(sheet,cell+1u,f.x*f.y);
    }
}
kernel void poolResolve(device const uint* counts [[buffer(0)]],
                        texture3d<half,access::write> flux [[texture(0)]],
                        uint3 q [[thread_position_in_grid]]){
    if(any(q>=uint3(poolWidth,poolWidth,poolLayers)))return;
    uint charge=counts[q.x+poolWidth*(q.y+poolWidth*q.z)];
    float energy=float(charge)/float(4u*poolOne*poolOne);
    flux.write(half4(min(energy,16384.f)),q);
}
// The unperturbed irradiance already exists in the material. Add
// a signed change, including places which lost light to a neighbor.
// The projected solar disk and scattering lower contrast with depth.
inline float poolChange(texture3d<half> flux,float2 bed,float depth,float3 key,float range){
    if(depth<=0.f||depth>=10.f||key.y<=.015f||range>=18.f)return 0.f;
    constexpr sampler linear(coord::normalized,s_address::repeat,t_address::repeat,
                             r_address::clamp_to_edge,filter::linear);
    float2 local=(bed-depth*poolFlat(key))*(1.f/16.f);
    float3 pos=float3(local,(depth-.5f)/float(poolLayers));
    float relative=float(flux.sample(linear,pos,level(0)).r)-1.f;
    float fall=saturate(depth)*(1.f-smoothstep(3.f,10.f,depth));
    float visible=(1.f-smoothstep(11.f,18.f,range))*smoothstep(.015f,.24f,key.y);
    return relative*fall*visible;
}
