#include <metal_stdlib>
using namespace metal;

// The client, the independent renderer and the reflected view sample
// this same advected volume. Position is always in map blocks. The
// explicitly selected storm does not change simulation time or weather.
inline float frontHash(int2 x) {
    uint r=uint(x.x)*0x8da6b343u+uint(x.y)*0xd8163841u;
    r=(r^(r>>16))*0x7feb352du;
    r=(r^(r>>15))*0x846ca68bu;
    return float((r^(r>>16))>>8)*(1.f/16777216.f);
}
inline float frontNoise(float2 x) {
    int2 a=int2(floor(x));
    float2 s=fract(x);
    s=s*s*(3.f-2.f*s);
    return mix(mix(frontHash(a),frontHash(a+int2(1,0)),s.x),
               mix(frontHash(a+int2(0,1)),frontHash(a+1),s.x),s.y);
}
// The standalone light pass has no wind table. Keep that fragment
// program independent of device addresses, including on the dry path.
#if defined(BL_SAMPLES)
#define HZ_CACHE_INPUT
#define HZ_CACHE_PASS
#else
#define HZ_CACHE_INPUT ,device const float2* cache=nullptr
#define HZ_CACHE_PASS ,cache
// Optional world-space memoization. One entry for every four-block
// voxel cell. Fall through to exactly the same function at the edge.
inline int weatherIndex(float2 world,device const float2* cache) {
    int2 p=int2(floor(world*.25f))-int2(cache[0]);
    if(all(uint2(p)<uint2(768)))return 1+p.x+768*p.y;
    // Only the native renderer supplies a cache. The second square
    // follows the sunlight path, which can fall behind the camera.
    int2 q=int2(floor(world*.25f))-int2(cache[1+768*768]);
    return all(uint2(q)<uint2(512))?2+768*768+q.x+512*q.y:-1;
}
#endif
inline float frontCell(float2 world,float t HZ_CACHE_INPUT) {
#if !defined(BL_SAMPLES)
    if(cache){int i=weatherIndex(world,cache);if(i>=0)return cache[i].y;}
#endif
    float2 p=(floor(world*.25f)*4.f-float2(3.73f,1.66f)*t)*.0085f;
    float2 q=float2(.8f*p.x-.6f*p.y,.6f*p.x+.8f*p.y);
    return .57f*frontNoise(p)+.31f*frontNoise(q*2.86f+47.f)+.12f*frontNoise(p*7.4f-t*.050f);
}
inline float frontSun(float3 p,float3 light,float t HZ_CACHE_INPUT) {
    if(p.y>=356.f)return 1.f;
    float2 at=p.xz+(338.f-p.y)*light.xz/max(.14f,light.y);
    float cloud=frontCell(at,t HZ_CACHE_PASS);
    return 1.f-.88f*smoothstep(.22f,.66f,cloud)*smoothstep(0.f,26.f,356.f-p.y);
}
// Three stepped extinction samples with a directional shadow tap.
// Integrate from back to front. A ray looking along the sheet crosses
// a longer path, so each layer has a larger optical depth.
inline float3 frontSky(float3 p,float3 d,float3 light,float t,float3 horizon HZ_CACHE_INPUT) {
    if(d.y<=.007f||p.y>=356.f)return horizon;
    float3 sum=horizon;
    float mu=saturate(dot(d,light));
    float scatter=.28f+.57f*pow(mu,6.f)+1.44f*pow(mu,64.f);
    float2 sun=light.xz/max(.15f,light.y);
    for(int i=2;i>=0;i--) {
        float h=323.f+float(i)*14.f;
        if(h<=p.y)continue;
        float2 q=p.xz+(h-p.y)*d.xz/d.y;
        float cell=frontCell(q,t HZ_CACHE_PASS);
        float density=smoothstep(.217f+float(i)*.078f,.609f+float(i)*.06f,cell);
        if(density<.005f)continue;
        float optical=density*1.66f/(.34f+d.y);
        float toward=frontCell(q+sun*(9.f+5.f*i),t HZ_CACHE_PASS);
        float transmission=exp2(-7.9f*max(.0f,toward-.28f));
        float3 rim=float3(1.02f,.916f,.77f)*scatter*transmission;
        float3 cloud=mix(float3(.061f,.106f,.158f),float3(.20f,.298f,.38f),float(i)*.5f)+rim;
        sum=mix(sum,cloud,1.f-exp2(-optical));
    }
    return mix(horizon,sum,smoothstep(.007f,.167f,d.y));
}
#undef HZ_CACHE_INPUT
#undef HZ_CACHE_PASS
// Motion-blurred raindrops in world space. Shear the horizontal
// coordinates by y so each falling drop stays in one column despite
// wind. Intersect the ray with two offset sets of column planes. Clip
// each streak against the first visible surface in metres.
inline float frontRain(float3 eye,float3 ray,float distance,float time,float cone) {
    if(distance<=.56f||eye.y>351.f)return 0.f;
    const float2 slope=float2(-.165f,-.067f);
    float2 a=eye.xz-slope*eye.y,b=ray.xz-slope*ray.y;
    float result=0.f;
    for(int axis=0;axis<2;axis++){
        float rate=b[axis];
        if(abs(rate)<.035f)continue;
        float step=axis?3.82f:3.14f;
        float first=floor(a[axis]/step-.5f)*step+.5f*step;
        float ahead=first+(rate>0.f?step:0.f);
        for(int i=0;i<3;i++){
            float plane=ahead+copysign(float(i)*step,rate);
            float depth=(plane-a[axis])/rate;
            if(depth>=min(distance+.22f,23.f))break;
            float along=(a[1-axis]+depth*b[1-axis])*4.74f;
            int2 column=int2(int(floor(along)),int(floor(plane/step))+axis*3497);
            float seed=frontHash(column);
            float x=abs(fract(along)-(.134f+.732f*seed));
            float w=clamp(depth*cone*4.74f,.013f,.354f);
            if(x>w)continue;
            float drop=(eye.y+depth*ray.y+time*(12.8f+seed*2.77f))*.71f+seed*31.f;
            float y=abs(fract(drop)-.5f);
            float gate=frontHash(column+int2(277,int(floor(drop))));
            float opacity=smoothstep(.53f,.91f,gate)*smoothstep(.55f,2.2f,depth)*
                smoothstep(0.f,.42f,distance-depth)*(1.f-smoothstep(8.f,23.f,depth));
            result+=opacity*(1.f-smoothstep(.006f,w,x))*(1.f-smoothstep(.033f,.124f,y))*
                    min(1.f,.036f/w)*smoothstep(.035f,.32f,abs(rate));
        }
    }
    return min(result,1.f);
}
