// The refracted upper hemisphere and the reflected lower hemisphere
// are stored as two adjacent stereographic disks in the mirror pass.
// Coordinates are relative to the current eye, +Y up.
#include <metal_stdlib>
using namespace metal;
constant float waterIndex=1.33333333f;
struct InterfaceRay {float3 air,below;float transmission,critical;};

inline InterfaceRay bendSurface(float3 direction,float3 normal){
    float c=clamp(dot(direction,normal),0.f,1.f);
    float d=1.f-waterIndex*waterIndex*max(0.f,1.f-c*c);
    float a=sqrt(max(0.f,d));
    float3 refracted=waterIndex*direction+(a-waterIndex*c)*normal;
    float rs=(waterIndex*c-a)/max(.00001f,waterIndex*c+a);
    float rp=(waterIndex*a-c)/max(.00001f,waterIndex*a+c);
    float transmission=d>0.f?saturate(1.f-.5f*(rs*rs+rp*rp)):0.f;
    return InterfaceRay{refracted,reflect(direction,normal),transmission,d};
}
inline float2 waterDisk(float3 ray){
    return ray.xz/(1.f+abs(ray.y));
}
inline float2 diskUV(float3 ray,bool reflected){
    return float2(reflected?.75f:.25f,.5f)+waterDisk(ray)*float2(.25f,-.5f);
}

// Solve for the ray through a point above a flat interface. Let r be
// tan(theta_air/2). Horizontal distance is the sum of two terms
// h*tan(theta_water) + a*tan(theta_air). The two tangents follow
// from stereographic projection and Snell's law. The sum is strictly
// increasing for 0 <= r < 1. Twelve halvings bound disk error by
// 1/8192 regardless of near-horizon slope. No grazing division by zero.
inline float2 aboveDisk(float3 p,float h){
    float d=length(p.xz),a=max(0.f,p.y-h);
    if(d<.00001f)return 0.f;
    float lo=0.f,hi=1.f;
    for(int k=0;k<12;k++){
        float r=(lo+hi)*.5f;
        float sine=2.f*r/(1.f+r*r);
        float through=h*sine*rsqrt(waterIndex*waterIndex-sine*sine);
        bool before=(d-through)*(1.f-r*r)>a*2.f*r;
        lo=before?r:lo;hi=before?hi:r;
    }
    return p.xz*(.5f*(lo+hi)/d);
}
inline float4 diskPosition(float3 p,float h,bool below){
    float3 offset=p-float3(0,2.f*h,0);
    float2 xy=below?offset.xz/max(.0001f,length(offset)+abs(offset.y)):aboveDisk(p,h);
    float range=length(below?offset:p);
    return float4((below?.5f:-.5f)+.486f*xy.x,.972f*xy.y,range/(range+8.f),1.f);
}
inline float2 sampleDisk(float3 ray,bool below){
    float2 center=float2(below?.75f:.25f,.5f);
    return center+.972f*(diskUV(ray,below)-center);
}
inline float3 throughWater(float3 source,float3 volume,float distance){
    float3 extinction=float3(.155f,.073f,.045f);
    float3 transmission=exp(-max(distance,0.f)*extinction);
    return mix(volume,source,transmission);
}
inline float liquidHeight(device const uint* table){
    return table[1]==0xffffffffu?0.f:float(table[1])*(1.f/4096.f);
}

// Intersect an upward ray at the camera with a triangle's XZ
// projection. A half-open voxel edge is shared with the next tile.
// Accept either winding and reject vertical or degenerate triangles.
inline float columnCross(float2 a,float2 b){return a.x*b.y-a.y*b.x;}
inline float overhead(float3 a,float3 b,float3 c){
    float3 w=float3(columnCross(b.xz,c.xz),columnCross(c.xz,a.xz),columnCross(a.xz,b.xz));
    float area=w.x+w.y+w.z;
    if(abs(area)<.00001f||any(w*sign(area)<-1.e-6f))return -1.f;
    return dot(w,float3(a.y,b.y,c.y))/area;
}
inline bool flatWater(float3 y,float4 dye){
    return abs(fract(y.x)-.8888889f)<.022f&&all(abs(y.yz-y.xx)<.01f)&&
           dye.a>.30f&&dye.a<.94f&&dye.b>dye.r+.07f&&dye.b>dye.g*.84f;
}
// Return the chosen evidence along with depth so a proof can distinguish
// an observed column from the sparse survey and the screen-space vote.
inline float2 waterDecision(float column,float cover,float best,uint support,float mapped,uint flags){
    bool fog=(flags&2u)!=0u;
    bool live=column>0.f&&column<cover;
    bool window=support>=3u||(support&&mapped>0.f&&abs(best-mapped)<.07f);
    if(live&&(fog||(support&&abs(best-column)<.07f)))return float2(column,1.f);
    if(window&&best<cover)return float2(best,2.f);
    if(fog&&(flags&1u)&&mapped>0.f&&mapped<cover)return float2(mapped,3.f);
    return 0.f;
}
