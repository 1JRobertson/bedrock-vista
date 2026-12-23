#include <metal_stdlib>
using namespace metal;
// Smooth noise with a periodic domain so the accepted first chunk can
// change on any frame. Hash integers to avoid stripes at negative origins.
inline float hashCell(uint2 c) {
    uint h=(c.x*0x9e3779b9u)^(c.y*0x85ebca6bu);
    h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
    return float(h>>8)*(1.f/16777216.f);
}
inline float ripples(float2 uv,uint cells) {
    uint mask=cells-1u;
    uint2 p=uint2(int2(floor(uv)))&mask;
    uint2 q=(p+1u)&mask;
    float2 t=fract(uv);
    t=t*t*(3.f-2.f*t);
    return mix(mix(hashCell(p),hashCell(uint2(q.x,p.y)),t.x),
               mix(hashCell(uint2(p.x,q.y)),hashCell(q),t.x),t.y)-.5f;
}

// Two curtains seen on a distant cylinder. Move the magnetic flow along
// a world-space bearing so that turning the camera and looking into the
// lake see exactly the same sky. Optical emission is in linear RGB.
inline float3 northern(float3 ray,float time) {
    if(ray.y<=.005f || ray.y>.97f)return 0.f;
    float h=ray.y;
    float2 p=normalize(ray.xz+float2(.068f,-.12f)*h);
    float2 bend=float2(dot(p,float2(.75f,-.66f)),dot(p,float2(.66f,.75f)));
    float t=time*.11f;
    float3 result=0;
    for(int layer=0;layer<2;layer++) {
        float offset=layer*3.2f;
        float a=bend.x, b=bend.y;
        float k=a+.058f*sin(8.f*a+3.2f*b+t+offset)+.015f*cos(16.f*b-2.f*t+offset);
        float crest=.268f+.185f*layer+.12f*sin(3.67f*k+1.86f*b+.5f*t+offset)
                   +.053f*sin(11.7f*k-5.8f*b-.49f*t+offset)+.017f*cos(25.f*k+1.7f*t);
        // Fold the lower fringe in places. Ray direction, not screen
        // coordinates, fixes both the fold and its reflection.
        float gather=.5f+.5f*sin(7.4f*k+2.1f*b+.67f*t+offset);
        float curl=sin(32.f*k+4.f*b-.81f*t+3.f*sin(k*8.f+t));
        crest+=.025f*curl*gather;
        float drift=k*1.6f+b*.57f+.019f*curl*gather;
        float2 along=float2(drift,b)*float2(31.f,12.f)+float2(2.f*t,offset);
        float wide=ripples(along,256);
        float fine=ripples(along*5.3f+float2(-2.f*t,t),256);
        float strands=saturate(.55f+.83f*wide+.39f*fine+.067f*sin(327.f*drift+10.f*t));
        float envelope=.56f+.43f*sin(5.9f*k+1.6f*b-t+offset);
        float v=(h-crest)*mix(1.43f,.70f,strands);
        float base=smoothstep(-.009f,.023f,v);
        float peak=exp2(-10.f*abs(v))*base;
        float veil=exp2(-11.f*abs(v-.031f));
        float3 low=mix(float3(.016f,1.f,.48f),float3(.032f,.44f,.91f),float(layer));
        float3 high=float3(.51f,.075f,.90f);
        float3 tint=mix(low,high,smoothstep(.034f,.213f,v));
        result+=tint*(1.04f*peak*strands+.043f*veil)*envelope;
        // A fine pearly leading edge separates active folds from
        // the softer, taller violet rays. Avoid a uniform bright rim.
        float lip=exp2(-76.f*abs(v-.013f))*(.22f+.78f*gather);
        result+=float3(.13f,.56f,.36f)*lip*strands*envelope;
    }
    return result*smoothstep(.005f,.11f,h)*(1.f-smoothstep(.65f,.93f,h));
}
