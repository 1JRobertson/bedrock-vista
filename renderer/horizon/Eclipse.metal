// An art-directed finite occulting disk and a distant solar disk.
// All lengths are in blocks. Every eye, water reflection, atmospheric
// sample and terrain receiver evaluates the same parallel disk planes.
#include <metal_stdlib>
using namespace metal;
constant float transitAngle=.073f;          // tangent of the solar radius
constant float transitFootprint=720.f;      // one projected radius
constant float transitMoon=1.145f;          // moon radius in the same plane

struct TransitSite {
    float2 center;                         // offsets in solar radii
    float radius;
    float flux;
};
inline float3 transitRight(float3 key){
    float3 v=float3(-key.z,0.f,key.x);
    return dot(v,v)<.000001f?float3(1,0,0):normalize(v);
}
// Area of the exposed sun, normalized to 1 at first and last contact.
// Clamp both inverse-trig inputs explicitly near contact. Outside
// the partial phase no division or inverse trig is needed.
inline float solarFraction(float d,float r){
    if(d>=1.f+r)return 1.f;
    if(d<=abs(1.f-r))return max(0.f,1.f-r*r);
    float x=clamp(.5f*(d+(1.f-r*r)/d),-1.f,1.f);
    float chord=sqrt(max(0.f,1.f-x*x));
    float angle=acos(x);
    float other=acos(clamp((d-x)/r,-1.f,1.f));
    return saturate(1.f-(angle+r*r*other-d*chord)*.31830988618f);
}
inline TransitSite transitAt(float3 local,float3 key,float4 event){
    float3 x=transitRight(key);
    float3 y=cross(x,key);
    float3 delta=(local+event.xyz)*(1.f/transitFootprint);
    float plane=1.f-dot(delta,key)*transitAngle;
    if(plane<=.0001f)return TransitSite{float2(8.f),0.f,1.f};
    float2 axis=(float2(event.w-4.f,0.f)-float2(dot(x,delta),dot(y,delta)))/plane;
    float r=transitMoon/plane;
    return TransitSite{axis,r,solarFraction(length(axis),r)};
}
inline float transitDay(TransitSite site){return sqrt(saturate(site.flux));}
inline float3 transitFill(TransitSite site){
    float u=transitDay(site);
    return mix(float3(.145f,.205f,.356f),float3(.88f,.945f,1.f),u);
}
inline float3 transitSun(TransitSite site){
    return float3(1.f,mix(.61f,.855f,site.flux),mix(.312f,.716f,site.flux))*site.flux;
}
inline float transitHash(int2 cell){
    uint v=uint(cell.x)*1664525u+uint(cell.y)*1013904223u+84627231u;
    v=(v^(v>>16))*2246822519u;
    return float((v^(v>>13))>>8)*5.96046448e-8f;
}
inline float transitRidge(float2 p){
    int2 index=int2(floor(p));
    float2 t=fract(p);t=t*t*(3.f-2.f*t);
    return mix(mix(transitHash(index),transitHash(index+int2(1,0)),t.x),
               mix(transitHash(index+int2(0,1)),transitHash(index+1),t.x),t.y);
}
// The horizon remains sunlit from beyond the shadow. The local air
// loses direct scattering first, then the twilight belt becomes visible.
inline float3 transitAir(float3 d,float3 key,TransitSite site){
    float y=max(d.y,0.f);
    float below=smoothstep(.01f,.32f,-d.y);
    float edge=exp(-8.8f*y);
    float alignment=saturate(dot(d,key));
    float3 noon=mix(float3(.091f,.284f,.593f),float3(1.04f,.755f,.452f),edge);
    noon+=float3(.47f,.285f,.125f)*pow(alignment,7.f);
    float3 shadow=mix(float3(.0016f,.0045f,.017f),float3(.028f,.051f,.109f),exp(-5.7f*y));
    float belt=exp(-37.f*abs(d.y-.009f));
    float3 ring=float3(.82f,.194f,.054f)*belt+float3(.22f,.063f,.109f)*edge;
    float u=transitDay(site);
    float3 atmosphere=mix(shadow+ring,noon,u*(.60f+.40f*u));
    return mix(atmosphere,mix(float3(.037f,.048f,.095f),float3(.303f,.462f,.713f),u),below);
}
inline float3 transitStars(float3 d,float cone){
    float scale=459.f;
    float2 p=d.xz*(scale/(1.f+abs(d.y)));
    int2 cell=int2(floor(p));
    float shine=transitHash(cell);
    float flux=smoothstep(.9968f,1.f,shine);
    float2 xy=fract(p)-.5f;
    float3 color=mix(float3(1.f,.723f,.47f),float3(.452f,.69f,1.f),transitHash(cell+532));
    return color*flux*exp(-dot(xy,xy)*clamp(.047f/max(.00001f,cone),24.f,96.f))*smoothstep(.017f,.178f,d.y);
}
// Light scattered into a finite segment excludes the distant bright
// belt. Unattenuated horizon color across a short path leaves a line
// through every tree at the eye elevation.
inline float3 transitMist(float3 direction,float3 key,TransitSite site,float range){
    float u=transitDay(site);
    float3 low=mix(float3(.024f,.034f,.081f),float3(.43f,.531f,.692f),u);
    float v=saturate(dot(direction,key));
    low+=float3(.116f,.085f,.062f)*u*v*v;
    return mix(low,transitAir(direction,key,site),smoothstep(220.f,2140.f,range));
}
// A polar radiance field. Sample its streamers in Cartesian space so
// no line of discontinuity appears at the angular branch cut.
inline float3 transitCorona(float2 uv,float t){
    float r=length(uv);
    float2 unit=uv/max(.0001f,r);
    float h=max(0.f,r-1.f);
    float2 bend=unit+float2(-unit.y,unit.x)*(.065f*sin(3.f*unit.x+.52f*h)+.012f*sin(t*.52f));
    float streamer=transitRidge(12.f*bend+float2(11.f,9.f)+unit*(.27f*h-.08f*t));
    float filament=transitRidge(47.f*bend+unit*(.96f*h-.18f*t));
    float halo=(.31f+.83f*streamer+.41f*filament);
    float fan=exp2(-h*(1.27f+.88f*abs(unit.y)))*halo;
    float beam=pow(max(0.f,streamer*.6f+filament*.4f),3.65f)*exp2(-h*.94f);
    float fringe=exp2(-h*10.5f)*(.42f+filament);
    float3 fire=float3(1.75f,.22f,.065f)*exp2(-h*17.f)*smoothstep(.61f,.82f,filament);
    return float3(.368f,.596f,1.f)*fan+float3(.911f,.922f,1.f)*(fringe*2.88f+beam*1.06f)+fire;
}
inline float3 transitSky(float3 d,float3 key,TransitSite site,float time,float cone){
    float facing=dot(d,key);
    float3 sky=transitAir(d,key,site);
    float total=1.f-smoothstep(.0003f,.073f,site.flux);
    if(total>.001f)sky+=total*transitStars(d,cone);
    if(facing<=.53f)return sky;
    float3 right=transitRight(key);
    float2 xy=float2(dot(d,right),dot(d,cross(right,key)))/(facing*transitAngle);
    float aa=clamp(.68f*cone/transitAngle,.00125f,.19f);
    float radius=length(xy);
    float fromMoon=length(xy-site.center)-site.radius;
    float disk=1.f-smoothstep(1.f-aa,1.f+aa,radius);
    float covered=1.f-smoothstep(-aa,aa,fromMoon);
    float n=transitDay(site);
    float3 glow=float3(1.f,.656f,.31f)*n;
    sky+=glow*(.75f*exp(-.46f*radius)+.7f*exp(-.047f*radius*radius));
    float3 scattered=sky;
    if(radius<7.f){
        float3 corona=transitCorona(xy,time)*(.074f+.926f*total);
        sky+=corona*(1.f-smoothstep(5.f,7.f,radius));
    }
    // Concentrated light at the cusp as the last photosphere disappears.
    float2 cusp=site.center/max(.0001f,length(site.center));
    float contact=abs(length(site.center)-abs(site.radius-1.f));
    float2 delta=xy+cusp;
    float flare=exp(-16.f*contact)*smoothstep(.012f,.082f,length(site.center));
    float pearl=exp(-5.2f*length(delta))+.51f*exp(-38.f*abs(delta.y)-3.9f*abs(delta.x));
    float3 limb=float3(7.9f,5.36f,2.93f)*(.7f+.3f*sqrt(saturate(1.f-radius*radius)));
    // Air in front of the moon stays bright in daylight. Outside
    // contact there is no dark disk against an ordinary blue sky.
    float veil=smoothstep(.002f,.87f,site.flux);
    float3 moon=mix(float3(.0007f,.0019f,.0055f),scattered,veil);
    float3 image=mix(mix(sky,limb,disk),moon,covered);
    if(total>.01f&&abs(fromMoon)<.21f){
        float2 point=(xy-site.center)/max(.01f,length(xy-site.center));
        float prominence=transitRidge(17.f*point+.064f*time);
        float edge=exp(-abs(fromMoon)*(68.f-36.f*prominence));
        image+=float3(2.26f,.109f,.067f)*edge*smoothstep(.56f,.928f,prominence)*total;
    }
    return image+float3(2.8f,1.76f,.89f)*pearl*flare;
}
