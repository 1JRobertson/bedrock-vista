// One tile of rays covers four shading samples. The source rotates through
// the four corners, previous radiance is reused only for matching receivers.
inline float blocker(float3 p,float3 sun,float first,int steps,constant Frame& f,
                     device const Far* pages,device const Fine* detail) {
    if(sun.y<.005f)return 1.f;
    float vis=1.f;
    float d=first;
    for(int i=0;i<steps;i++,d*=1.78f) {
        float3 s=p+sun*d;
        if(s.y>=321.f)break;
        int lod=clamp(int(floor(log2(d*.22f))),0,4);
        uint ground=material(int2(floor(s.xz)),lod,f,pages,detail);
        if(!ground)continue;
        float rise=elevation(ground)-s.y;
        float width=.22f+.059f*d;
        vis=min(vis,1.f-smoothstep(-width,width,rise));
    }
    return vis;
}
// At distance the lit and unlit faces of a stair step can alternate
// from pixel to pixel. Estimate the patch normal from actual surface
// heights, then integrate some of the direct light over that patch.
// This changes irradiance only. Silhouettes and shadows stay geometric.
inline float integratedCosine(float3 p,float3 n,float eyeZ,float localCosine,
                              constant Frame& f,device const Far* pages,device const Fine* fine){
    float width=2.f*f.now.ahead.w*eyeZ*f.sample.w;
    float amount=smoothstep(.086f,.49f,width);
    if(amount<=0.f||n.y<-.1f)return localCosine;
    int lod=width<.68f?0:width<1.52f?1:width<3.04f?2:3;
    int step=2<<lod;
    int2 c=int2(floor(p.xz-n.xz*.04f));
    uint4 t=uint4(material(c-int2(step,0),lod,f,pages,fine),
                  material(c+int2(step,0),lod,f,pages,fine),
                  material(c-int2(0,step),lod,f,pages,fine),
                  material(c+int2(0,step),lod,f,pages,fine));
    if(any(t==0u))return localCosine;
    float4 h=float4(t&511u);
    // Outliers can be a nearby tree or tower. Limit each slope to a
    // rise of two blocks per horizontal block and keep relief visible.
    float2 slope=clamp((h.xz-h.yw)/(2.f*float(step)),-2.f,2.f);
    float3 normal=normalize(float3(slope.x,1.f,slope.y));
    float diffuse=saturate(dot(normal,f.sun.xyz));
    float contrast=mix(.62f,.41f,saturate(n.y));
    return mix(localCosine,diffuse,amount*contrast);
}
inline float3 tangentRay(float3 n,float2 u){
    float3 t=abs(n.y)>.6f?float3(1,0,0):float3(0,1,0);
    float3 v=normalize(cross(n,t)),w=cross(v,n);
    float a=u.y*2.f*PI;
    return v*(sqrt(u.x)*cos(a))+w*(sqrt(u.x)*sin(a))+n*sqrt(1.f-u.x);
}
inline float3 emitted(uint k,float3 albedo){
    if(k==10)return float3(3.f,.64f,.055f);
    if(k==9)return albedo*.74f;
    return 0.f;
}
#if !HZ_CLIENT
// A rising ray from a lake cannot land on a horizontal roof. Visit
// the walls in order, rejecting whole columns below the ray. The
// reflected eye is the point on the surface, not the flight camera.
struct Bank {uint word,side;float t;};
inline Bank firstBank(float3 p,float3 d,constant Frame& f,device const Far* pages){
    if(d.y<=0.f)return Bank{0u,0u,0.f};
    int2 origin=int2(floor(f.now.eye.xz/16.f)),tile=int2(floor(p.xz/16.f));
    float2 inv=copysign(1.f/max(abs(d.xz),float2(1.e-12f)),d.xz);
    int2 high=int2(d.xz>=0.f),step=2*high-1;
    uint sx=uint(high.x),sz=4u+uint(high.y);
    float t=0.f;
    uint side=2u;
    for(int n=0;n<376&&t<4170.f;n++){
        int slot=pageIndex(tile,f.map);
        float2 r=float2(tile-origin);
        if(slot<0||dot(r,r)>f.options.x*f.options.x)break;
        int2 corner=16*tile;
        float2 cross=(float2(corner+high*16)-p.xz)*inv;
        float end=min(cross.x,cross.y);
        float y=p.y+d.y*t;
        if(y>320.f)break;
        uint bounds=pages[slot].bounds;
        float peak=float((bounds>>9)&511u)-64.f;
        if(y<peak&&bounds&&!(kind(pages[slot].peak)==6u&&
                  !(surfaceDirectory(f,pages)[2*slot+1]&16u))){
            float2 offset=fma(float2(t),d.xz,p.xz-float2(corner));
            int2 cell=corner+clamp(int2(floor(offset)),int2(0),int2(15));
            float2 enter=(float2(cell+1-high)-p.xz)*inv;
            cell=clamp(cell-select(int2(0),step,enter>=float2(t)),corner,corner+15);
            float at=t;
            uint face=side;
            for(int i=0;i<32;i++){
                float2 exit=(float2(cell+high)-p.xz)*inv;
                float stop=min(exit.x,exit.y);
                if(p.y+at*d.y>=peak||at>=4170.f)break;
                uint k=uint((cell.x&15)+16*(cell.y&15));
                uint word=surfaceExact(uint(slot),k,f,pages);
                if(word&&kind(word)!=6u&&at<=stop&&elevation(word)>p.y+at*d.y)
                    return Bank{word,face,at};
                if(stop>=end&&!(exit.x==exit.y&&cross.x>stop))break;
                at=stop;
                if(exit.x<=exit.y){cell.x+=step.x;face=sx;}
                else {cell.y+=step.y;face=sz;}
            }
        }
        t=end;
        if(cross.x<=cross.y){tile.x+=step.x;side=sx;}
        else {tile.y+=step.y;side=sz;}
    }
    return Bank{0u,0u,0.f};
}
inline float3 reflectedBanks(float3 p,float3 d,constant Frame& f,device const Far* pages,
                              device const float2* cache){
    if(d.y<=0.f)return horizonSky(d,f)*.82f;
    Bank hit=firstBank(p,d,f,pages);
    if(!hit.word)return reflectedSky(d,p,f,cache);
    float3 q=p+hit.t*d;
    uint face=surface((hit.word>>14)&65535u,kind(hit.word),hit.side,1u);
    float drop=max(0.f,elevation(hit.word)-q.y);
    uint tag=landscapeColor(Raster{float4(0),q,face,0.f,float2(0,drop),0u});
    float3 dye=lin565(tag);
    if(((tag>>16)&31u)==5u)dye*=float3(.362f,.47f,.429f);
    float angle=max(0.f,dot(faceNormal(tag),f.sun.xyz));
    float3 sun=sunshine(f)*cloudVisibility(q,f,cache);
    float3 sky=skylight(f);
    if(f.transit.w>0.f){
        TransitSite site=fieldTransit(q,f);
        sun*=transitSun(site);sky*=transitFill(site);
    }
    float3 color=dye*(.68f*sky+sun*(.18f+.58f*angle+.2f*saturate(f.sun.y)));
    return mix(horizonSky(d,f),color,transmittance(p,q,hit.t,f));
}
#endif
// Continue reflected rays after they leave the local triangle patch.
// Searching the measured height hierarchy avoids reflecting a clear sky
// where a mountain several hundred blocks away fills the primary view.
inline float3 beyondPatch(float3 p,float3 d,constant Frame& f,
                          device const Far* pages,device const Fine* detail,device const float2* cache=nullptr) {
    if(d.y<-.012f)return skylight(f)*.24f;
    float2 center=patchCenter(f);
    float2 edge=center+select(float2(-72),float2(72),d.xz>=0.f);
    float2 hitDist=(edge-p.xz)/select(d.xz,float2(.0001f),abs(d.xz)<.0001f);
    float farStep=max(4.f,.016f*distance(p,f.now.eye.xyz));
    float t=all(abs(p.xz-center)<72.f)?max(farStep,min(hitDist.x,hitDist.y)):farStep;
#if HZ_CLIENT
    t=min(farStep,1.9f);
#endif
    float last=t*.94f;
    for(int i=0;i<32;i++){
        float3 samplePoint=p+t*d;
        if(t>4170.f||samplePoint.y>320.f)break;
        int level=clamp(int(floor(log2(max(1.f,t*.007f)))),0,4);
        uint value=material(int2(floor(samplePoint.xz)),level,f,pages,detail);
        if(value && kind(value)!=6 && elevation(value)>=samplePoint.y){
            for(int step=0;step<4;step++){
                float mid=.5f*(t+last);
                float3 q=p+mid*d;
                uint w=material(int2(floor(q.xz)),level,f,pages,detail);
                if(w&&kind(w)!=6&&elevation(w)>=q.y){t=mid;value=w;}else last=mid;
            }
            float3 q=p+t*d;
            float3 pigment=lin565(value>>14);
            if(kind(value)==5) pigment*=float3(.48f,.52f,.396f);
            if(kind(value)==2) pigment*=.78f;
            float sun=(.19f+.82f*saturate(f.sun.y))*cloudVisibility(q,f,cache);
            float3 c=pigment*(.69f*skylight(f)+sunshine(f)*sun);
            if(f.transit.w>0.f){
                TransitSite site=fieldTransit(q,f);
                c=pigment*(.69f*skylight(f)*transitFill(site)+sunshine(f)*sun*transitSun(site));
            }
            return mix(horizonSky(d,f),c,transmittance(p,q,t,f));
        }
        last=t;t+=max(2.f,t*.183f);
    }
    return reflectedSky(d,p,f,cache);
}
#if HZ_RAYS
using namespace raytracing;
inline float unoccluded(float3 p,float3 sun,primitive_acceleration_structure scene){
    intersector<triangle_data> trace;
    trace.assume_geometry_type(geometry_type::triangle);
    trace.accept_any_intersection(true);
    ray r;
    r.origin=p;r.direction=sun;r.min_distance=.004f;r.max_distance=155.f;
    auto h=trace.intersect(r,scene);
    return h.type==intersection_type::none?1.f:0.f;
}
inline float3 bounce(float3 p,float3 d,bool waterRay,constant Frame& f,
                     device const MeshVertex* vertices,primitive_acceleration_structure scene,
                     thread bool& landed) {
    intersector<triangle_data> trace;
    trace.assume_geometry_type(geometry_type::triangle);
    ray r;
    r.origin=p;r.direction=d;r.min_distance=.005f;r.max_distance=waterRay?148.f:38.f;
    auto h=trace.intersect(r,scene);
    landed=h.type!=intersection_type::none;
    if(!landed) return skylight(f)*(.83f+.27f*max(d.y,0.f));
    MeshVertex v=vertices[4*(h.primitive_id/2)];
    float3 albedo=lin565(dye(v.color));
    uint k=v.color>>24;
    float3 n=faceNormal((v.bits&7)<<21);
    if(dot(n,d)>0.f)n=-n;
    float3 hit=p+h.distance*d+.012f*n;
    float sun=saturate(dot(n,f.sun.xyz));
    if(sun>.001f) sun*=unoccluded(hit,f.sun.xyz,scene);
    float3 diffuse=albedo*(skylight(f)*(.38f+.38f*n.y)+sunshine(f)*sun*.89f);
    if(waterRay&&f.transit.w>0.f){
        TransitSite site=fieldTransit(hit,f);
        diffuse=albedo*(skylight(f)*transitFill(site)*(.38f+.38f*n.y)+sunshine(f)*transitSun(site)*sun*.89f);
    }
    float3 energy=diffuse+emitted(k,albedo);
    if(waterRay)return energy;
    // Cosine sampling cancels Lambert's 1/pi. The ground beyond the
    // limited ray range is represented by the low-frequency sky term.
    return energy+skylight(f)*(.13f+min(.32f,.018f*h.distance));
}
#endif
kernel void traceLight(constant Frame& f [[buffer(0)]],
                       device const Far* pages [[buffer(1)]],device const Fine* detail [[buffer(2)]],
#if HZ_RAYS
                       primitive_acceleration_structure scene [[buffer(3)]],
                       device const MeshVertex* vertices [[buffer(4)]],
#endif
                       device atomic_uint* counters [[buffer(5)]],
                       device const float2* wind [[buffer(6)]],
                       texture2d<uint,access::read> objects [[texture(0)]],
                       depth2d<float,access::read> depth [[texture(1)]],
                       texture2d<half,access::read> past [[texture(2)]],
                       texture2d<half,access::read> pastGeo [[texture(3)]],
                       texture2d<half,access::write> result [[texture(4)]],
                       texture2d<half,access::write> geo [[texture(5)]],
                       texture2d<half> slopes [[texture(7)]],
                       uint2 q [[thread_position_in_grid]]){
    if(any(q>=uint2(result.get_width(),result.get_height())))return;
    uint index=f.counts.x;
    device const float2* cache=(f.counts.z&1024u)?wind:nullptr;
    uint2 pixel=min(q*2+uint2(index&1,(index>>1)&1),uint2(objects.get_width(),objects.get_height())-1);
    float z=sceneDepth(depth.read(pixel),f);
    uint m=objects.read(pixel).x;
    float eyeZ=clipNear/max(z,1.e-7f);
    bool mirror=((m>>16)&31u)==6u && ((m>>21)&7u)==2u;
    if(!m||(eyeZ>f.options.z && (!mirror||eyeZ>6000.f))) {
        result.write(half4(0,0,0,1),q);geo.write(half4(0),q);return;
    }
    uint k=(m>>16)&31;
    float2 uv=(float2(pixel)+.5f-f.sample.xy)*f.sample.zw;
    float3 offset=rayVector(uv,f)*eyeZ;
    float3 world=f.now.eye.xyz+offset;
    float3 n=faceNormal(m);
    float3 p=world+.014f*n;
    float flag=float((m>>16)&255u);
    bool lake=k==6&&n.y>.8f;
    float3 energy=skylight(f);
    float sun=1.f;
    if(eyeZ>f.options.z){
        float3 ray=reflect(normalize(offset),waterNormal(world,f,slopes));
        float3 reflected;
#if !HZ_CLIENT
        if((f.counts.z&256u)&&((f.counts.z&128u)||f.now.ahead.w<.213f))
            reflected=reflectedBanks(p,ray,f,pages,cache);
        else
#endif
            reflected=beyondPatch(p,ray,f,pages,detail,cache);
        result.write(half4(half3(reflected),1),q);
        geo.write(half4(half(eyeZ),half(flag),0,0),q);
        return;
    }
#if HZ_RAYS
    float2 u=fract(float2(noise2(int2(q)),noise2(int2(q.yx)+222))+
                   float(index%8192)*float2(.754877666f,.56984029f));
    float3 d=lake?reflect(normalize(offset),waterNormal(world,f,slopes)):tangentRay(n,u);
    bool landed=false;
    energy=bounce(p,d,lake,f,vertices,scene,landed);
    if(lake&&!landed)energy=beyondPatch(p,d,f,pages,detail,cache);
    float3 light=normalize(f.sun.xyz+f.sun.w*.38f*float3(u-.5f,u.y-.5f).xzy);
    if(dot(light,n)>0)sun=unoccluded(p,light,scene);
    if(f.counts.z&1u){
        atomic_fetch_add_explicit(&counters[0],1u,memory_order_relaxed);
        if(landed)atomic_fetch_add_explicit(&counters[lake?2:1],1u,memory_order_relaxed);
        if(sun==0.f)atomic_fetch_add_explicit(&counters[3],1u,memory_order_relaxed);
        if(lake)atomic_fetch_add_explicit(&counters[4],1u,memory_order_relaxed);
    }
#else
    sun=blocker(p,f.sun.xyz,.91f,9,f,pages,detail);
    energy=lake?skyColor(reflect(normalize(offset),waterNormal(world,f,slopes)),world,f,cache):skylight(f);
#endif
    // Visibility beyond the local triangle structure still belongs to
    // the archived landscape, so a distant ridge can shadow the valley.
    if(sun>.25f && f.sun.y<.57f)sun*=blocker(p,f.sun.xyz,28.f,6,f,pages,detail);
    float4 lightSample=float4(energy,sun);
    if(f.options.w>0.f){
        float3 delta=world-f.prev.eye.xyz;
        float2 last=previous(delta,f);
        if(dot(delta,f.prev.ahead.xyz)>.01f && all(last>=0.f)&&all(last<1.f)) {
            uint2 old=uint2(last*float2(past.get_width(),past.get_height()));
            float2 d0=float2(pastGeo.read(old).rg);
            if(abs(d0.x-dot(delta,f.prev.ahead.xyz))<.13f+.006f*eyeZ && d0.y==flag){
                float4 history=float4(past.read(old));
                float hold=lake?.49f:.83f;
                lightSample=mix(lightSample,clamp(history,0.f,4.f),float4(hold,hold,hold,.55f));
            }
        }
    }
    result.write(half4(lightSample),q);
    geo.write(half4(half(eyeZ),half(flag),0,0),q);
}
