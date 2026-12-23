#include <metal_stdlib>
using namespace metal;
struct Scene {
    float4x4 projection;
    float4x4 view;
    float4 cloud;
    float4 sun;
    float4 right;
    float4 up;
    float4 tuning;
    float4 frame;
    float4 weather;
#if BL_VISTA
    float4 sampleOffsets[2];
    float4 liquid,transit;
#endif
};
struct Chunk {
    float4 origin;
    uint vertexCount;
    uint surface;
    uint byteOffset;
    uint reserved;
};
struct Point {
    float4 position [[position]];
    float3 relative;
    uint surface [[flat]];
    float2 uv;
    float2 light;
    float4 tint;
    float3 local;
};
inline float3 location(device const uchar *bytes,constant Chunk &c,uint i) {
    if(i>=c.vertexCount)return float3(0.0f);
    device const half *h=(device const half*)(bytes+c.byteOffset+20*i);
    return float3(h[0],h[1],h[2])+c.origin.xyz;
}
inline float3 solar(float3 p,constant Scene &s) {
    return float3(dot(p,s.right.xyz)+s.right.w,dot(p,s.up.xyz)+s.up.w,
                  .5f-dot(p,s.sun.xyz)/256.0f);
}
inline float2 texCoord(device const uchar *bytes,constant Chunk &c,uint i) {
    if(i>=c.vertexCount)return 0.f;
    device const ushort *q=(device const ushort*)(bytes+c.byteOffset+20*i+12);
    return float2(q[0]&32767,q[1]&32767)*(1.f/32768.f);
}
inline float4 biome(device const uchar *bytes,constant Chunk &c,uint i){
    if(i>=c.vertexCount)return 0.f;
    device const uchar4 *q=(device const uchar4*)(bytes+c.byteOffset+20*i+8);
    return float4(q[0])/255.f;
}
inline float2 lightCoord(device const uchar *bytes,constant Chunk &c,uint i) {
    if(i>=c.vertexCount)return 0.f;
    // Terrain stride 20. The two light levels share a single byte.
    uint light=bytes[c.byteOffset+20*i+18];
    return float2(light>>4,light&15u)*(1.f/15.f);
}
inline bool discardFoliage(Point p,texture2d<float> atlas) {
    constexpr sampler s(coord::normalized,address::clamp_to_edge,filter::nearest);
    return p.surface==2 && atlas.sample(s,p.uv,level(0)).a<.5f;
}
vertex Point blShadow(uint i [[vertex_id]],device const uchar *bytes [[buffer(0)]],
                       constant Chunk& c [[buffer(1)]],constant Scene& s [[buffer(2)]]) {
    float3 p=location(bytes,c,i);
    return Point{float4(solar(p,s),1),p,c.surface,texCoord(bytes,c,i),lightCoord(bytes,c,i),biome(bytes,c,i),p-c.origin.xyz};
}
fragment void blLeaf(Point p [[stage_in]],texture2d<float> atlas [[texture(0)]]) {
    if(discardFoliage(p,atlas))discard_fragment();
}
vertex Point blSurface(uint i [[vertex_id]],device const uchar *bytes [[buffer(0)]],
                       constant Chunk& c [[buffer(1)]],constant Scene& s [[buffer(2)]]) {
    float3 p=location(bytes,c,i);
    return Point{s.projection*(s.view*float4(p,1)),p,c.surface,texCoord(bytes,c,i),lightCoord(bytes,c,i),biome(bytes,c,i),p-c.origin.xyz};
}
// Octahedral encoding leaves space for both Bedrock light levels.
inline float2 octSign(float2 v){return select(float2(-1),float2(1),v>=0.f);}
inline float2 octNormal(float3 n) {
    n/=max(.00001f,dot(abs(n),float3(1)));
    return n.z<0?(1.f-abs(n.yx))*octSign(n.xy):n.xy;
}
inline float3 normalAt(float4 g) {
    float3 n=float3(g.xy,1.f-abs(g.x)-abs(g.y));
    if(n.z<0)n.xy=(1.f-abs(n.yx))*octSign(n.xy);
    return normalize(n);
}
#if BL_VISTA
inline float4 blockSample(Point p,texture2d<float> atlas){
    float2 size=float2(atlas.get_width(),atlas.get_height());
    float2 pixel=p.uv*size;
    float2 dx=dfdx(pixel),dy=dfdy(pixel);
    float3 a=dfdx(p.local),b=dfdy(p.local);
    float3 n=cross(a,b);
    float den=dot(n,n);
    float width=max(length(dx),length(dy));
    float lod=clamp(log2(max(1.f,width)),0.f,min(3.f,float(atlas.get_num_mip_levels()-1)));
    constexpr sampler point(coord::normalized,address::clamp_to_edge,filter::nearest,mip_filter::linear);
    // For an axis-aligned cube reconstruct the UV center from the two
    // tangent derivatives. No assumption about a fixed atlas grid origin.
    float3 axis=n*n;
    if(den>1.e-16f&&max(axis.x,max(axis.y,axis.z))>.9999f*den){
        float3 u=cross(b,n)/den,v=cross(n,a)/den;
        float3 du=dx.x*u+dy.x*v,dv=dx.y*u+dy.y*v;
        float3 delta=.5f-fract(p.local);
        float2 midpoint=pixel+float2(dot(delta,du),dot(delta,dv));
        float2 span=round(float2(length(du),length(dv)));
        float2 lo=round(midpoint-.5f*span),hi=lo+span;
        float scale=exp2(ceil(lod));
        if(all(span>=8.f)&&all(span<=128.f)&&all(lo>=0.f)&&all(hi<=size)&&
           all(pixel>=lo)&&all(pixel<hi)&&all(floor(hi/scale)>ceil(lo/scale))&&
           all(abs(midpoint-(lo+.5f*span))<.10f)){
            float4 c=blockLevel(atlas,pixel,size,lo,hi,width,floor(lod));
            if(fract(lod)>0.f)c=mix(c,blockLevel(atlas,pixel,size,lo,hi,width,ceil(lod)),fract(lod));
            return c;
        }
    }
    return atlas.sample(point,p.uv,level(lod));
}
// The close cutout mask must agree with the original game draw.
// Otherwise a texel along a grass or leaf boundary alternates between
// the terrain lighting and the fallback exposure for unclassified hits.
// Introduce the filtered mask only as the distant layer takes over.
inline bool cutoutHole(Point p,float filtered,texture2d<float> atlas){
    if(p.surface!=2u)return false;
    float amount=smoothstep(23.f,55.f,length(p.relative));
    if(amount>=1.f)return filtered<.5f;
    constexpr sampler point(coord::normalized,address::clamp_to_edge,filter::nearest);
    float nearAlpha=atlas.sample(point,p.uv,level(0)).a;
    return mix(nearAlpha,filtered,amount)<.5f;
}
struct NormalOut {half4 normal [[color(0)]];half4 material [[color(1)]];};
#else
using NormalOut=half4;
#endif
fragment NormalOut blNormals(Point p [[stage_in]],texture2d<float> atlas [[texture(0)]]) {
    float3 a=dfdx(p.relative),b=dfdy(p.relative);
    float3 n=normalize(cross(a,b));
#if BL_VISTA
    float4 sample=blockSample(p,atlas);
    if(cutoutHole(p,sample.a,atlas))discard_fragment();
#else
    if(discardFoliage(p,atlas))discard_fragment();
#endif
    if(dot(n,p.relative)>0)n=-n;
    uint surface=p.surface;
    bool liquid=surface==3 && p.tint.w>.30f && p.tint.w<.94f &&
                p.tint.b>p.tint.r+.07f && p.tint.b>p.tint.g*.84f;
    if(liquid && n.y>.975f)surface=4;
    half4 value=half4(half2(octNormal(n)),half(p.light.x),half(float(surface)+.5f*p.light.y));
#if BL_VISTA
    float3 pigment=sample.rgb*p.tint.rgb;
    // This private map has no game alpha. Reuse the validity byte
    // for the same logarithmic depth tag as the 2x material pass.
    float z=1.f/p.position.w;
    float tag=(sample.a>.99f&&surface<3u&&z>.18f&&z<125.f)?1.f+round(log2(1.f+z)*32.f):0.f;
    uint plant=vistaPlantTag(n,p.local,p.tint.rgb,pigment,surface);
    if(plant)tag=float(plant);
    // Solid depth tags end at 224. Mark only front-facing sides and
    // slopes of water, without changing the mirror or immersion inputs.
    if(liquid&&surface==3u&&n.y>-.05f)tag=255.f;
    return NormalOut{value,half4(half3(saturate(pigment)),half(tag/255.f))};
#else
    return value;
#endif
}
inline float linearZ(float depth,constant Scene &s){
    return clamp(s.projection[3].z/(depth+s.projection[2].z),0.001f,4096.f);
}
kernel void blRead(
#if BL_SAMPLES == 1
    texture2d<float,access::read> color [[texture(0)]],depth2d<float,access::read> depth [[texture(1)]],
#else
    texture2d_ms<float,access::read> color [[texture(0)]],depth2d_ms<float,access::read> depth [[texture(1)]],
#endif
#if BL_VISTA
    texture2d<uint,access::write> closest [[texture(3)]],
#endif
    texture2d<half,access::write> raw [[texture(2)]],constant Scene &s [[buffer(0)]],
    uint2 q [[thread_position_in_grid]]) {
    if(any(q>=uint2(raw.get_width(),raw.get_height())))return;
#if BL_SAMPLES == 1
    float3 c=color.read(q).rgb;
    float z=depth.read(q);
#if BL_VISTA
    closest.write(uint4(uint3(round(255.f*c)),0u),q);
#endif
#else
    float3 c=0;
    float z=1;
#if BL_VISTA
    float3 first=0;
    uint tap=0;
#if BL_SAMPLES == 2
    float back=0.f;
#endif
#endif
    for(uint i=0;i<BL_SAMPLES;i++){
        float3 rgb=color.read(q,i).rgb;
        float d=depth.read(q,i);
#if BL_VISTA
        if(d<z){first=rgb;tap=i;}
#if BL_SAMPLES == 2
        back=max(back,d);
#endif
#endif
        c+=rgb;
        z=min(z,d);
    }
#if BL_VISTA
#if BL_SAMPLES == 2
    // The low two bits remain the nearest tap index for vistaEdge.
    // Only positive half depths are stored. Drop the least significant
    // mantissa bit to fit the second depth in the other fourteen bits.
    float frontZ=linearZ(z,s),backZ=linearZ(back,s);
    if(frontZ>.2f&&frontZ<176.f&&backZ>frontZ*1.006f+.008f)
        tap|=(uint(as_type<ushort>(half(backZ)))&0x7ffeu)<<1;
#endif
    closest.write(uint4(uint3(round(255.f*first)),tap),q);
#endif
    c/=float(BL_SAMPLES);
#endif
    raw.write(half4(half3(c),half(linearZ(z,s))),q);
}
vertex float4 blTriangle(uint vid [[vertex_id]]) {
    return float4(vid==1?3.f:-1.f,vid==2?3.f:-1.f,0.f,1.f);
}
inline float3 cameraRay(float2 uv,constant Scene &s) {
    float3 v=float3((uv*2.f-1.f)*float2(1.f/s.projection[0].x,-1.f/s.projection[1].y),-1.f);
    return (transpose(s.view)*float4(v,0)).xyz;
}
inline float2 shadowUV(float3 light){return light.xy*float2(.5f,-.5f)+.5f;}
// Lighting is computed relative to the client camera, in block units. This
// allows a shaft or a shadow to follow its caster across screen boundaries.
constexpr sampler pixel(coord::normalized,address::clamp_to_edge,filter::linear);
constexpr sampler pcf(coord::normalized,address::clamp_to_edge,filter::linear,compare_func::less_equal);
inline float visibility(float3 lightPos,depth2d<float> light) {
    float edge=max(abs(lightPos.x),abs(lightPos.y));
    if(edge>=1.f)return 0.f;
    return light.sample_compare(pcf,shadowUV(lightPos),lightPos.z-.00004f)*
           (1.f-smoothstep(.83f,.99f,edge));
}
inline float visible(float3 world,float3 n,depth2d<float> light,constant Scene& s) {
    float3 p=solar(world+n*.048f,s);
    float2 uv=shadowUV(p);
    float shadow=0;
    float2 delta=float2(.82f/float(light.get_width()));
    for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)
        shadow+=light.sample_compare(pcf,uv+float2(x,y)*delta,p.z-.00015f);
    return shadow/9.f;
}
#if BL_VISTA
// On a sloped receiver each tap has its own light-space depth. Using
// the center depth for the whole footprint makes the block shadow
// itself as the footprint crosses texel boundaries. Project the plane
// onto the two shadow-map axes and retain the existing contact bias.
inline float solidSun(float3 world,float3 n,depth2d<float> light,constant Scene& s){
    float facing=dot(n,s.sun.xyz);
    if(facing<.08f)return visible(world,n,light,s);
    float3 p=solar(world+n*.048f,s);
    float2 uv=shadowUV(p);
    float2 change=float2(dot(n,s.right.xyz)/dot(s.right.xyz,s.right.xyz),
                         -dot(n,s.up.xyz)/dot(s.up.xyz,s.up.xyz))*(2.f/(256.f*facing));
    float radius=mix(1.12f,1.52f,smoothstep(10.f,42.f,length(world)));
    float texel=radius/float(light.get_width());
    float shadow=0.f;
    for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++){
        float2 offset=float2(x,y)*texel;
        float depth=p.z-.00015f+dot(offset,change);
        shadow+=light.sample_compare(pcf,uv+offset,depth);
    }
    return shadow/9.f;
}
#endif
inline float luma(float3 rgb) {return dot(rgb,float3(.2126f,.7152f,.0722f));}
inline float noise(float2 q) {return fract(52.982f*fract(dot(q,float2(.06711056f,.00583715f))));}
// Integrate scattering along the actual sight line to the first surface.
// Samples are denser near the camera. Track depth alongside the result so
// the reconstruction does not smear light around leaves and other edges.
kernel void blAir(texture2d<float,access::read> raw [[texture(0)]],
                  texture2d<float,access::read> g [[texture(1)]],
                  depth2d<float> light [[texture(2)]],
                  texture2d<half,access::write> air [[texture(3)]],
                  constant Scene &s [[buffer(0)]],device atomic_uint *choice [[buffer(1)]],
                  depth2d<float,access::read> projected [[texture(4)]],
                  uint2 q [[thread_position_in_grid]]) {
    if(any(q>=uint2(air.get_width(),air.get_height())))return;
    uint2 size=uint2(raw.get_width(),raw.get_height()),coord=min(q*2+1,size-1);
    float2 uv=(float2(coord)+.5f)/float2(size);
    float depth=raw.read(coord).a;
    float3 ray=cameraRay(uv,s);
    float4 geometry=g.read(coord);
#if BL_VISTA
    // Look for the underside of liquid in eight distinct sectors. A
    // water top lies at block offset 8/9. Full glass and ordinary
    // ceilings at integral coordinates cannot cast this vote.
    if(geometry.a>=3.f&&geometry.a<4.f&&ray.y>.07f&&normalAt(geometry).y<-.98f&&
       !((q.x|q.y)&3u)){
        float z=linearZ(projected.read(coord),s);
        float h=ray.y*z;
        float3 color=raw.read(coord).rgb;
        if(z<70.f&&z<=depth*1.004f+.012f&&h>.014f&&h<28.f&&
           abs(fract(h-s.liquid.x)-.8888889f)<.022f&&color.b>color.r+.055f&&color.g>color.r+.02f){
            uint cell=min(3u,uint(uv.x*4.f))+4u*uint(uv.y>=.5f);
            uint key=(uint(z*256.f)<<16)|uint(round(h*1024.f));
            atomic_fetch_min_explicit(choice+4+cell,key,memory_order_relaxed);
        }
    }
#endif
    if(geometry.a>=4.f){
        float z=linearZ(projected.read(coord),s);
        if(z<=depth*1.005f && z<150.f) {
            depth=z;
            float y=ray.y*z;
            float cost=z*(1.f+1.85f*length(uv-float2(.5f,.6f)));
            uint key=(uint(min(65534.f,cost*128.f))<<16)|uint(clamp(round(y*64.f)+32768.f,0.f,65535.f));
            atomic_fetch_min_explicit(choice,key,memory_order_relaxed);
        }
    }
    float3 p=depth*ray;
    float dist=min(length(p),43.f);
    float3 dir=normalize(ray);
    float3 end=solar(dir*dist,s);
    float3 start=float3(s.right.w,s.up.w,.5f);
    float jitter=noise(float2(q));
    float shaft=0;
    constexpr int Steps=32;
    for(int i=0;i<Steps;i++){
        float t=(float(i)+jitter)/float(Steps);
        float x=t*(.5f+.5f*t);
        float sun=visibility(mix(start,end,x),light);
        float weight=(.5f+t)*exp2(-.070f*x*dist);
        shaft+=weight*sun;
    }
    shaft*=dist/float(Steps);
    // Solid angle and reflected radiance of nearby visible surfaces.
    float3 n=normalAt(geometry);
    float obscured=0;
    float bounce=0;
    if(depth<45 && geometry.a>0) {
        float a=jitter*6.283185f;
        float2 d=float2(cos(a),sin(a));
        const float2x2 turn=float2x2(-.737369f,.675490f,-.675490f,-.737369f);
        float scale=min(float(size.y)*s.projection[1].y*.65f/depth,148.f);
        constexpr int Visits=16;
        for(int i=0;i<Visits;i++) {
            float t=(float(i)+.5f)/float(Visits);
            float2 v=round(float2(coord)+d*(2.f+scale*t*t));
            d=turn*d;
            if(any(v<0.f)||any(v>=float2(size)))continue;
            float4 sample=raw.read(uint2(v));
            float3 other=cameraRay((v+.5f)/float2(size),s)*sample.a;
            float3 diff=other-p;
            float d2=dot(diff,diff);
            float occlusion=saturate((dot(diff,n)-.010f)*rsqrt(d2+.0001f)-.04f)*saturate(1.f-d2*.48f);
            obscured+=occlusion;
            bounce+=occlusion*luma(sample.rgb);
        }
        obscured/=float(Visits);
        bounce/=float(Visits);
    }
    air.write(half4(obscured,shaft,bounce,depth),q);
}
inline float3 atmosphere(uint2 coord,float depth,texture2d<float,access::read> air) {
    int2 size=int2(air.get_width(),air.get_height());
    int2 center=int2(coord)/2;
    float3 total=0;
    float weight=0;
    for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++) {
        int2 q=clamp(center+int2(i,j),0,size-1);
        float4 value=air.read(uint2(q));
        float2 off=float2(2*q+1-int2(coord));
        float dz=abs(depth-value.w)/(.004f+.018f*depth);
        float w=max(.025f,1.f-dot(off,off)*.099f)/(1.f+dz*dz);
        total+=w*value.xyz;weight+=w;
    }
    if(weight<.0001f)return float3(0);
    return total/weight;
}
inline float3 tone(float3 x) {
    float3 base=min(x,.57f);
    float3 highlight=max(0.f,x-.57f);
    return base+highlight/(1.f+highlight*2.32f);
}
// Reflect actual, submitted terrain instead of copying the top of the
// screen. The GPU chooses a visible horizontal water plane. Behind the
// reflected shore and at the edges, use the sky in the reflected direction.
inline float mirrorY(uint packed) {
    return float(int(packed&65535u)-32768)*.015625f;
}
#if BL_VISTA
// Indirect indexed draw layout in units of uints. Leave index count,
// start and base unchanged. The mirror vertex shader clips the second
// instance in air and also clips the first with no water in view.
kernel void blPlanMirror(device const uint* choice [[buffer(0)]],device uint* draws [[buffer(1)]],
                         uint k [[thread_position_in_grid]]){
    draws[k*5u+1u]=liquidHeight(choice)>0.f?2u:uint(choice[0]!=0xffffffffu);
}
kernel void blCheckMirror(texture2d<half,access::read> control [[texture(0)]],
                          texture2d<half,access::read> current [[texture(1)]],
                          device atomic_uint* count [[buffer(0)]],
                          device const uint* args [[buffer(1)]],
                          uint2 q [[thread_position_in_grid]]){
    ushort4 a=as_type<ushort4>(control.read(q)),b=as_type<ushort4>(current.read(q));
    uint changed=simd_sum(uint(any(a!=b))),covered=simd_sum(uint(b.w!=0));
    uint pixels=simd_sum(1u);
    if(simd_is_first()){
        atomic_fetch_add_explicit(count,pixels,memory_order_relaxed);
        atomic_fetch_add_explicit(count+1,changed,memory_order_relaxed);
        atomic_fetch_add_explicit(count+2,covered,memory_order_relaxed);
    }
    if(all(q==0u))atomic_store_explicit(count+3,args[1],memory_order_relaxed);
}
// Confirm the current medium before projecting either hemisphere.
// The level-zero survey contains a top and a quantized bed depth.
// A coarse peak or an estimated bed in the learned map is insufficient
// evidence on its own. The live test needs several independent votes.
kernel void blMedium(device uint* table [[buffer(0)]],constant Scene& s [[buffer(1)]],
                     device const uint* tiles [[buffer(2)]],uint k [[thread_position_in_grid]]){
    if(k!=0u)return;
    float best=0.f;
    uint support=0;
    for(uint i=0;i<8;i++){
        uint a=table[4+i];
        if(a==0xffffffffu)continue;
        float h=float(a&65535u)/1024.f;
        uint count=0;
        for(uint j=0;j<8;j++){
            uint b=table[4+j];
            count+=uint(b!=0xffffffffu&&abs(h-float(b&65535u)/1024.f)<.055f);
        }
        if(count>support){best=h;support=count;}
    }
    float mapped=0.f;
    if(s.liquid.z>=1.f&&s.liquid.z<=2054400.f){
        uint id=uint(s.liquid.z)-1u;
        uint m=tiles[id];
        float h=float(m&511u)-64.f-1.f/9.f-s.liquid.y;
        float bottom=max(.85f,float(m>>30)*3.f-1.f);
        if(((m>>9)&31u)==6u&&h>.008f&&h<bottom)mapped=h;
    }
    float column=table[12]==0xffffffffu?0.f:float(table[12])/4096.f;
    float cover=table[13]==0xffffffffu?32.f:float(table[13])/4096.f;
    float2 verdict=waterDecision(column,cover,best,support,mapped,uint(s.liquid.w));
    table[1]=verdict.x>.008f?uint(round(verdict.x*4096.f)):0xffffffffu;
    table[14]=uint(verdict.y);
    table[2]=support;
    table[3]=uint(round(mapped*4096.f));
}
#endif
inline float3 skyLight(float3 ray,constant Scene& s) {
    float day=s.sun.w;
    float amber=max(s.tuning.y*day,1.f-abs(2.f*day-1.f));
    float height=smoothstep(-.03f,.68f,ray.y);
    float3 horizon=mix(float3(.60f,.81f,1.06f),float3(1.40f,.67f,.33f),amber);
    float3 high=mix(float3(.066f,.30f,.79f),float3(.21f,.33f,.63f),amber);
    float3 dusk=mix(float3(.014f,.024f,.058f),float3(.004f,.008f,.024f),height);
    float3 key=mix(float3(.3f,.55f,1.f),mix(float3(1.f,.85f,.62f),float3(1.f,.56f,.27f),amber),day);
    float phase=saturate(dot(ray,s.sun.xyz));
    float3 halo=key*(.46f*pow(phase,11.f)+.82f*pow(phase,100.f)+3.f*pow(phase,1200.f));
    return mix(dusk,mix(horizon,high,height),day)+halo*mix(.085f,1.f,day);
}
vertex Point blMirror(uint i [[vertex_id]],device const uchar *bytes [[buffer(0)]],
                      constant Chunk& c [[buffer(1)]],constant Scene& s [[buffer(2)]],
                      device const uint *choice [[buffer(3)]],uint instance [[instance_id]]) {
    float3 p=location(bytes,c,i);
#if BL_VISTA
    float h=liquidHeight(choice);
    if(h>0.f){
        bool lower=instance!=0u;
        return Point{diskPosition(p,h,lower),p,c.surface+(lower?8u:0u),texCoord(bytes,c,i),
                     lightCoord(bytes,c,i),biome(bytes,c,i),p-c.origin.xyz};
    }
    if(instance!=0u)return Point{float4(2,2,2,1),0.f,0u,0.f,0.f,0.f,0.f};
#endif
    float3 reflected=p;
    reflected.y=2.f*mirrorY(choice[0])-p.y;
    float4 clip=s.projection*(s.view*float4(reflected,1));
    if(choice[0]==0xffffffffu)clip=float4(2,2,2,1);
    return Point{clip,p,c.surface,texCoord(bytes,c,i),lightCoord(bytes,c,i),biome(bytes,c,i),p-c.origin.xyz};
}
inline float cloudSun(float3 point,constant Scene& s);
fragment half4 blMirrorColor(Point p [[stage_in]],constant Scene& s [[buffer(0)]],
                             device const uint *choice [[buffer(1)]],
                             texture2d<float> atlas [[texture(0)]],depth2d<float> light [[texture(1)]]) {
    float3 n=normalize(cross(dfdx(p.relative),dfdy(p.relative)));
    float height=mirrorY(choice[0]);
    float3 eye=float3(0,2.f*height,0);
#if BL_VISTA
    float h=liquidHeight(choice);
    bool lower=p.surface>=8u;
    if(h>0.f){
        if(lower?p.relative.y>=h:p.relative.y<h)discard_fragment();
        eye=lower?float3(0,2.f*h,0):float3(0,h,0);
        p.surface&=7u;
    }else
#endif
    if(p.relative.y<height-.003f)discard_fragment();
    if(discardFoliage(p,atlas))discard_fragment();
    if(dot(n,p.relative-eye)>0)n=-n;
    constexpr sampler nearAtlas(coord::normalized,address::clamp_to_edge,filter::nearest);
    float3 albedo=atlas.sample(nearAtlas,p.uv,level(0)).rgb*p.tint.rgb;
    float sun=visibility(solar(p.relative+n*.047f,s),light)*cloudSun(p.relative,s);
    float3 radiance=albedo*albedo;
    float3 ambient=float3(.48f,.69f,1.04f)*(.28f+.89f*p.light.y);
    float3 direct=mix(float3(1.f,.80f,.54f),float3(1.f,.51f,.21f),s.tuning.y);
#if BL_VISTA
    if(s.transit.w>0.f){
        TransitSite site=transitAt(p.relative,s.sun.xyz,s.transit);
        ambient*=transitFill(site);
        direct*=transitSun(site);
    }
#endif
    float3 rgb=radiance*(ambient+sun*direct*(.2f+1.8f*saturate(dot(n,s.sun.xyz))));
    rgb*=mix(float3(.041f,.077f,.20f),float3(1),s.sun.w);
    rgb+=radiance*p.light.x*float3(1.7f,.9f,.3f);
#if BL_VISTA
    if(lower){
        float3 veil=float3(.009f,.137f,.203f)*mix(.12f,1.f,s.sun.w);
        if(s.transit.w>0.f)veil*=transitFill(transitAt(p.relative,s.sun.xyz,s.transit));
        float back=length(p.relative-eye)*saturate((h-p.relative.y)/max(.001f,2.f*h-p.relative.y));
        rgb=throughWater(rgb*float3(.43f,.75f,.8f),veil,back);
        return half4(half3(rgb),1.h);
    }
#endif
    float mist=1.f-exp2(-.012f*length(p.relative-eye));
    float3 sky=skyLight(normalize(p.relative-eye),s);
#if BL_VISTA
    if(s.transit.w>0.f)
        sky=transitMist(normalize(p.relative-eye),s.sun.xyz,transitAt(p.relative,s.sun.xyz,s.transit),
                        length(p.relative-eye));
#endif
    rgb=mix(rgb,sky*.44f,mist);
    return half4(half3(rgb),1.h);
}
inline float fieldDensity(float2 cell){
    return .67f*ripples(cell*.0117f,256)+.35f*ripples(cell*.035f,256)
          +.15f*ripples(cell*.081f,256);
}
// Voxel cloud cells ride three heights above the terrain. Their camera
// offset, slow drift and sun direction are shared by the sky and water.
inline float cloudField(float2 p) {
    return fieldDensity((floor(p*.25f)+.5f)*4.f);
}
inline float cloudSun(float3 point,constant Scene& s) {
    if(s.weather.w>.5f)return .33f*frontSun(s.weather.xyz+point,s.sun.xyz,s.frame.z);
    float h=s.cloud.z-point.y;
    if(h<0.f || s.sun.w<.03f)return 1.f;
    float2 at=point.xz+s.cloud.xy+s.sun.xz*(h+2.f)/max(.15f,s.sun.y);
    float coverage=smoothstep(.068f,.25f,fieldDensity(at));
    return 1.f-coverage*s.cloud.w*s.sun.w*smoothstep(0.f,16.f,h);
}
inline float3 clouds(float3 sky,float3 ray,float3 point,constant Scene& s) {
    if(s.weather.w>.5f) {
        float3 horizon=mix(float3(.356f,.46f,.578f),float3(.119f,.196f,.29f),saturate(ray.y));
        float3 bank=frontSky(s.weather.xyz+point,ray,s.sun.xyz,s.frame.z,horizon);
        return mix(sky*.51f,bank,s.sun.w);
    }
    float h=s.cloud.z-point.y;
    if(ray.y<.045f || s.sun.w<.03f || h<=0.f)return sky;
    float2 slope=ray.xz/ray.y;
    float2 drift=s.cloud.xy+point.xz;
    float t=s.tuning.y;
    float reach=smoothstep(.045f,.29f,ray.y)*s.sun.w*smoothstep(0.f,16.f,h);
    float3 light=mix(float3(1.14f,1.21f,1.31f),float3(1.4f,.74f,.37f),t);
    float3 shade=mix(float3(.42f,.57f,.78f),float3(.44f,.274f,.34f),t);
    float alignment=saturate(dot(ray,s.sun.xyz));
    float edgeLight=.62f+.55f*pow(alignment,6.f);
    float2 sunlight=5.f*s.sun.xz/max(.15f,s.sun.y);
    // Near dusk a sunlit edge and the underside of a cloud receive
    // different colors. Use the same directional light in the mirror.
    float forward=t*pow(alignment,12.f);
    shade*=mix(float3(1.f),float3(.66f,.53f,.81f),t);
    light+=float3(.18f,.21f,.14f)*forward;
    float3 c=sky;
    for(int i=2;i>=0;i--) {
        float2 p=slope*(h+4.f*float(i))+drift;
        float density=cloudField(p)-float3(.113f,.132f,.175f)[i];
        if(density<-.014f)continue;
        float opacity=smoothstep(-.014f,.047f,density);
        float sun=1.f-smoothstep(.085f,.224f,cloudField(p+sunlight));
        float rim=1.f-smoothstep(-.012f,.11f,density);
        float3 cloud=mix(shade,light,saturate((.68f*sun+.66f*rim+.22f*float(i))*edgeLight));
        cloud+=float3(.49f,.24f,.082f)*forward*rim*sun;
        c=mix(c,cloud,.82f*opacity);
    }
    return mix(sky,c,reach);
}
// Scatter warm light towards the key with a cooler opposite horizon.
// The same response follows the sky continuously in dynamic lighting.
inline float3 eveningSky(float3 blue,float3 dir,float alignment){
    float height=saturate(dir.y);
    float glow=pow(alignment,12.f);
    float edge=exp2(-6.f*height);
    float3 high=blue*float3(.56f,.72f,.86f);
    float3 low=mix(float3(.982f,.605f,.429f),float3(1.f,.67f,.339f),glow);
    float3 evening=mix(high,low,edge);
    evening+=float3(.23f,.085f,.041f)*(1.f-edge)*exp2(-3.4f*height);
    evening+=float3(.30f,.179f,.017f)*glow+
             float3(.32f,.29f,.112f)*pow(alignment,95.f)+
             float3(.95f,.83f,.53f)*pow(alignment,670.f);
    return evening;
}
inline float3 eveningShoulder(float3 color){
    float3 highlights=max(color-.81f,0.f);
    return min(color,.81f)+highlights/(1.f+3.95f*highlights);
}
inline float3 polarSky(float3 dir,constant Scene &s){
    float3 dark=mix(float3(.006f,.018f,.042f),float3(.0008f,.0017f,.008f),
                    smoothstep(-.02f,.60f,dir.y));
    float3 sky=dark+northern(dir,s.frame.z);
    // The game's own stars are retained at night. Add a sparse fixed
    // star field for the optional daylight-to-night preview.
    if(s.frame.w>.01f && dir.y>.01f) {
        float2 st=dir.xz/(.58f+dir.y)*61.f;
        float k=hashCell(uint2(int2(floor(st))));
        float2 d=fract(st)-mix(float2(.23f),float2(.77f),fract(k*float2(143.21f,59.73f)));
        float energy=smoothstep(.915f,.999f,k)*exp2(-214.f*dot(d,d));
        sky+=float3(.82f,.91f,1.f)*energy*s.frame.w*smoothstep(.01f,.21f,dir.y);
    }
    return sky;
}
inline float3 waves(float2 xz,constant Scene &s,texture2d<half> slopes){
    return poolSurface(slopes,fract((xz-s.frame.xy)/16.f));
}
// The same volume modulates the light seen from either side of the
// interface. Keep its coordinate tied to the measured bed, never UV.
inline float caustic(float3 bottom,float depth,constant Scene& s,texture3d<half> fluxMap){
    if(s.sun.w<.06f)return 0.f;
    return poolChange(fluxMap,bottom.xz-s.frame.xy,depth,s.sun.xyz,length(bottom))*s.sun.w;
}
// The game color remains the fallback if the bent ray leaves the
// submitted terrain. A hit carries the measured submerged path length.
inline float3 bedLight(texture2d<half> bed,uint2 q,float3 entry,float3 regular,float vis){
    if(bed.get_width()==1)return regular;
    float4 wet=float4(bed.read(q));
    if(wet.a<=0.f)return regular;
    float weight=smoothstep(.018f,.17f,wet.a)*(1.f-smoothstep(31.f,44.f,length(entry)));
    float3 light=wet.rgb*(.42f+.58f*vis);
    return mix(regular,light,.945f*weight);
}
inline float3 waterLight(float3 p,float3 dir,float2 uv,float3 raw,float vis,float outdoor,float3 bottom,
                         texture2d<float> reflected,uint plane,constant Scene& s,texture3d<half> fluxMap,texture2d<half> slopes,
                         texture2d<half> bent,uint2 q) {
    float3 surface=waves(p.xz,s,slopes);
    float slope=abs(dot(-dir,surface));
    float3 ray=reflect(dir,surface);
    float fresnel=.032f+.968f*pow(saturate(1.f-slope),5.f);
    float3 sky=s.tuning.x==5.f?polarSky(ray,s):clouds(skyLight(ray,s),ray,p,s);
    float alignment=saturate(dot(ray,s.sun.xyz));
    float amp=.06f+.32f*saturate(1.f-length(p)/65.f);
    float2 offset=((s.view*float4(surface-float3(0,1,0),0)).xy)*float2(1,-1);
    float2 coord=uv+offset*amp;
    float4 reflection=reflected.sample(pixel,coord,level(0));
    float coverage=1.f-smoothstep(.02f,.12f,abs(p.y-mirrorY(plane)));
    float3 mirrored=mix(sky,reflection.rgb/max(reflection.a,.0001f),coverage*reflection.a);
    float3 transmission=raw*raw*mix(float3(.42f,.74f,.75f),float3(.64f,1.19f,1.09f),vis);
    float3 mineral=float3(.006f,.178f,.222f)*mix(.22f,1.f,vis)*mix(.07f,1.f,s.sun.w);
    transmission=mix(transmission,mineral,.44f);
    float focused=caustic(bottom,p.y-bottom.y,s,fluxMap)*vis;
    transmission=max(0.f,transmission+focused*(.65f*transmission+float3(.024f,.069f,.077f)));
#if BL_VISTA
    transmission=bedLight(bent,q,p,transmission,vis);
#endif
    float3 specular=mix(float3(.32f,.62f,1.f),float3(1.f,.83f,.50f),s.sun.w)*vis;
    // The low, wide lobe is sky glare. Narrow glints fade before their
    // footprints become subpixel, so the far bank never sparkles in bands.
    float detail=1.f-smoothstep(12.f,46.f,length(p));
    specular*=(.064f*pow(alignment,38.f)+.33f*pow(alignment,295.f)+
              detail*2.1f*pow(alignment,1730.f))*mix(.09f,1.f,s.sun.w);
    return mix(raw*raw,mix(transmission,mirrored,saturate(.087f+fresnel*.809f))+specular,outdoor);
}
inline bool sameSurface(float observed,float expected,float3 ray,float3 n,float2 size,constant Scene& s) {
    // The game's nearest MSAA sample can be offset by up to half a
    // pixel on either axis. Allow the depth interval spanned by this
    // particular tangent plane, bounded even at a grazing angle.
    float3 eye=(s.view*float4(n,0)).xyz;
    float2 footprint=abs(eye.xy)/(size*float2(s.projection[0].x,s.projection[1].y));
    float tolerance=min(.028f,(footprint.x+footprint.y)/max(.001f,abs(dot(n,ray))));
    return abs(observed-expected)<expected*(.00165f+tolerance)+.0025f;
}
// All lighting up to the original per-sample color is shared by the
// pixel. Keep the clamping point explicit, including at mixed edges.
// In order, the stages are exposure, indirect light, mist, terrain,
// then rain. Clamping after an average would erase subpixel contrast.
struct Exposure {
    float3 offset,scale,center;
    bool additive;
};
inline Exposure scaleTap(float3 factor=1.f){
    return Exposure{0.f,factor,0.f,false};
}
inline float3 exposeTap(float3 original,Exposure e){
    // Keep addition in the original order for sky and sun color.
    if(e.additive)return saturate(original+e.offset-e.center);
    return saturate(e.offset+(original-e.center)*e.scale);
}
inline Exposure shadeHit(float2 pixelPos,float2 size,float4 scene,float4 geo,float z,
                         depth2d<float> light,texture2d<float,access::read> air,
                         texture2d<float> reflected,constant Scene& s,device const uint *choice,
                         texture3d<half> fluxMap,texture2d<half> slopes,texture2d<half> bent,
                         uint plant=0u) {
    uint2 q=uint2(pixelPos);
    float2 uv=pixelPos/size;
    float3 view=cameraRay(uv,s);
    if(uv.x<s.tuning.z)return scaleTap();
    float3 n=normalAt(geo);
    bool water=geo.a>=4.f && z<=scene.a*1.004f && choice[0]!=0xffffffffu;
    bool matches=water || sameSurface(scene.a,z,view,n,size,s);
    // The client's actual depth wins at cutout edges. In the distance a
    // mip of the foliage atlas often discards a different texel than LOD 0.
    bool sky=scene.a>500.f && geo.a<3.f && !water;
    if((!matches||geo.a==0)&&!sky) {
        // Changing daylight to polar night needs exposure compensation
        // for entities too. Do not invent normals or shadows for them.
        float distance=length(view)*scene.a;
        float distant=smoothstep(18.f,56.f,distance);
        if(s.tuning.x==5.f) {
            float3 nearTint=float3(.34f,.46f,.65f);
            // The stock fog is already baked into distant cutout pixels.
            // Applying only the entity exposure made them three times
            // brighter than the night horizon. Match its transmittance.
            float3 fogTint=float3(.139f,.158f,.204f);
            float3 scale=mix(float3(1),mix(nearTint,fogTint,distant),s.frame.w);
            return scaleTap(scale);
        }
        if(s.tuning.y>0 && distant>0.f) {
            float veil=distant*smoothstep(.28f,.88f,scene.b)*s.sun.w;
            return scaleTap(mix(float3(1),float3(1.42f,.82f,.47f),veil));
        }
        return scaleTap();
    }
    float3 world=view*z;
    float3 dir=normalize(view);
    float3 optics=atmosphere(q,water?z:scene.a,air);
    float day=s.sun.w;
    float amber=max(s.tuning.y*day,1.f-abs(2.f*day-1.f));
    float3 sunColor=mix(float3(.20f,.48f,1.f),mix(float3(1.f,.81f,.53f),float3(1.f,.495f,.16f),amber),day);
    float3 skyColor=mix(float3(.013f,.028f,.066f),mix(float3(.34f,.66f,1.f),float3(.96f,.56f,.29f),amber),day);
    bool polar=s.tuning.x==5.f;
    float forced=polar?s.frame.w:0.f;
    float3 source=scene.rgb*mix(float3(1.f),float3(.25f,.33f,.49f),
                                forced*(1.f-geo.b*geo.b*.85f));
    float3 relight=source*source;
    float alignment=saturate(dot(dir,s.sun.xyz));
    float scatter=.49f+1.03f*alignment*alignment+4.7f*pow(alignment,10.f);
    // Exposure adapts at the eye. Unattenuated sky in full sun must
    // never contribute the same shaft intensity as a gap in a dark room.
    float exposed=visibility(solar(float3(0),s),light);
    float shaft=1.f-exp2(-optics.y*.183f);
    float beam=shaft*mix(.18f,.037f,exposed)*(.56f+.39f*scatter)*mix(.47f,1.f,day);
    float aerial=0.f,farFog=0.f;
    float3 haze=mix(float3(.33f,.53f,.78f),float3(1.f,.67f,.43f),amber);
    float3 mist=mix(haze,sqrt(sunColor),.28f*alignment)*mix(.26f,1.f,day);
    if(!sky) {
        float ext=fract(geo.a)*2.f;
        float block=geo.b;
        float outside=smoothstep(.05f,.74f,ext);
#if BL_VISTA
        bool solid=plant==0u&&geo.w>=1.f&&geo.w<2.f;
        float3 bias=vistaShadowNormal(plant,n,s.sun.xyz);
        float vis=(solid?solidSun(world,n,light,s):visible(world,bias,light,s))*cloudSun(world,s);
#else
        float vis=visible(world,n,light,s)*cloudSun(world,s);
#endif
        float facing=dot(n,s.sun.xyz);
        float direct=saturate(facing*.95f+.05f);
        float3 sunlight=sunColor;
#if BL_VISTA
        if(plant){
            direct=vistaPlantSun(plant,n,s.sun.xyz);
            if(plant==5u)sunlight*=float3(1.10f,1.f,.76f);
        }else
#endif
        if(floor(geo.a)==2) {
            // Light transmitted through foliage is warmer and softer.
            direct=.26f+.78f*abs(facing);
            sunlight*=float3(1.19f,1.f,.65f);
        }
        float3 sp=solar(world,s);
        float radius=max(abs(sp.x),abs(sp.y));
        float edge=smoothstep(.78f,.99f,radius);
        float3 indirect=mix(float3(.50f,.82f,1.22f),float3(.47f,.713f,1.105f),day)*(.9f+.20f*n.y);
        indirect+=float3(.38f,.41f,.18f)*max(-n.y,0.f);
        if(polar)indirect*=float3(.80f,1.14f,1.17f);
        float3 diffuse=pow(max(.0001f,source),float3(mix(1.89f,1.78f,day)));
        if(plant==7u)diffuse*=.76f;
        float3 ground=diffuse*(indirect*exp2(-5.f*optics.x)+1.2f*optics.z*float3(.95f,1.f,.5f));
        float3 sunlit=diffuse*sunlight*(3.1f*direct+.10f)*vis;
        float3 lit=ground+sunlit;
        float3 local=relight*mix(float3(1.f),float3(1.42f,1.f,.76f),block*block);
        relight=mix(local,lit,outside*(1.f-edge)*(1.f-block*.79f));
        if(water)relight=waterLight(world,dir,uv,source,vis,outside,view*scene.a,reflected,choice[0],s,fluxMap,slopes,bent,q);
        else if(s.weather.w>.5f){
            // Wet porous surfaces darken. A shallow specular lobe picks
            // up the sky along with sunlight on upward-facing facets.
            float wet=outside*smoothstep(.0f,.51f,n.y)*(1.f-block*block);
            float fresnel=.027f+.37f*pow(saturate(1.f+dot(n,dir)),5.f);
            float rim=pow(saturate(dot(reflect(dir,n),s.sun.xyz)),52.f)*vis;
            relight*=mix(float3(1.f),float3(.59f,.66f,.756f),outside*(1.f-.86f*block));
            relight+=wet*day*(float3(.236f,.338f,.465f)*fresnel+float3(.54f,.52f,.491f)*rim);
        }
        float range=length(world);
        aerial=(1.f-exp2(-.017f*range))*.172f*outside*(1.f-smoothstep(76.f,168.f,range));
        // Replace the distant blue contribution only where the client
        // has already integrated fog. Nearby birch bark stays neutral.
        float hazy=saturate(min(scene.r*1.52f,min(scene.g*1.21f,scene.b)));
        farFog=outside*smoothstep(32.f,98.f,range)*hazy;
        beam*=outside*(1.f-smoothstep(48.f,103.f,range));
    } else {
        if(polar) {
            float3 emission=polarSky(dir,s);
            float3 stars=scene.rgb*(1.f-s.frame.w);
            float3 sky=sqrt(tone(emission+stars*stars));
            return Exposure{sky,1.f,scene.rgb,true};
        }
        // Preserve Bedrock's clouds and celestial details. A gradient
        // and an aureole belong to the light, never an extra sun disc.
        float3 night=scene.rgb+sqrt(skyColor)*.27f*(1.f-smoothstep(0.f,.48f,dir.y));
        float3 gradient=mix(float3(.93f,.99f,1.028f),float3(.69f,.87f,1.f),smoothstep(-.1f,.49f,dir.y));
        float3 blue=scene.rgb*gradient;
        float band=exp2(-4.f*max(dir.y,0.f));
        float3 sunset=mix(blue*.95f,float3(1.f,.644f,.371f),band*.81f);
        if(s.tuning.y>0.f)sunset=mix(sunset,eveningSky(blue,dir,alignment),s.tuning.y);
        float3 noon=mix(blue,sunset,amber);
        float cloud=smoothstep(.76f,.95f,scene.r);
        noon=mix(noon,scene.rgb,cloud*.86f);
        noon+=sunColor*pow(alignment,16.f)*.125f;
        // Compress the direct glow before adding clouds. The sun
        // may be behind a cloud and its edge must still be visible.
        noon=mix(noon,eveningShoulder(noon),s.tuning.y);
        float3 heavens=mix(night,noon,day);
        heavens=sqrt(clouds(heavens*heavens,dir,float3(0),s));
        return Exposure{heavens,1.f,scene.rgb,true};
    }
    float3 c=sqrt(tone(max(relight,0.f)));
    c=mix(float3(luma(c)),c,1.11f);
    c=mix(c,mist,aerial);
    float3 horizon=float3(.98f,.674f,.444f);
    float3 tinted=c*float3(1.36f,.86f,.54f);
    c=mix(c,mix(tinted,horizon,farFog*.68f),saturate(farFog*1.52f)*amber);
    if(polar)c=mix(c,float3(.080f,.137f,.207f),saturate(farFog*1.28f));
    c=mix(c,sqrt(sunColor)*mix(.5f,1.f,day),min(beam,.20f));
    // Scale subpixel variation along with exposure during daylight
    // previews. Unscaled MSAA residuals leave a bright rim in moonlight.
    return Exposure{c,float3(mix(1.f,.32f,forced)),scene.rgb,false};
}
#if BL_VISTA
// The live draw can point-sample a whole texel even when a pixel
// straddles two. It has the right local illumination. The normal pass
// has the filtered material at the same position. Fit the light gain
// across a short, depth- and plane-checked run, retaining its mean.
// Apply the difference only to opaque surfaces with good support.
#define BL_DYE_FILTER 1
inline float3 fittedTexel(float3 left,float3 center,float3 right,
                          float3 a,float3 b,float3 c){
    float3 sum=a+b+c;
    float3 scale=clamp((left+center+right)/max(sum,.09f),.18f,1.55f);
    float3 error=(left+right-2.f*center)-(a+c-2.f*b)*scale;
    // An overlay, contact shadow or unrecognized material can change
    // illumination abruptly. Do not transfer light across that step.
    float3 disagreement=abs((left-right)-(a-c)*scale);
    float3 trust=(1.f-smoothstep(.095f,.22f,disagreement))*smoothstep(.09f,.27f,sum);
    // With a single point sample on the wrong side of a texel edge,
    // the center itself biases the mean. Reject a solitary lighting
    // outlier against the range of the two independent gain estimates.
    float3 leftFit=left/max(a,.045f),rightFit=right/max(c,.045f);
    float3 robust=clamp(center,b*min(leftFit,rightFit),b*max(leftFit,rightFit))-center;
    float3 support=.86f*smoothstep(.045f,.12f,min(b,min(a,c)));
    return trust*clamp(mix(error*(1.f/3.f),robust,support),-.14f,.14f);
}
inline float3 stableTexel(uint2 q,float4 scene,float4 face,float depth,float2 size,
                          texture2d<float> raw,texture2d<float> g,constant Scene& s,
                          texture2d<float> dye){
    if(face.w<1.f||face.w>=3.f||depth<5.f||depth>60.f||
       any(q==0u)||any(q+1>=uint2(size)))return scene.rgb;
    float3 ray=cameraRay((float2(q)+.5f)/size,s);
    float3 n=normalAt(face);
    float slope=dot(ray,n);
    if(abs(slope)<.004f||!sameSurface(scene.w,depth,ray,n,size,s))return scene.rgb;
    float3 view=(s.view*float4(n,0)).xyz;
    float2 step=2.f/(size*float2(s.projection[0].x,s.projection[1].y));
    float2 tilt=view.xy*float2(1,-1)*step/slope;
    float2 width=16.f*depth*sqrt(step*step+tilt*tilt);
    float3 correction=0.f;
    float strength=0.f;
    bool opaque=face.w<2.f&&dye.get_width()==uint(size.x)&&dye.get_height()==uint(size.y);
    float4 pigment=opaque?dye.read(q):float4(0);
    opaque=opaque&&pigment.a>0.f&&vistaPlantKind(pigment.a,n)==0u;
    // A validated opaque atlas sample already integrates the projected
    // footprint. Use it as detail, scaled by measured light from this
    // same plane. Never borrow across a silhouette, a tint seam or UI.
    for(int i=0;i<2;i++){
        float amount=opaque?smoothstep(.11f,.42f,width[i]):smoothstep(.29f,1.04f,width[i]);
        if(amount<=0.f||abs(tilt[i])>.045f)continue;
        uint2 delta=i?uint2(0,1):uint2(1,0);
        float4 a=raw.read(q-delta),b=raw.read(q+delta);
        float2 predicted=scene.w/(1.f+float2(-tilt[i],tilt[i]));
        if(any(abs(float2(a.w,b.w)-predicted)>.00165f*scene.w+.0025f))continue;
        float4 diff=max(abs(g.read(q-delta)-face),abs(g.read(q+delta)-face));
        if(any(diff>float4(.002f,.002f,.03f,.02f)))continue;
        if(opaque){
            float4 u=dye.read(q-delta),v=dye.read(q+delta);
            if(min(u.a,v.a)<=0.f||vistaPlantKind(u.a,n)||vistaPlantKind(v.a,n))continue;
            float3 shift=fittedTexel(a.rgb,scene.rgb,b.rgb,u.rgb,pigment.rgb,v.rgb);
            float3 avg=.25f*(a.rgb+b.rgb)+.5f*scene.rgb;
            float3 tex=.25f*(u.rgb+v.rgb)+.5f*pigment.rgb;
            float3 integrated=avg*pigment.rgb/max(tex,.045f)-scene.rgb;
            float3 ratio=scene.rgb/max(pigment.rgb,.045f);
            float3 agreement=1.f-smoothstep(.10f,.32f,abs(ratio-avg/max(tex,.045f)));
            shift=mix(shift,clamp(integrated,-.09f,.09f),
                      agreement*smoothstep(.34f,.97f,width[i])*.72f);
            correction+=amount*shift;
            strength+=amount;
            continue;
        }
        float3 lo=min(a.rgb,b.rgb),hi=max(a.rgb,b.rgb);
        float3 change=clamp(scene.rgb,lo,hi)-scene.rgb;
        // A falling row of texels can alternate even when its current
        // sample isn't an extremum. Integrate that axis only as texels
        // shrink. Keep a true step with a flat neighbor on either side.
        if(face.w<2.f){
            float3 dl=abs(scene.rgb-a.rgb),dr=abs(scene.rgb-b.rgb);
            float3 both=smoothstep(.004f,.033f,min(dl,dr));
            float3 average=.5f*(a.rgb+b.rgb)-scene.rgb;
            change=mix(change,average,both*smoothstep(.44f,1.25f,width[i]));
        }
        float3 gap=max(abs(scene.rgb-lo),abs(scene.rgb-hi));
        amount*=1.f-smoothstep(.10f,.24f,max(gap.r,max(gap.g,gap.b)));
        correction+=amount*change;
        strength+=amount;
    }
    return saturate(scene.rgb+(opaque?.90f:.54f)*correction/max(1.f,strength));
}
#endif
inline Exposure shadeWorld(float4 position,
                        texture2d<float> raw,texture2d<float> g,
                        depth2d<float> projected,depth2d<float> light,
                        texture2d<float,access::read> air,
                        texture2d<float> reflected,
                        constant Scene& s,device const uint *choice,texture3d<half> fluxMap,texture2d<half> slopes,
                        texture2d<half> bent
#if BL_VISTA
                        ,texture2d<float> dye
#endif
                        ) {
    uint2 q=uint2(position.xy);
    float2 size=float2(raw.get_width(),raw.get_height());
    float4 scene=raw.read(q),face=g.read(q);
    float z=linearZ(projected.read(q),s);
    uint plant=0u;
#if BL_VISTA
    float3 original=scene.rgb;
    if(face.w>=1.f&&face.w<3.f)plant=vistaPlantKind(dye.read(q).a,normalAt(face));
    scene.rgb=stableTexel(q,scene,face,z,size,raw,g,s,dye);
#endif
    Exposure e=shadeHit(position.xy,size,scene,face,z,light,air,reflected,s,choice,fluxMap,slopes,bent,plant);
#if BL_VISTA
    // Only recenter the per-sample residual on a relit solid.
    if(any(scene.rgb!=original)&&!e.additive&&all(e.center==scene.rgb))e.center=original;
#endif
    return e;
}
#if BL_VISTA && BL_SAMPLES == 2
// One pixel can straddle the top of a grass block and a different
// block behind it. Validate both actual taps against submitted planes.
// A color or depth proximity test alone can leak onto players or glass.
inline bool ledgeFace(float2 pos,float4 hit,float2 size,texture2d<float> raw,
                      texture2d<float> g,depth2d<float> projected,constant Scene& s,
                      thread float4& material,thread uint2& witness){
    int2 q=int2(pos);
    float3 at=cameraRay(pos/size,s);
    float best=1.e6f;
    for(int i=0;i<9;i++){
        int2 offset=int2(i%3,i/3)-1;
        int2 cell=q+offset;
        if(any(cell<0)||any(cell>=int2(size)))continue;
        uint2 k=uint2(cell);
        float4 face=g.read(k);
        if(face.w<1.f||face.w>=3.f)continue;
        float3 n=normalAt(face);
        float z=linearZ(projected.read(k),s);
        float3 center=cameraRay((float2(cell)+.5f)/size,s);
        float slope=dot(n,at);
        if(abs(slope)<.002f)continue;
        float distance=z*dot(n,center)/slope;
        float error=abs(distance-hit.w);
        if(error>.0017f*hit.w+.0015f)continue;
        float4 peer=raw.read(k);
        // The current pixel contains two colors. Its own center is a
        // valid geometric witness even when its resolved color is mixed.
        bool self=all(offset==0);
        if(!self&&!sameSurface(peer.w,z,center,n,size,s))continue;
        float3 gap=abs(peer.rgb-hit.rgb);
        float difference=max(gap.x,max(gap.y,gap.z));
        if(!self&&difference>.14f)continue;
        float score=self?0.f:1.f+error+2.f*difference+.08f*float(abs(offset.x)+abs(offset.y));
        if(score<best){best=score;material=face;witness=k;}
    }
    return best<1.e6f;
}
#endif
#if BL_VISTA
#define HZ_TEXTURES , texture2d<float> distant [[texture(6)]], texture2d<float> bounce [[texture(7)]], texture2d<float> support [[texture(8)]], texture2d<uint> closest [[texture(9)]], texture2d<float> marine [[texture(10)]], texture2d<float,access::read> response [[texture(12)]], texture2d<half> bent [[texture(15)]], texture2d<float> dye [[texture(16)]], constant float4& chart [[buffer(2)]]
// Thin shelves of voxel cloud can be in sunlight when the lake is
// dark. Evaluate their lighting at cloud height, independently of the
// eye or receiver below. Keep the same ray when looking in water.
inline float3 clientTransitSky(float3 ray,float3 origin,float cone,constant Scene& s){
    float3 key=s.sun.xyz;
    TransitSite here=transitAt(origin,key,s.transit);
    float3 sky=transitSky(ray,key,here,s.frame.z,cone);
    float height=s.cloud.z-origin.y;
    if(ray.y<.028f||height<0.f)return sky;
    float3 at=origin+ray*height/ray.y;
    float2 uv=s.cloud.xy+at.xz;
    float D=cloudField(uv);
    float density=smoothstep(.149f,.233f,D);
    if(density<=0.f)return sky;
    TransitSite there=transitAt(at,key,s.transit);
    float d=saturate(dot(key,ray));
    float edge=1.f-smoothstep(.13f,.36f,cloudField(uv+key.xz*18.f));
    float3 color=transitFill(there)*float3(.105f,.136f,.185f);
    color+=transitSun(there)*(.18f+.87f*edge);
    color+=sky*.083f*(1.f-smoothstep(.26f,.46f,D));
    float w=density*smoothstep(.03f,.22f,ray.y)*smoothstep(0.f,15.f,height);
    return mix(sky,color,w*(.96f-.74f*smoothstep(.942f,.986f,d)));
}
inline float3 transitDisplay(float3 c){
    float3 x=max(0.f,1.31f*c);
    return sqrt(saturate(x*(1.75f*x+.077f)/(x*(1.69f*x+.56f)+.193f)));
}
// The view-dependent term uses an actual underside from the live
// geometry pass. A missing ceiling can never project a sky window.
// Fogged foreground retains the original per-sample residuals.
inline Exposure submerged(float4 scene,float4 geo,float z,float3 ray,float3 channels,
                          depth2d<float> light,texture2d<float> reflected,float height,constant Scene& s,texture3d<half> fluxMap,texture2d<half> slopes){
    float3 dir=normalize(ray);
    float3 n=normalAt(geo);
    float3 p=ray*z;
    bool sheet=geo.w>=3.f&&geo.w<4.f&&n.y<-.96f&&dir.y>.016f&&
               z<=scene.a*1.006f+.022f&&abs(p.y-height)<.042f+z*.0025f;
    float visibilityDay=mix(.071f,1.f,s.sun.w);
    float wet=saturate(s.weather.w);
    float3 volume=mix(float3(.0045f,.148f,.229f),float3(.0045f,.106f,.165f),wet);
    volume*=visibilityDay*(.83f+.23f*dir.y)*exp(-.041f*height);
    float3 sunColor=mix(float3(1.f,.956f,.715f),float3(1.f,.681f,.383f),s.tuning.y);
    float3 key=normalize(s.sun.xyz);
    float3 solarWater=normalize(float3(key.x/waterIndex,sqrt(1.f-dot(key.xz,key.xz)/(waterIndex*waterIndex)),
                                              key.z/waterIndex));
    float forward=pow(saturate(dot(dir,solarWater)),9.f);
    // The second channel is integrated sunlight. The first is
    // occlusion and must never brighten a shadow on the bottom.
    float beam=(1.f-exp(-max(0.f,channels.y)*.054f))*s.sun.w*(1.f-.8f*wet);
    float flux=1.f;
    float3 attenuation=1.f;
    if(s.transit.w>0.f){
        TransitSite site=transitAt(0.f,key,s.transit);
        attenuation=transitFill(site);
        volume*=attenuation;
        flux=site.flux;
        beam*=flux;
    }
    float3 shafts=beam*float3(.074f,.140f,.155f)*(.15f+.85f*forward);
    if(sheet){
        float dist=length(p);
        float3 normal=waves(p.xz,s,slopes);
        InterfaceRay split=bendSurface(dir,normal);
        constexpr sampler linearSampler(coord::normalized,filter::linear,address::clamp_to_edge);
        float3 down=normalize(float3(split.below.x,-abs(split.below.y),split.below.z));
        float4 bottom=reflected.sample(linearSampler,sampleDisk(down,true),level(0));
        float3 interior=mix(volume*(.6f+.64f*abs(down.y)),bottom.rgb/max(.0001f,bottom.a),
                            saturate(bottom.a));
        float3 outside=0.f;
        if(split.transmission>0.f){
            float3 refracted=normalize(float3(split.air.x,max(.0001f,split.air.y),split.air.z));
            float4 shore=reflected.sample(linearSampler,sampleDisk(refracted,false),level(0));
            float3 sky=s.tuning.x==5.f?polarSky(refracted,s):clouds(skyLight(refracted,s),refracted,p,s);
            float sun=pow(saturate(dot(refracted,key)),1800.f);
            sky+=sunColor*sun*3.6f*s.sun.w*(1.f-.87f*wet);
            if(s.transit.w>0.f)sky=clientTransitSky(refracted,p,.004f,s);
            outside=mix(sky,shore.rgb/max(.0001f,shore.a),saturate(shore.a));
        }
        float transition=split.transmission*smoothstep(0.f,.014f,split.critical);
        float3 arrival=mix(interior,outside,transition);
        float3 value=throughWater(arrival,volume,dist)+shafts;
        float3 lit=sqrt(saturate(value/(1.f+.43f*value)));
        // Preserve a little of the water sheet's measured surface color.
        lit=mix(lit,scene.rgb,.065f);
        return Exposure{lit,float3(.10f),scene.rgb,false};
    }
    float distance=min(length(ray)*scene.a,100.f);
    float3 c=scene.rgb*scene.rgb;
    float support=1.f-smoothstep(6.f,29.f,distance);
    if(geo.a>=1.f&&geo.a<3.f&&abs(z-scene.a)<.016f+.009f*z&&distance<38.f){
        float sun=visible(p,n,light,s)*cloudSun(p,s);
        float direct=flux*sun*(.28f+.72f*max(dot(solarWater,n),0.f));
        float focused=caustic(p,height-p.y,s,fluxMap)*direct;
        float3 tint=mix(float3(.69f,.91f,1.01f),float3(.95f,1.29f,1.3f),direct);
        c*=tint;
        c=max(0.f,c+focused*(c*.73f+float3(.019f,.058f,.071f)));
        c+=c*min(geo.z*2.f,1.f)*float3(1.f,.48f,.16f);
    }
    // Bedrock has already attenuated the nearby solids. Roll off their
    // contribution with range, and never send a dry landscape through
    // the water just because its game depth is valid.
    c*=attenuation*mix(.18f,1.f,s.sun.w);
    float3 attenuated=throughWater(c,volume,distance*.47f);
    c=mix(volume,attenuated,.17f+.83f*support)+shafts;
    return Exposure{sqrt(saturate(c)),float3(support*mix(.31f,.9f,s.sun.w)),scene.rgb,false};
}
// Two fullscreen triangles share the tile and its original MSAA color.
// Exactly one survives the vertex stage. Keeping this branch out of the
// fragment entry points keeps the dry path's register budget independent
// of the complexity of the underwater optics.
vertex float4 blMediumTriangle(uint vid [[vertex_id]],device const uint* choice [[buffer(0)]]){
    bool dive=vid>=3u;
    if(dive!=(choice[1]!=0xffffffffu))return float4(2,2,0,1);
    uint i=vid%3u;
    return float4(i==1u?3.f:-1.f,i==2u?3.f:-1.f,0.f,1.f);
}
#define DIVE_INPUTS float4 position [[position]],float4 base [[color(0)]],\
    texture2d<float> raw [[texture(0)]],texture2d<float> g [[texture(1)]],\
    depth2d<float> projected [[texture(2)]],depth2d<float> light [[texture(3)]],\
    texture2d<float,access::read> air [[texture(4)]],texture2d<float> reflected [[texture(5)]],\
    texture3d<half> fluxMap [[texture(13)]],texture2d<half> slopes [[texture(14)]],\
    constant Scene& s [[buffer(0)]],device const uint* choice [[buffer(1)]]
inline float4 diveWorld(float4 position,float4 base,texture2d<float> raw,texture2d<float> g,
                        depth2d<float> projected,depth2d<float> light,texture2d<float,access::read> air,
                        texture2d<float> reflected,constant Scene& s,device const uint* choice,texture3d<half> fluxMap,texture2d<half> slopes){
    uint2 q=uint2(position.xy);
    float2 uv=position.xy/float2(raw.get_width(),raw.get_height());
    if(uv.x<s.tuning.z)return base;
    float3 dir=cameraRay(uv,s);
    float3 path=air.read(min(q>>1,uint2(air.get_width(),air.get_height())-1u)).rgb;
    Exposure e=submerged(raw.read(q),g.read(q),linearZ(projected.read(q),s),dir,path,light,
                         reflected,liquidHeight(choice),s,fluxMap,slopes);
    return float4(exposeTap(base.rgb,e),base.a);
}
#define DIVE_WORLD() diveWorld(position,base,raw,g,projected,light,air,reflected,s,choice,fluxMap,slopes)
fragment float4 blDive(DIVE_INPUTS){return DIVE_WORLD();}
// Sky and its water reflection cannot both be visible at the same
// location. Evaluate exactly one interval at each participating pixel,
// with the same cloud and disk integrator shared between the two views.
// This also keeps the angular field out of the MSAA fragment kernels.
kernel void blSkyWindow(texture2d<float,access::read> raw [[texture(0)]],
                        texture2d<float,access::read> geom [[texture(1)]],
                        depth2d<float,access::read> projected [[texture(2)]],
                        texture2d<float> reflected [[texture(3)]],
                        texture2d<half,access::write> window [[texture(4)]],
                        texture2d<half> slopes [[texture(5)]],
                        device const uint *choice [[buffer(0)]],constant Scene& s [[buffer(1)]],
                        uint2 q [[thread_position_in_grid]]){
    uint2 size=uint2(raw.get_width(),raw.get_height());
    if(any(q>=size)||choice[1]!=0xffffffffu)return;
    float surface=geom.read(q).a,seen=raw.read(q).w;
    float z=linearZ(projected.read(q),s);
    bool lake=surface>=4.f&&z<=seen*1.004f&&choice[0]!=0xffffffffu;
    bool empty=seen>500.f&&surface<3.f;
    if(!lake&&!empty)return;
    float2 uv=(float2(q)+.5f)/float2(size);
    float3 ray=cameraRay(uv,s),d=normalize(ray);
    float3 origin=0.f,normal=float3(0,1,0);
    float cone=2.f/(s.projection[1].y*float(size.y));
    if(lake){
        origin=ray*z;
        normal=waves(origin.xz,s,slopes);
        d=reflect(d,normal);
        cone=max(2.5f*cone,.005f);
    }
    float3 sky=clientTransitSky(d,origin,cone,s);
    float fraction=1.f;
    if(lake){
        float2 stretch=(s.view*float4(normal-float3(0,1,0),0)).xy*float2(1,-1);
        float2 location=uv+stretch*(.061f+.32f*saturate(1.f-length(origin)/65.f));
        float4 sample=reflected.sample(pixel,location,level(0));
        float hit=1.f-smoothstep(.02f,.12f,abs(origin.y-mirrorY(choice[0])));
        sky=mix(sky,sample.rgb/max(.0001f,sample.a),hit*sample.a);
        float slope=abs(dot(d,normal));
        float f=.023f+.977f*pow(saturate(1.f-slope),5.f);
        fraction=saturate(.037f+.945f*f);
    }
    window.write(half4(half3(sky),half(fraction)),q);
}
// Receivers are world-space intersections, including the reflected ray origin.
// Only air above uncovered sky can expose the photosphere directly.
inline float4 eclipseResponse(uint2 q,float3 ray,float z,float4 scene,float4 geo,
                    depth2d<float> light,texture2d<float,access::read> air,texture2d<half,access::read> window,
                    float2 size,device const uint* choice,constant Scene& s,texture3d<half> fluxMap,
                    texture2d<half> bent){
    float3 d=normalize(ray),n=normalAt(geo),key=s.sun.xyz;
    float3 p=ray*z;
    bool water=geo.w>=4.f&&z<=scene.w*1.004f&&choice[0]!=0xffffffffu;
    if(scene.a>500.f&&geo.a<3.f&&!water){
        float3 sky=float3(window.read(q).rgb);
        return float4(transitDisplay(sky),-2.f);
    }
    if(geo.w<1.f||(!water&&!sameSurface(scene.w,z,ray,n,size,s))){
        // Preserve the shape and detail of entities. They have game
        // depth but no terrain normal and cannot receive a tree shadow.
        TransitSite spot=transitAt(ray*min(scene.w,180.f),key,s.transit);
        return float4(sqrt(transitFill(spot)),-1.f);
    }
    TransitSite spot=transitAt(p,key,s.transit);
    float3 fill=transitFill(spot),sun=transitSun(spot);
    float3 optics=atmosphere(q,water?z:scene.w,air);
    float vis=(geo.w>=1.f&&geo.w<2.f?solidSun(p,n,light,s):visible(p,n,light,s))*cloudSun(p,s);
    float block=geo.z*geo.z;
    float outdoor=smoothstep(.05f,.73f,fract(geo.w)*2.f);
    float3 source=scene.rgb*scene.rgb;
    float3 local=source*(1.f+float3(.49f,.18f,.03f)*block);
    float3 value;
    if(water){
        float4 mirrored=float4(window.read(q));
        float3 tint=mix(source*float3(.51f,.77f,.91f),float3(.008f,.141f,.187f),.49f);
        float3 transmitted=tint*fill*(.27f+.65f*vis);
        float3 bed=ray*scene.a;
        float focus=caustic(bed,p.y-bed.y,s,fluxMap)*vis;
        transmitted=max(0.f,transmitted+focus*sun*(.57f*transmitted+float3(.03f,.081f,.104f)));
        transmitted=bedLight(bent,q,p,transmitted,vis);
        value=mix(transmitted,mirrored.rgb,mirrored.a);
    }else{
        float lightFacing=saturate(dot(n,key));
        float leaf=step(2.f,geo.w)*(1.f-step(3.f,geo.w));
        float3 scatter=fill*float3(.468f,.603f,.943f)*(.89f+.19f*n.y);
        scatter=source*(scatter*exp2(-4.6f*optics.x)+optics.z*1.12f*fill);
        float angle=mix(lightFacing,.23f+.71f*abs(dot(n,key)),leaf);
        float3 direct=source*sun*(2.91f*angle+.093f)*vis;
        direct*=mix(float3(1),float3(1.23f,1.f,.65f),leaf);
        value=scatter+direct;
    }
    value=mix(local,value,outdoor*(1.f-.84f*block));
    float dist=length(p);
    float3 mist=transitMist(d,key,spot,dist);
    float veil=(1.f-exp(-.00034f*dist))*outdoor;
    value=mix(value,mist,veil);
    float mu=saturate(dot(key,d));
    float focus=.34f+.76f*mu*mu+2.85f*pow(mu,17.f);
    value+=sun*focus*(1.f-exp(-.062f*optics.y))*.056f*outdoor;
    return float4(transitDisplay(value),spot.flux);
}
// Encode the common response once per pixel. RGB carries either a
// final tone or an entity multiplier. A negative fourth value marks
// sky or entities. For other surfaces it is the exact exposed area.
// All four channels are 32-bit, including at partial contacts.
kernel void blEclipseLight(texture2d<float> raw [[texture(0)]],texture2d<float> g [[texture(1)]],
                            depth2d<float> projected [[texture(2)]],depth2d<float> light [[texture(3)]],
                            texture2d<float,access::read> air [[texture(4)]],
                            texture2d<float> distant [[texture(6)]],
                            texture2d<half,access::read> window [[texture(11)]],
                            texture2d<float,access::write> result [[texture(12)]],
                            texture3d<half> fluxMap [[texture(13)]],
                            texture2d<half> bent [[texture(15)]],
                            constant Scene& s [[buffer(0)]],device const uint* choice [[buffer(1)]],
                            uint2 q [[thread_position_in_grid]]){
    uint2 size=uint2(raw.get_width(),raw.get_height());
    if(any(q>=size)||choice[1]!=0xffffffffu)return;
    float4 scene=raw.read(q),geo=g.read(q);
    float3 ray=cameraRay((float2(q)+.5f)/float2(size),s);
    float exact=linearZ(projected.read(q),s);
    if(distant.get_width()>1){
        float3x3 camera=transpose(float3x3(s.view[0].xyz,s.view[1].xyz,s.view[2].xyz));
        float center=vistaCenterDepth(scene.w,exact,geo,ray,
                     camera[0]/s.projection[0].x,camera[1]/s.projection[1].y,
                     s.sampleOffsets[0],s.sampleOffsets[1]);
        if(center!=scene.w)exact=scene.w;
    }
    result.write(eclipseResponse(q,ray,exact,scene,geo,light,air,window,float2(size),choice,s,fluxMap,bent),q);
}
inline Exposure eclipseGrade(float4 response,float3 center,float4 geo){
    if(response.w<-.5f){
        if(response.w< -1.5f)return Exposure{response.rgb,.13f,center,false};
        return scaleTap(response.rgb);
    }
    float3 fill=transitFill(TransitSite{float2(0),0.f,response.w});
    float outdoor=smoothstep(.05f,.73f,fract(geo.w)*2.f);
    float block=geo.z*geo.z;
    float3 residual=mix(float3(1.f),sqrt(fill),outdoor*(1.f-block));
    return Exposure{response.rgb,residual,center,false};
}
struct WorldLight {Exposure exposure;VistaBlend lens;};
inline WorldLight uniformWorld(Exposure e){
    return WorldLight{e,VistaBlend{1.f,0.f,0.f}};
}
inline float4 applyWorld(float4 base,WorldLight light){
    return vistaMix(float4(exposeTap(base.rgb,light.exposure),base.a),light.lens);
}
inline WorldLight finishWorld(float4 position,texture2d<float> raw,texture2d<float> g,
                           depth2d<float> projected,depth2d<float> light,texture2d<float,access::read> air,
                           texture2d<float> reflected,constant Scene& s,device const uint* choice,
                           texture2d<float> distant,texture2d<float> bounce,texture2d<float> support,texture2d<uint> closest,
                           texture2d<float> marine,texture2d<float,access::read> response,constant float4& chart,bool eclipse,texture3d<half> fluxMap,texture2d<half> slopes,
                           texture2d<half> bent,texture2d<float> dye){
    uint2 q=uint2(position.xy);
    float2 uv=position.xy/float2(raw.get_width(),raw.get_height());
    if(uv.x<s.tuning.z)return uniformWorld(scaleTap());
    float3 ray=cameraRay(uv,s);
    float exact=linearZ(projected.read(q),s);
    float4 scene=raw.read(q);
    float4 behind=0.f;
    float weight=0.f;
    if(distant.get_width()>1){
        behind=distant.read(q);
        float4 face=g.read(q);
        float3x3 camera=transpose(float3x3(s.view[0].xyz,s.view[1].xyz,s.view[2].xyz));
        float center=vistaCenterDepth(scene.w,exact,face,ray,
                      camera[0]/s.projection[0].x,camera[1]/s.projection[1].y,
                      s.sampleOffsets[0],s.sampleOffsets[1]);
        weight=vistaWeight(behind,center,face.w,exact,ray,support,chart,distant,q);
        // Use aligned depth for the acceptance test in the transition
        // band only. The source buffer and world-space hit never move.
        if(center!=scene.w)exact=scene.w;
        behind.r=abs(behind.r);
        behind.g=abs(behind.g);
#if BL_SAMPLES == 1
        if(weight>=1.f&&behind.w>1.f&&face.w<3.f&&support.get_width()<=1){
            float pixelWidth=2.f*behind.w/(s.projection[1].y*float(raw.get_height()));
            behind.rgb=vistaStepColor(q,behind,behind.w*length(ray),pixelWidth,distant,raw,g);
        }
#endif
#if BL_SAMPLES == 2
        // A distant silhouette can have two different, fully fogged
        // game samples even when the center ray has perfect coverage.
        // Reconstruct the two measured surfaces before the early exit.
        if(scene.w>=55.f&&scene.w<176.f&&face.w<3.f&&(weight==0.f||weight==1.f)){
            uint4 pair=closest.read(q);
            if(pair.w>=4u){
                float rear=float(as_type<half>(ushort(pair.w>>1)));
                float3 mixed;
                if(vistaPair(q,scene,pair,rear,ray,raw,g,distant,closest,
                        camera[0]/s.projection[0].x,camera[1]/s.projection[1].y,
                        s.sampleOffsets[0],s.sampleOffsets[1],mixed)){
                    if(rear<500.f)return uniformWorld(Exposure{mixed,0.f,0.f,false});
                    if(!eclipse&&behind.w>=0.f){
                        uint slot=(pair.w&1u)^1u;
                        float2 size=float2(raw.get_width(),raw.get_height());
                        float2 step=float2(s.sampleOffsets[0][slot],-s.sampleOffsets[1][slot]);
                        float3 stock=saturate(2.f*scene.rgb-float3(pair.rgb)/255.f);
                        float4 back=vistaBackground(q,int2(sign(step)),scene.w,stock,raw,g,distant);
                        // Restore exactly half coverage. No sky color can
                        // replace a measured hill beyond the game radius.
                        if(back.w>0.f&&vistaWeight(back,rear,0.f,rear,ray,support,chart,distant,q)>=1.f)
                            return uniformWorld(Exposure{.5f*(mixed+back.rgb),0.f,0.f,false});
                        if(back.w<0.f&&ray.y>=-.007f){
                            float2 at=position.xy+.5f*step*size;
                            Exposure sky=shadeHit(at,size,float4(stock,rear),float4(0),rear,
                                            light,air,reflected,s,choice,fluxMap,slopes,bent);
                            float3 c=.5f*(mixed+exposeTap(stock,sky));
                            return uniformWorld(Exposure{c,0.f,0.f,false});
                        }
                    }
                }
            }
        }
#endif
        // The incoming result replaces the whole pixel. No near-field
        // shading, reflection or volumetric integration can survive it.
        if(weight>=1.f)return uniformWorld(Exposure{behind.rgb,0.f,0.f,false});
        float3 repair;
        if(weight<=0.f&&vistaEdge(scene,exact,q,ray,raw,g,distant,closest,
              camera[0]/s.projection[0].x,camera[1]/s.projection[1].y,
              s.sampleOffsets[0],s.sampleOffsets[1],repair)){
            // Use the surrounding terrain's transition, including at the
            // near end where the local shading still contributes.
            weight=smoothstep(23.f,55.f,scene.w*length(ray));
            behind.rgb=repair;
            if(weight>=1.f)return uniformWorld(Exposure{repair,0.f,0.f,false});
        }
    }
#if BL_SAMPLES == 2
    // A center-only pass otherwise leaves a thin unlit strip wherever
    // the closest game sample hits a different face. Retain both halves
    // of the coverage. A failed match falls back to the normal pass.
    if(!eclipse&&scene.w<55.f&&g.read(q).w<3.f&&weight<1.f){
        uint4 pair=closest.read(q);
        if(pair.w>=4u){
            float2 size=float2(raw.get_width(),raw.get_height());
            uint tap=pair.w&1u;
            float4 front=float4(float3(pair.rgb)/255.f,scene.w);
            float4 rear=float4(saturate(2.f*scene.rgb-front.rgb),float(as_type<half>(ushort(pair.w>>1))));
            float2 off=float2(s.sampleOffsets[0][tap],-s.sampleOffsets[1][tap])*.5f*size;
            float2 other=float2(s.sampleOffsets[0][1u-tap],-s.sampleOffsets[1][1u-tap])*.5f*size;
            float4 a=0.f,b=0.f;
            // Read the vegetation class from each tap's matching plane.
            // A leaf and the sunlit wall beyond it can share one pixel.
            uint2 firstAt=q,secondAt=q;
            if(any(off!=other)&&ledgeFace(position.xy+off,front,size,raw,g,projected,s,a,firstAt)&&
               (rear.w>500.f||ledgeFace(position.xy+other,rear,size,raw,g,projected,s,b,secondAt))){
                uint firstKind=vistaPlantKind(dye.read(firstAt).a,normalAt(a));
                uint secondKind=rear.w>500.f?0u:vistaPlantKind(dye.read(secondAt).a,normalAt(b));
                Exposure first=shadeHit(position.xy+off,size,front,a,front.w,light,air,reflected,s,choice,fluxMap,slopes,bent,firstKind);
                Exposure second=shadeHit(position.xy+other,size,rear,b,rear.w,light,air,reflected,s,choice,fluxMap,slopes,bent,secondKind);
                float3 rgb=.5f*(exposeTap(front.rgb,first)+exposeTap(rear.rgb,second));
                VistaBlend layer=vistaBlend(position,raw,g,exact,behind,weight,bounce,s.tuning,s.sun,ray,support,chart,s.frame.z,marine);
                return WorldLight{Exposure{rgb,0.f,0.f,false},layer};
            }
        }
    }
#endif
    Exposure lit=eclipse?eclipseGrade(response.read(q),scene.rgb,g.read(q))
                 :shadeWorld(position,raw,g,projected,light,air,reflected,s,choice,fluxMap,slopes,bent,dye);
    VistaBlend lens=vistaBlend(position,raw,g,exact,behind,weight,bounce,s.tuning,s.sun,ray,support,chart,s.frame.z,marine);
    if(eclipse&&lens.veil.a>0.f){
        float3 dir=normalize(ray);
        lens.veil.rgb=mix(lens.veil.rgb*sqrt(transitFill(transitAt(0.f,s.sun.xyz,s.transit))),
            transitDisplay(transitAir(dir,s.sun.xyz,transitAt(0.f,s.sun.xyz,s.transit))),.46f);
    }
    return WorldLight{lit,lens};
}
#define WORLD_LIGHT(eclipse) finishWorld(position,raw,g,projected,light,air,reflected,s,choice,distant,bounce,support,closest,marine,response,chart,eclipse,fluxMap,slopes,bent,dye)
#define RESOLVE_WORLD() applyWorld(base,WORLD_LIGHT(false))
#define ECLIPSE_WORLD() applyWorld(base,WORLD_LIGHT(true))
fragment float4 blEclipse(DIVE_INPUTS HZ_TEXTURES){return ECLIPSE_WORLD();}
#else
#define HZ_TEXTURES
#define RESOLVE_WORLD() float4(exposeTap(base.rgb,shadeWorld(position,raw,g,projected,light,air,reflected,s,choice,fluxMap,slopes,slopes)),base.a)
#endif
inline float4 rainfall(float4 pixel,float4 color,texture2d<float> raw,texture2d<float> g,
                       depth2d<float> projected,constant Scene& s,device const uint* choice){
    if(s.weather.w<=.5f)return color;
    uint2 q=uint2(pixel.xy);
    float2 size=float2(raw.get_width(),raw.get_height());
    float3 ray=cameraRay(pixel.xy/size,s);
    float4 geo=g.read(q);
    float seen=raw.read(q).a;
    float z=linearZ(projected.read(q),s);
    bool water=geo.a>=4.f&&z<=seen*1.004f;
    bool sky=seen>500.f&&geo.a<3.f&&!water;
    if(!sky&&!water&&(geo.a<1.f||geo.a>=3.f||abs(z-seen)>.04f+.005f*seen))return color;
    float open=sky?1.f:smoothstep(.37f,.83f,fract(geo.a)*2.f);
    if(open<=.001f)return color;
    float cone=2.f/(s.projection[1].y*size.y);
    float fall=frontRain(s.weather.xyz,normalize(ray),length(ray)*(water?z:seen),s.frame.z,cone);
    color.rgb+=open*fall*mix(.31f,1.f,s.sun.w)*float3(.159f,.185f,.218f);
    return color;
}
fragment float4 blGrade(float4 position [[position]],float4 base [[color(0)]],
                        texture2d<float> raw [[texture(0)]],texture2d<float> g [[texture(1)]],
                        depth2d<float> projected [[texture(2)]],depth2d<float> light [[texture(3)]],
                        texture2d<float,access::read> air [[texture(4)]],
                        texture2d<float> reflected [[texture(5)]],
                        constant Scene& s [[buffer(0)]],device const uint *choice [[buffer(1)]],
                        texture3d<half> fluxMap [[texture(13)]],texture2d<half> slopes [[texture(14)]] HZ_TEXTURES) {
    return rainfall(position,RESOLVE_WORLD(),raw,g,projected,s,choice);
}
#if BL_DIAGNOSTIC
struct Photo {
    float4 shown [[color(0)]];
    float4 stock [[color(1)]];
    float4 enhanced [[color(2)]];
};
#if BL_VISTA
fragment Photo blEclipsePhoto(DIVE_INPUTS HZ_TEXTURES){
    float4 lit=ECLIPSE_WORLD();
    return Photo{lit,base,lit};
}
fragment Photo blDivePhoto(DIVE_INPUTS){
    float4 lit=DIVE_WORLD();
    return Photo{lit,base,lit};
}
#endif
fragment Photo blPhoto(float4 position [[position]],float4 base [[color(0)]],
                        texture2d<float> raw [[texture(0)]],texture2d<float> g [[texture(1)]],
                        depth2d<float> projected [[texture(2)]],depth2d<float> light [[texture(3)]],
                        texture2d<float,access::read> air [[texture(4)]],
                        texture2d<float> reflected [[texture(5)]],
                        constant Scene& s [[buffer(0)]],device const uint *choice [[buffer(1)]],
                        texture3d<half> fluxMap [[texture(13)]],texture2d<half> slopes [[texture(14)]] HZ_TEXTURES) {
    float4 lit=rainfall(position,RESOLVE_WORLD(),raw,g,projected,s,choice);
    return Photo{lit,base,lit};
}
#endif
#if BL_DIAGNOSTIC
kernel void blInspect(texture2d<float> raw [[texture(0)]],texture2d<float> g [[texture(1)]],
    depth2d<float> projected [[texture(2)]],depth2d<float> light [[texture(3)]],
    texture2d<float,access::write> result [[texture(4)]],constant Scene& s [[buffer(0)]],uint2 q [[thread_position_in_grid]]) {
    float2 uv=(float2(q)+.5f)/float2(raw.get_width(),raw.get_height());
    float4 src=raw.read(q),m=g.read(q);
    float z=linearZ(projected.read(q),s);
    float3 pos=cameraRay(uv,s)*src.a;
    float3 color=src.rgb;
    if(s.tuning.w==1)color=normalAt(m)*.5f+.5f;
    if(s.tuning.w==2)color=float3(visible(pos,normalAt(m),light,s));
    if(s.tuning.w==3)color=src.a>500?float3(0,0,.23f):
        sameSurface(src.a,z,cameraRay(uv,s),normalAt(m),float2(raw.get_width(),raw.get_height()),s)?float3(0,.9f,.2f):float3(1,.02f,.0f);
    if(s.tuning.w==4)color=float3(m.b,fract(m.a)*2.f,float(floor(m.a)==4));
    result.write(float4(color,1),q);
}
#endif
#if BL_DIAGNOSTIC
// Same-command-buffer check. In particular, this does not assume that two
// executions of the client's own shader library produce the same pixels.
#if BL_COMPARE_GRADE
kernel void blCheckGrades(
#if BL_SAMPLES==1
                     texture2d<float,access::read> shown [[texture(0)]],
                     texture2d<float,access::read> prior [[texture(1)]],
#else
                     texture2d_ms<float,access::read> shown [[texture(0)]],
                     texture2d_ms<float,access::read> prior [[texture(1)]],
#endif
                     texture2d<float,access::read> geometry [[texture(2)]],
                     texture2d<float,access::read> raw [[texture(3)]],
                     device atomic_uint* totals [[buffer(0)]],uint2 q [[thread_position_in_grid]]){
    if(any(q>=uint2(shown.get_width(),shown.get_height())))return;
    for(uint i=0;i<BL_SAMPLES;i++){
#if BL_SAMPLES==1
        float4 a=shown.read(q),b=prior.read(q);
#else
        float4 a=shown.read(q,i),b=prior.read(q,i);
#endif
        uint4 change=uint4(round(abs(a-b)*255.f));
        uint d=max(max(change.r,change.g),max(change.b,change.a));
        if(d){
            atomic_fetch_add_explicit(&totals[0],1u,memory_order_relaxed);
            atomic_fetch_max_explicit(&totals[1],d,memory_order_relaxed);
            if(d>1u){
                uint old=atomic_fetch_add_explicit(&totals[2],1u,memory_order_relaxed);
                if(!old){
                    atomic_store_explicit(&totals[3],q.x,memory_order_relaxed);
                    atomic_store_explicit(&totals[4],q.y,memory_order_relaxed);
                    atomic_store_explicit(&totals[5],uint(geometry.read(q).w),memory_order_relaxed);
                    atomic_store_explicit(&totals[6],uint(raw.read(q).w*100.f),memory_order_relaxed);
                    atomic_store_explicit(&totals[7],i,memory_order_relaxed);
                }
            }
        }
    }
}
#endif
// Replay only. Extract the incoming depth plane already held for the
// same-command audit. The final hash is computed by the separate
// fixture executable using a fresh read of the depth attachment.
kernel void blIncomingDepth(device const uint2* before [[buffer(0)]],
                            device uint* incoming [[buffer(1)]],
                            uint i [[thread_position_in_grid]]){
    incoming[i]=before[i].x;
}
kernel void blVerify(
#if BL_SAMPLES == 1
        texture2d<float,access::read> color [[texture(0)]],depth2d<float,access::read> depth [[texture(1)]],
#else
        texture2d_ms<float,access::read> color [[texture(0)]],depth2d_ms<float,access::read> depth [[texture(1)]],
#endif
        device uint2 *before [[buffer(0)]],device atomic_uint *mismatches [[buffer(1)]],
        constant uint &test [[buffer(2)]],uint2 q [[thread_position_in_grid]]) {
    uint w=color.get_width();
    for(uint i=0;i<BL_SAMPLES;i++) {
#if BL_SAMPLES == 1
        float4 c=color.read(q);
        float z=depth.read(q);
#else
        float4 c=color.read(q,i);
        float z=depth.read(q,i);
#endif
        uint addr=(q.y*w+q.x)*BL_SAMPLES+i;
        uint bits=as_type<uint>(z);
        uint rgba=as_type<uint>(uchar4(round(saturate(c)*255.f)));
        if(test==0u)before[addr]=uint2(bits,rgba);
        else {
            uint2 a=before[addr];
            if(a.x!=bits)atomic_fetch_add_explicit(mismatches,1u,memory_order_relaxed);
            if((a.y>>24)!=(rgba>>24))atomic_fetch_add_explicit(mismatches+1,1u,memory_order_relaxed);
            if(((test==2u&&q.x<w/2)||test==3u)&&a.y!=rgba)atomic_fetch_add_explicit(mismatches+2,1u,memory_order_relaxed);
        }
    }
}
#endif
