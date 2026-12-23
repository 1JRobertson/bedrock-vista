#include <metal_stdlib>
using namespace metal;
// A chunk can change its draw type from opaque to cutout while the
// same leaf is still on screen. Identify vertical, biome-tinted leaf
// faces and inset green stems before the render batch can affect their
// light. Codes above the last logarithmic depth (224) belong to the
// private material target. They never replace a game alpha or depth.
constant uint vistaStemTag=232u, vistaLeafTag=233u;
inline uint vistaPlantTag(float3 normal,float3 local,float3 tint,float3 paint,uint surface){
    if(surface<1u||surface>2u)return 0u;
    float3 axis=abs(normal);
    if(max(axis.x,axis.z)<.9999f)return 0u;
    float plane=axis.x>axis.z?local.x:local.z;
    float inset=abs(plane-round(plane));
    if(inset<.012f){
        // A grass block's side carries an untinted dirt texture.
        return tint.g>max(tint.r,tint.b)*1.19f&&tint.g>.12f?vistaLeafTag:0u;
    }
    if(inset>.025f&&paint.g>paint.r*.97f&&paint.g>paint.b*1.35f&&paint.g>.07f)
        return vistaStemTag;
    return 0u;
}
inline uint vistaPlantKind(float tag,float3 n){
    if(abs(n.x)>.65f&&abs(n.z)>.65f&&abs(n.y)<.02f)return 7u;
    uint code=uint(round(tag*255.f));
    if(code==vistaStemTag)return 7u;
    if(code==vistaLeafTag)return 5u;
    return 0u;
}
// The orientation of one triangle on a grass or bamboo card says
// little about how the whole plant collects light. Integrate the two
// sides with the same response in both lighting passes.
inline float vistaPlantSun(uint kind,float3 n,float3 sun){
    return kind==5u?.22f+.62f*abs(dot(n,sun)):.14f+.25f*max(0.f,sun.y);
}
inline float3 vistaShadowNormal(uint kind,float3 n,float3 sun){
    // At the intersection of two thin cards either diagonal can win
    // the depth test. Offset towards the light in both cases.
    return kind==7u||kind==8u?sun:n;
}
// Interpolate only within this face's atlas tile. Use the projected
// pixel width to soften texel boundaries while retaining block corners.
inline float4 blockLevel(texture2d<float> atlas,float2 pixel,float2 size,
                         float2 lo,float2 hi,float width,float mip){
    float stride=exp2(mip);
    float2 x=pixel/stride;
    float2 lower=ceil(lo/stride)+.5f,upper=floor(hi/stride)-.5f;
    float2 center=floor(x)+.5f;
    float radius=clamp(width/stride,.05f,1.f);
    float2 st=center+saturate((x-center)/radius+.5f)-.5f;
    st=clamp(st,lower,upper);
    constexpr sampler smooth(coord::normalized,address::clamp_to_edge,filter::linear,mip_filter::nearest);
    return atlas.sample(smooth,st*(stride/size),level(mip));
}
// Shade mist only where the client has not measured enough terrain.
// Its two moving layers live in map space. Distance increases with the
// eye's height above observed water and the grazing angle of the ray.
// No cloud produces a depth, a material, or a terrain evidence sample.
inline float3 northern(float3 ray,float time);
inline float vistaLattice(int2 p){
    uint v=uint(p.x)*18539363u+uint(p.y)*19349663u+1289677u;
    v=(v^(v>>16))*0x7feb352du;v=(v^(v>>15))*0x846ca68bu;
    return float((v^(v>>16))>>8)*5.96046448e-8f;
}
inline float vistaDrift(float2 p){
    int2 a=int2(floor(p));
    float2 t=fract(p);t=t*t*(3.f-2.f*t);
    return mix(mix(vistaLattice(a),vistaLattice(a+int2(1,0)),t.x),
               mix(vistaLattice(a+int2(0,1)),vistaLattice(a+1),t.x),t.y);
}
inline float2 vistaRotate(float2 q){
    return float2(.8f*q.x-.6f*q.y,.6f*q.x+.8f*q.y);
}
inline float3 vistaBank(float3 dir,float4 chart,float seconds,float height,
                        float4 sun,float amber,texture2d<float> confidence){
    float depression=max(0.f,-dir.y);
    float span=clamp(height+17.f,24.f,274.f);
    float d=span*rsqrt(.0016f+depression*depression);
    float2 wind=float2(.71f,.18f)*seconds;
    float2 p=chart.xy+d*dir.xz+wind;
    float broad=vistaDrift(p*.0037f);
    float2 cell=vistaRotate(p)*.0127f+wind*.0018f;
    float detail=vistaDrift(cell);
    float2 fine=vistaRotate(cell)*2.93f+float2(38.71f,24.18f);
    float lump=detail*.35f+.46f*broad+.19f*vistaDrift(fine);
    float distanceFade=1.f-smoothstep(500.f,1800.f,d);
    lump+=.078f*distanceFade*(vistaDrift(vistaRotate(fine)*2.74f)-.5f);
    float light=vistaDrift(cell+sun.xz*.42f);
    float edge=saturate(.50f+(lump-.51f)*1.82f+(detail-light)*.76f);
    float optical=smoothstep(.285f,.71f,lump);
    float align=saturate(dot(dir,sun.xyz));
    float day=sun.w;
    float down=smoothstep(.018f,.53f,depression);
    float3 blue=mix(float3(.65f,.792f,.937f),float3(.455f,.602f,.789f),down);
    float3 gold=mix(float3(.928f,.693f,.573f),float3(.493f,.414f,.544f),down);
    float3 sky=mix(blue,gold,amber)+amber*float3(.111f,.056f,.025f)*pow(align,5.f);
    float3 shade=mix(float3(.484f,.608f,.759f),float3(.406f,.377f,.526f),amber);
    float3 ice=mix(float3(.922f,.949f,.988f),float3(1.f,.772f,.568f),amber);
    float3 glow=mix(shade,ice,edge);
    float3 dayFog=mix(sky,glow,.41f+.48f*optical);
    float3 nightFog=mix(float3(.051f,.084f,.144f),float3(.142f,.232f,.303f),edge);
    float3 horizon=mix(float3(.068f,.116f,.178f),sky,day);
    float contrast=smoothstep(.032f,.279f,depression)*distanceFade;
    float3 haze=mix(horizon,mix(nightFog,dayFog,day),contrast);
    // Broad water color carries into coastal haze. Filter coverage
    // and water separately to avoid treating missing land as ocean.
    // Only the color of the fog changes. Unknown pixels still have
    // zero range and no reflected object, wave or depth.
    constexpr sampler blur(coord::normalized,filter::linear,mip_filter::linear,address::clamp_to_edge);
    float2 sample=(chart.xy+dir.xz*min(d,510.f))*chart.zw;
    float2 wet=confidence.sample(blur,sample,level(4.45f)).gb;
    float coast=smoothstep(.19f,.84f,wet.x/max(.01f,wet.y))*smoothstep(.006f,.14f,wet.y);
    float fresnel=pow(saturate(1.f-depression),4.5f);
    float3 noon=mix(float3(.116f,.488f,.56f),float3(.427f,.658f,.81f),fresnel);
    float3 warm=mix(float3(.144f,.286f,.335f),float3(.79f,.598f,.523f),fresnel);
    float3 night=float3(.019f,.064f,.102f);
    if(day<.99f){
        // Integrate the broad illumination of a coastal layer. Sky
        // light continues across the whole bank. Geometry, wave detail
        // and silhouettes stop exactly where the last sounding ends.
        float3 up=reflect(dir,float3(0,1,0));
        float3 edge=float3(.007f,.020f,.06f)+float3(.025f,.038f,.062f)*
                    ((1.f-depression)*(1.f-depression));
        float3 skyEnergy=edge+.68f*northern(up,seconds);
        float3 blueWater=float3(.0007f,.0062f,.0214f);
        float3 x=2.08f*mix(blueWater,skyEnergy,.0204f+.9796f*pow(1.f-depression,5.f));
        night=sqrt(saturate(x*(1.75f*x+.077f)/(x*(1.69f*x+.56f)+.193f)));
    }
    float3 marine=mix(night,mix(noon,warm,amber),day);
    float glare=pow(saturate(dot(reflect(dir,float3(0,1,0)),sun.xyz)),48.f);
    marine+=day*glare*mix(float3(.33f,.37f,.4f),float3(.53f,.412f,.239f),amber);
    // The cone subtended by a narrow channel can become smaller
    // than one screen pixel. Gather the broad color of the observed
    // coast before applying any finer local variation.
    float2 bay=confidence.sample(blur,sample,level(5.7f)).gb;
    float blueSupport=smoothstep(.22f,.77f,bay.x/max(.005f,bay.y))*smoothstep(.004f,.067f,bay.y);
    float veil=mix(.97f-.148f*optical,.92f-.25f*optical,day);
    coast=max(coast,blueSupport*.92f);
    return mix(haze,marine,veil*coast);
}
#define HZ_MARINE 1
// Extend only the slow change in water illumination into the fog.
// Each level stores an integral of (color * support, support).
// Dividing after filtering avoids halos at the last surveyed pixel.
// A broad estimate handles the open bank. Fine ones take over only
// with enough support of their own. Neither range nor trust is changed.
inline float3 vistaVeil(float3 fog,float2 uv,float3 dir,float4 sun,texture2d<float> marine){
    if(marine.get_width()<=2||dir.y>=-.025f||sun.w<=0.f)return fog;
    constexpr sampler s(coord::normalized,filter::linear,mip_filter::linear,address::clamp_to_edge);
    float3 estimate=fog;
    float footprint=log2(max(8.f,float(marine.get_height()))*(1.f/16.f));
    // Limit angular blur vertically. Radiance changes much faster
    // with elevation than azimuth close to the horizon.
    for(int i=1;i>=0;i--){
        float lod=footprint+1.12f*i;
        float2 radius=float2(exp2(lod)*.69f/float(marine.get_width()),0.f);
        float4 m=marine.sample(s,uv,level(lod))*.5f+
                 (marine.sample(s,uv-radius,level(lod))+marine.sample(s,uv+radius,level(lod)))*.25f;
        float confidence=smoothstep(.009f,.34f,m.a);
        estimate=mix(estimate,m.rgb/max(m.a,.009f),confidence);
    }
    // A sun glint is directional. Keep the analytic glint instead
    // of sliding its centroid with the last measured wave.
    float alignment=saturate(dot(reflect(dir,float3(0,1,0)),sun.xyz));
    float gain=1.f-smoothstep(.907f,.986f,alignment);
    float blend=smoothstep(.025f,.155f,-dir.y)*smoothstep(0.f,.55f,sun.w);
    return mix(fog,estimate,.94f*blend*gain);
}
inline float3 vistaPlane(float2 face){
    float3 n=float3(face,1.f-abs(face.x)-abs(face.y));
    if(n.z<0.f)n.xy=(1.f-abs(n.yx))*select(float2(-1),float2(1),n.xy>=0.f);
    return n;
}
// A center depth and the nearest covered multisample can differ by
// several blocks on the same grazing plane. If z hits a plane at ray r,
// the depth for a sample at r+d is z*dot(n,r)/dot(n,r+d). Compare the
// true nearest tap against the game value. This is a correspondence
// test for a submitted face, never an expansion of the depth interval.
inline float vistaCenterDepth(float seen,float z,float4 face,float3 r,
                              float3 right,float3 up,float4 sx,float4 sy){
    if(seen<22.f||seen>192.f||face.w<1.f||face.w>=3.f||
       z<=seen+.003f*seen||z>seen*1.067f)return seen;
    float3 n=vistaPlane(face.xy);
    float denom=dot(n,r);
    if(abs(denom)<.002f)return seen;
    float4 delta=(dot(n,right)*sx+dot(n,up)*sy)/denom;
    float nearest=max(max(delta.x,delta.y),max(delta.z,delta.w));
    // Account for the half-precision resolved distance and D32
    // quantization. Unrelated occluders retain their original depth.
    if(nearest>.003f && abs(seen*(1.f+nearest)-z)<.0025f+.0012f*z)return z;
    return seen;
}
// This exact function also runs in the optional proof counter. Count
// only world samples that pass the actual occlusion and map-edge tests.
inline float vistaWeight(float4 behind,float seen,float surface,float exactDepth,float3 ray,
                         texture2d<float> confidence,float4 chart,texture2d<float> terrain,uint2 q) {
    float rayLength=length(ray);
    bool accepted=surface>0.f && abs(seen-exactDepth)<.014f+.003f*seen;
    constexpr sampler smooth(coord::normalized,filter::linear,address::clamp_to_edge);
    float z=abs(behind.w);
    bool lake=behind.w<0.f;
    bool surveyed=lake&&behind.r<0.f&&confidence.get_width()<=1;
    if(z<=1.f&&!surveyed)return 0.f;
    bool sky=seen>500.f;
    // Waterfall sides are translucent but have no horizontal mirror.
    // A negative green channel is emitted only for a current liquid
    // triangle. Keep native detail close up and finish before game fog.
    if(surface>=3.f&&surface<4.f&&lake&&behind.g<0.f&&
       exactDepth<=seen*1.004f+.012f&&abs(z-exactDepth)<.014f+.003f*exactDepth)
        return smoothstep(34.f,61.f,exactDepth*rayLength);
    // The depth buffer generally contains the lake bottom, not its
    // transparent upper face. Use the latter only when it is in front.
    bool water=surface>=4.f && exactDepth<=seen*1.004f+.012f;
    if(surface>=3.f&&!water)return 0.f;
    if(water && (!lake||abs(z-exactDepth)>.12f+.012f*exactDepth))return 0.f;
    // Preserve real occluders and the foreground in a cave. Open
    // water already contains the near mirror and refracted receiver.
    if(surveyed&&water)return max(smoothstep(.06f,.73f,fract(surface)*2.f),
                                   smoothstep(24.f,49.f,exactDepth*rayLength));
    if(!sky&&!water&&!accepted){
        // A coverage mismatch in a distant cutout exposes the already
        // fogged colour of the pixel below. Allow the matching layer
        // through, but keep independent foreground meshes in front.
        if(seen*rayLength<44.f||seen+.14f+.012f*seen<min(exactDepth,z))return 0.f;
    }
    float dist=(sky&&!water?z:water?exactDepth:seen)*rayLength;
    // A leaf or stem can change render batches around 40 blocks. Finish
    // its lighting blend before that happens. Require a confirmed
    // live depth so a cutout can never promote a background sample.
    bool plant=!lake&&behind.r<0.f&&confidence.get_width()<=1&&accepted&&
               abs(z-seen)<.014f+.003f*seen;
    float weight=smoothstep(lake?24.f:23.f,lake?49.f:plant?40.f:55.f,dist);
    if(!sky&&!water&&z>seen+max(3.f,.08f*seen)&&surface<1.99f)return 0.f;
    // Sparse support smooths the artificial limit of a remembered
    // landscape. Directly matched game geometry has independent depth,
    // as do the individual remote faces tagged in vistaDistant.
    // A transparent surface matches its own reconstructed depth.
    // Comparing to the lake bottom mislabels the entire body as fog.
    bool live=water||(!sky&&accepted&&abs(z-seen)<.014f+.003f*seen);
    if(confidence.get_width()>1&&behind.r>=0.f) {
        float2 st=(chart.xy+z*ray.xz)*chart.zw;
        float trust=confidence.sample(smooth,st,level(0)).r;
        // A ray through an overhang can hit real geometry deeper
        // than the wall on both sides. If the farther page happens to
        // end there, fading that hit independently lets sky shine
        // through the rock. Keep the supporting wall's coverage when
        // both sides are present and agree. Do not extend silhouettes.
        if(sky&&!lake&&trust<.97f&&dist<480.f){
            int2 maximum=int2(terrain.get_width(),terrain.get_height())-1;
            int spacing=clamp(int(round(float(maximum.y)*1.55f/z)),3,28);
            for(int i=0;i<4;i++){
                int r=i<2?spacing:max(2,spacing/2);
                int2 step=(i&1)?int2(0,r):int2(r,0);
                int2 left=int2(q)-step,right=int2(q)+step;
                if(any(left<0)||any(right>maximum))continue;
                float a=terrain.read(uint2(left)).w,b=terrain.read(uint2(right)).w;
                float edge=max(a,b);
                if(min(a,b)<1.f||edge>=z||z-edge>22.f||abs(a-b)>5.f)continue;
                float2 support=(chart.xy+edge*ray.xz)*chart.zw;
                trust=max(trust,confidence.sample(smooth,support,level(0)).r);
            }
        }
        float transition=smoothstep(46.f,106.f,dist);
        if(live){
            // Preserve measured high walls. Low terrain at the last
            // visible row needs the same transition as its continuation.
            transition=smoothstep(78.f,126.f,dist)*(lake?1.f:smoothstep(.037f,.34f,-ray.y/rayLength));
        }
        if(trust>0.f&&trust<1.f){
            float n=vistaDrift((chart.xy+ray.xz*z)*.018f);
            trust=smoothstep(.03f,.971f,trust+.28f*(n-.5f));
        }
        // The live game still owns the foreground. Outside its range,
        // a fragment needs contiguous observations to replace the sky.
        weight*=sky?trust:mix(1.f,trust,transition);
    }
    return weight;
}
// Bedrock resolves the frontmost depth across all MSAA samples. At a
// leaf edge the single center sample can instead see distant sky. In
// heavy fog the difference shows up as a line of sky-colored sparks.
// Recover a foreground color only when a neighbor has the same game
// depth and fogged color, agrees with its own reconstructed surface and
// has a measured solid or cutout. A nearer independent mesh still wins.
inline bool vistaEdge(float4 scene,float exact,uint2 pixel,float3 ray,
                      texture2d<float> raw,texture2d<float> g,texture2d<float> terrain,
                      texture2d<uint> closest,float3 right,float3 up,float4 sx,float4 sy,
                      thread float3& replacement){
    float seen=scene.w;
    if(seen<25.f||seen>176.f||seen+.14f+.012f*seen>=exact)return false;
    // Mixed coverage at dusk can be warm or nearly neutral. Require the
    // nearest game sample to agree on both the plane and its unlit color
    // before borrowing a foreground value outside the old blue fog band.
    bool fog=seen>=54.f&&scene.b>=.47f&&scene.g-scene.r>=.022f&&scene.b-scene.g>=.023f;
    if(g.read(pixel).w>=3.f)return false;
    float tolerance=clamp(.28f+seen*1.45f*length(ray)/float(raw.get_height())*4.f,.53f,1.65f);
    float3 sum=0.f;
    float total=0.f;
    int2 limit=int2(raw.get_width(),raw.get_height());
    uint4 sample=closest.read(pixel);
    uint tap=sample.w&3u;
    float3 at=ray+sx[tap]*right+sy[tap]*up;
    float3 corrected=0.f;
    float support=0.f;
    // A partly fogged nearest leaf can still have more green than
    // blue. Only accept this wider color range with independent depth
    // evidence from two neighbors on the same plane.
    float3 closestRGB=float3(sample.rgb)/255.f;
    bool haze=seen>=54.f&&closestRGB.b>.47f&&closestRGB.b>closestRGB.r+.045f&&
              closestRGB.g>closestRGB.r+.025f&&closestRGB.b>closestRGB.g-.065f;
    float3 fallback=0.f,direction=0.f;
    uint witnesses=0u;
    for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
        if(!dx&&!dy)continue;
        int2 cell=int2(pixel)+int2(dx,dy);
        if(any(cell<0)||any(cell>=limit))continue;
        uint2 q=uint2(cell);
        float4 peer=raw.read(q);
        if(peer.w<(fog?35.f:21.f)||peer.w>236.f)continue;
        float4 color=terrain.read(q);
        float4 face=g.read(q);
        if(color.w<=1.f||face.w<1.f||face.w>=3.f)continue;
        float delta=abs(seen-peer.w);
        float3 incident=ray+right*(2.f*dx/float(limit.x))-up*(2.f*dy/float(limit.y));
        float center=vistaCenterDepth(peer.w,color.w,face,incident,right,up,sx,sy);
        if(abs(color.w-center)>.014f+.003f*peer.w)continue;
        // At an MSAA silhouette the resolved color contains both sky
        // and a solid fragment. Test the actual nearest tap on the
        // neighboring plane, with its own color before resolve. The
        // plane may be steep enough for adjacent pixels to be many
        // blocks apart. A merely similar color is insufficient.
        float3 n=vistaPlane(face.xy);
        float slope=dot(n,at);
        if(abs(slope)>.002f&&delta<.17f*seen){
            float z=color.w*dot(n,incident)/slope;
            float error=abs(z-seen);
            if(error<.003f+.00148f*seen){
                float3 gap=abs(float3(sample.rgb)-float3(closest.read(q).rgb))*(1.f/255.f);
                float difference=max(gap.x,max(gap.y,gap.z));
                if(difference<(fog?.17f:.095f)&&(fog||error<.006f+.00091f*seen)){
                    float w=(dx&&dy?.69f:1.f)/(1.f+92.f*difference*difference+168.f*error*error);
                    corrected+=abs(color.rgb)*w;support+=w;
                }else if(haze&&difference<.27f&&error<.003f+.0012f*seen&&
                         (!witnesses||all(abs(n-direction)<.008f))){
                    fallback+=abs(color.rgb);
                    direction=n;
                    witnesses++;
                }
            }
        }
        if(!fog||delta>tolerance||abs(color.w-peer.w)>.014f+.003f*peer.w)continue;
        float3 change=abs(scene.rgb-peer.rgb);
        float error=max(change.r,max(change.g,change.b));
        if(error>.169f)continue;
        float w=(dx&&dy?.72f:1.f)/(1.f+3.f*delta*delta+79.f*error*error);
        sum+=abs(color.rgb)*w;total+=w;
    }
    if(support>0.f){
        replacement=corrected/support;
        return true;
    }
    if(total>0.f){
        replacement=sum/total;
        return true;
    }
    if(witnesses<2u)return false;
    replacement=fallback/float(witnesses);
    return true;
}
// Check the actual tap positions on neighboring planes. Center-only
// shading otherwise jumps between 100% front and 100% back at a ledge.
// Use the unfogged terrain color only for proven solid/cutout geometry.
inline bool vistaPair(uint2 q,float4 scene,uint4 pair,float rear,float3 ray,
                      texture2d<float> raw,texture2d<float> g,texture2d<float> terrain,
                      texture2d<uint> closest,float3 right,float3 up,float4 sx,float4 sy,
                      thread float3& result){
    float2 size=float2(raw.get_width(),raw.get_height());
    uint tap=pair.w&1u;
    float3 first=float3(pair.rgb)/255.f;
    float3 sum=0.f;
    // A rear sky tap has no plane. Return the independently proven
    // front in that case. The caller must verify the other half.
    uint taps=rear>=500.f?1u:2u;
    for(uint t=0;t<taps;t++){
        uint slot=tap^t;
        float3 at=ray+sx[slot]*right+sy[slot]*up;
        float depth=t?rear:scene.w;
        float3 rgb=t?saturate(2.f*scene.rgb-first):first;
        float best=1.e5f;
        float3 shade=0.f;
        for(int i=0;i<9;i++){
            int2 offset=i==0?int2(0):int2((i<=4?i-1:i)%3,(i<=4?i-1:i)/3)-1;
            int2 cell=int2(q)+offset;
            if(any(cell<0)||any(cell>=int2(size)))continue;
            uint2 k=uint2(cell);
            float4 face=g.read(k);
            if(face.w<1.f||face.w>=3.f)continue;
            float4 paint=terrain.read(k);
            if(paint.w<=1.f)continue;
            float3 n=vistaPlane(face.xy);
            float3 center=ray+right*(2.f*offset.x/size.x)-up*(2.f*offset.y/size.y);
            float slope=dot(at,n);
            if(abs(slope)<.002f)continue;
            float error=abs(paint.w*dot(center,n)/slope-depth);
            if(error>(t?.0024f:.00145f)*depth+.003f)continue;
            if(!i){best=0.f;shade=abs(paint.rgb);break;}
            float seen=raw.read(k).w;
            float aligned=vistaCenterDepth(seen,paint.w,face,center,right,up,sx,sy);
            if(abs(aligned-paint.w)>.014f+.003f*seen)continue;
            float3 gap=abs(float3(closest.read(k).rgb)/255.f-rgb);
            float difference=max(gap.r,max(gap.g,gap.b));
            if(difference>.125f)continue;
            float score=error+difference+.025f*float(abs(offset.x)+abs(offset.y));
            if(score<best){best=score;shade=abs(paint.rgb);}
        }
        if(best>1.f)return false;
        sum+=shade;
    }
    result=sum/float(taps);
    return true;
}
// The single-sample world has no partial coverage at voxel silhouettes.
// Use a narrow tent across a step only. A smooth depth ramp (even on
// grazing ground) and an isolated texture change have no support.
inline float3 vistaStepColor(uint2 q,float4 center,float range,float pixelWidth,
                             texture2d<float> terrain,texture2d<float> raw,
                             texture2d<float> geometry){
    float strength=smoothstep(39.f,78.f,range);
    int2 size=int2(terrain.get_width(),terrain.get_height());
    if(strength==0.f||any(q==0u)||any(int2(q)+1>=size))return center.rgb;
    float3 delta=0.f;
    float mass=0.f;
    for(int i=0;i<2;i++){
        int2 axis=i?int2(0,1):int2(1,0);
        uint2 p=uint2(int2(q)-axis),r=uint2(int2(q)+axis);
        float4 a=terrain.read(p),b=terrain.read(r);
        // Never pull in clear pixels, water or a projected foreground
        // object. Do not let one missing tap veto the other direction.
        float slope=abs(a.w+b.w-2.f*center.w);
        float bend=smoothstep(.14f,1.05f,slope/max(.025f,pixelWidth));
        if(bend==0.f)continue;
        for(uint j=0;j<2u;j++){
            float4 hit=j?b:a;
            if(hit.w<=1.f||hit.g<0.f)continue;
            // A canopy against a bright hillside is an occlusion edge,
            // not a step in one staircase. At that edge a tent mixes a
            // bright outline into the tree. Keep a two-block change at
            // full strength and roll off to zero across unrelated layers.
            float gap=abs(hit.w-center.w);
            float nearby=1.f-smoothstep(2.25f,4.5f,gap);
            if(nearby<=0.f)continue;
            float3 diff=abs(hit.rgb)-center.rgb;
            float contrast=dot(abs(diff),float3(.26f,.64f,.10f));
            float w=nearby*bend*smoothstep(.038f,.135f,contrast);
            if(w==0.f)continue;
            uint2 at=j?r:p;
            float surface=geometry.read(at).w,front=raw.read(at).w;
            if(surface>=3.f||(front<500.f&&(surface<1.f||abs(front-hit.w)>.014f+.003f*front)))continue;
            mass+=w;
            delta+=diff*w;
        }
    }
    return center.rgb+delta*(strength*min(.245f,.58f/max(mass,.01f)));
}
// The rear tap can see beyond the edge of a tree or ridge. An empty
// game depth there may mean either sky or a much farther measured hill.
// Require an exposed background in the direction of the rear tap. A
// transparent surface, different stock color or ambiguous gap gives no
// permission to borrow a neighbor. w<0 means independently verified sky.
inline float4 vistaBackground(uint2 q,int2 delta,float front,float3 rawSky,
                              texture2d<float> raw,texture2d<float> g,texture2d<float> terrain){
    int2 size=int2(raw.get_width(),raw.get_height());
    float4 behind=terrain.read(q);
    for(int i=0;i<3;i++){
        int2 step=i==0?delta:i==1?int2(delta.x,0):int2(0,delta.y);
        int2 p=int2(q)+step;
        if(all(step==0)||any(p<0)||any(p>=size))continue;
        uint2 k=uint2(p);
        float4 peer=raw.read(k);
        if(peer.w<500.f||g.read(k).w>=1.f||any(abs(peer.rgb-rawSky)>.09f))continue;
        float4 field=terrain.read(k);
        if(field.w<0.f||field.r<0.f)return 0.f;
        if(g.read(q).w<1.f&&behind.w>front*1.015f+.1f&&behind.r>=0.f)return behind;
        if(field.w==0.f)return float4(rawSky,-1.f);
        if(field.w>front*1.015f+.1f)return field;
    }
    return 0.f;
}
// This is the final RGB operation in the game world pass. The game keeps
// ownership of depth, alpha, foreground occluders and the comparison half.
struct VistaBlend {float3 gain;float4 veil;float4 terrain;};
inline float4 vistaMix(float4 color,VistaBlend blend){
    color.rgb*=blend.gain;
    color.rgb=mix(color.rgb,blend.veil.rgb,blend.veil.a);
    if(blend.terrain.a>0.f)color.rgb=saturate(mix(color.rgb,blend.terrain.rgb,blend.terrain.a));
    return color;
}
// Filter indirect illumination, never the displayed block color. Test
// each ray before mixing: averaging two depths first can put the light
// of a different face on this one, or drop a valid sample altogether.
inline float3 solidBounce(uint2 q,float4 face,float z,texture2d<float> g,texture2d<float> indirect){
    int2 size=int2(indirect.get_width(),indirect.get_height());
    if(size.x<=1)return 1.f;
    int2 limit=int2(g.get_width(),g.get_height())-1;
    float3 sum=0.f;
    float total=0.f;
    for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
        int2 at=int2(q/2u)+int2(x,y);
        if(any(at<0)||any(at>=size))continue;
        int2 cell=min(at*2+1,limit);
        float2 d=float2(cell-int2(q))*.5f;
        float2 tent=max(0.f,1.5f-abs(d));
        if(tent.x*tent.y<=0.f)continue;
        float4 hit=indirect.read(uint2(at));
        float error=abs(hit.w-z)/(.035f+.009f*z);
        if(hit.w<=.08f||error>=1.f)continue;
        float4 neighbor=g.read(uint2(cell));
        if(neighbor.w<1.f||neighbor.w>=2.f||any(abs(neighbor.xy-face.xy)>.01f))continue;
        float w=tent.x*tent.y*(1.f-smoothstep(.25f,1.f,error));
        sum+=w*clamp(.821f+.31f*hit.rgb,.8f,1.37f);
        total+=w;
    }
    return mix(float3(1.f),sum/max(.001f,total),smoothstep(.12f,1.75f,total));
}
inline VistaBlend vistaBlend(float4 pixel,texture2d<float> raw,
                             texture2d<float> g,float exactDepth,
                             float4 behind,float weight,texture2d<float> indirect,
                             float4 tuning,float4 sun,float3 ray,texture2d<float> confidence,float4 chart,float seconds,
                             texture2d<float> marine) {
    float split=tuning.z,daylight=sun.w;
    float rayLength=length(ray);
    float2 uv=pixel.xy/float2(raw.get_width(),raw.get_height());
    VistaBlend layer={float3(1),float4(0),float4(0)};
    if(uv.x<split)return layer;
    layer.terrain=float4(behind.rgb,weight);
    uint2 q=uint2(pixel.xy);
    float seen=raw.read(q).a;
    float surface=g.read(q).a;
    bool accepted=surface>0.f && abs(seen-exactDepth)<.014f+.003f*seen;
    constexpr sampler smooth(coord::normalized,filter::linear,address::clamp_to_edge);
    if(accepted&&surface<3.f&&seen*rayLength<57.f&&daylight>0.f){
        float amount=(1.f-smoothstep(35.f,57.f,seen*rayLength))*daylight;
        if(surface>=1.f&&surface<2.f){
            layer.gain=mix(float3(1.f),solidBounce(q,g.read(q),seen,g,indirect),amount);
        }else{
            float4 hit=indirect.sample(smooth,uv);
            if(hit.w>.08f&&abs(hit.w-seen)<.23f+.025f*seen)
                layer.gain=mix(float3(1.f),clamp(.821f+.31f*hit.rgb,.8f,1.37f),amount);
        }
    }
    if(confidence.get_width()>1 && weight<1.f) {
        // Below the horizon, soften the edge of the finite live view.
        // Only surfaces in the fog band are eligible. At full support
        // the measured colour remains untouched.
        float3 dir=ray/rayLength;
        bool water=surface>=4.f&&exactDepth<=seen*1.004f+.012f;
        bool sky=seen>500.f&&!water;
        float z=water?exactDepth:seen;
        if(dir.y<.021f && (sky||((water||accepted)&&z*rayLength>68.f))){
            float3 air=vistaBank(dir,chart,seconds,tuning.w,sun,tuning.y,confidence);
            air=vistaVeil(air,uv,dir,sun,marine);
            float amount=smoothstep(-.007f,.034f,-dir.y);
            bool lake=water&&behind.w<0.f&&abs(-behind.w-exactDepth)<=.12f+.012f*exactDepth;
            if(lake){
                // Far water is fully shaded before map-edge fading.
                // Fade that color directly to marine haze. Retaining a
                // fraction of the client's fogged lake bottom here draws
                // the hard line where its underwater terrain stops.
                amount=smoothstep(68.f,78.f,z*rayLength);
            }else if(!sky){
                float2 st=(chart.xy+z*ray.xz)*chart.zw;
                float trust=confidence.sample(smooth,st,level(0)).r;
                amount*=smoothstep(68.f,119.f,z*rayLength)*(1.f-trust);
            }
            layer.veil=float4(air,amount);
        }
    }
    return layer;
}
