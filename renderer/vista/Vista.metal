// The only input geometry is the game's declared, indexed terrain batch.
// Convert it on the GPU before its buffers are recycled. Diffuse rays
// use a single pigment. Close replay also uses the optical response below.
struct Record {packed_float3 position;uint pigment;};
struct Submission {float4 origin;uint4 bounds;uint4 format;};
inline uint readIndex(device const uchar* indices,Submission b,uint i){
    device const uchar* start=indices+b.format.y;
    return b.format.z==2?uint(((device const ushort*)start)[i]):((device const uint*)start)[i];
}
inline float3 vbPosition(device const uchar* v){
    device const half* h=(device const half*)v;
    return float3(h[0],h[1],h[2]);
}
inline float2 vbUV(device const uchar* v){
    device const ushort* uv=(device const ushort*)(v+12);
    return float2(uv[0]&32767,uv[1]&32767)/32768.f;
}
inline float4 tintAt(device const uchar* v){return float4(*(device const packed_uchar4*)(v+8))*(1.f/255.f);}
// The water plane can be outside the entire screen. Only inspect
// submitted sections that cross the vertical line through the eye.
// Depth through a solid ceiling is explicitly rejected.
kernel void vistaColumn(device const uchar* vb [[buffer(0)]],device const uchar* ib [[buffer(1)]],
                        device atomic_uint* table [[buffer(2)]],constant Submission& b [[buffer(3)]],
                        uint t [[thread_position_in_grid]]){
    if(t>=b.bounds.y/3u)return;
    uint3 i=uint3(readIndex(ib,b,3*t),readIndex(ib,b,3*t+1),readIndex(ib,b,3*t+2));
    if(any(i>=b.bounds.x))return;
    device const uchar* src=vb+b.format.x;
    device const uchar* u=src+20*i.x;
    device const uchar* v=src+20*i.y;
    device const uchar* w=src+20*i.z;
    float3 a=vbPosition(u),c=vbPosition(v),d=vbPosition(w);
    if(!all(isfinite(a+c+d))||any(abs(a)>32.f)||any(abs(c)>32.f)||any(abs(d)>32.f))return;
    float3 e=b.origin.xyz;
    float h=overhead(e+a,e+c,e+d);
    if(h<=.008f||h>=28.f)return;
    bool water=b.bounds.w==3u&&flatWater(float3(a.y,c.y,d.y),(tintAt(u)+tintAt(v)+tintAt(w))/3.f);
    atomic_fetch_min_explicit(table+(water?12u:13u),uint(round(h*4096.f)),memory_order_relaxed);
}
inline uint compactWaterUV(device const uchar* v){
    device const ushort* p=(device const ushort*)(v+12);
    return uint(p[0]&32767u)|(uint(p[1]&32767u)<<16);
}
inline uint4 recordBits(Record r){return uint4(as_type<uint3>(float3(r.position)),r.pigment);}
inline bool differentTriangle(device const Record* prior,Record a,Record b,Record c){
    return any(recordBits(prior[0])!=recordBits(a))||any(recordBits(prior[1])!=recordBits(b))||
           any(recordBits(prior[2])!=recordBits(c));
}
inline void decodeTriangle(device const uchar* vb,device const uchar* ib,device Record* output,Submission b,
                           device uchar* lamps,device Record* ordered,device uint4* optical,
                           texture2d<float> atlas,uint t,device atomic_uint* audit){
    if(t>=b.bounds.y/3)return;
    uint3 i=uint3(readIndex(ib,b,3*t),readIndex(ib,b,3*t+1),readIndex(ib,b,3*t+2));
    bool bad=any(i>=b.bounds.x);
    i=min(i,b.bounds.x-1u);
    device const uchar* src=vb+b.format.x;
    device const uchar* u=src+20*i.x;
    device const uchar* v=src+20*i.y;
    device const uchar* w=src+20*i.z;
    float3 a=vbPosition(u),c=vbPosition(v),d=vbPosition(w);
    bad=bad||!all(isfinite(a+c+d))||any(abs(a)>32.f)||any(abs(c)>32.f)||any(abs(d)>32.f);
    float2 uv=(vbUV(u)+vbUV(v)+vbUV(w))/3.f;
    constexpr sampler s(coord::normalized,address::clamp_to_edge,filter::linear);
    float4 tint=(tintAt(u)+tintAt(v)+tintAt(w))/3.f;
    float4 texel=atlas.sample(s,uv,level(0));
    uint kind=b.bounds.w;
    if(kind==2u&&texel.a<.45f){
        float2 a=min(vbUV(u),min(vbUV(v),vbUV(w)));
        float2 d=max(vbUV(u),max(vbUV(v),vbUV(w)))-a;
        float4 center=atlas.sample(s,a+d*.5f,level(2));
        texel.rgb=mix(float3(.412f),center.rgb,saturate(center.a*2.f));
    }
    float3 pigment=texel.rgb*tint.rgb;
    if(kind==3 && tint.w>.30f && tint.w<.94f && tint.b>tint.r+.07f && tint.b>tint.g*.84f)kind=4;
    uint3 q=uint3(round(saturate(pigment)*255));
    uint packed=bad?0:(kind<<24)|(q.r<<16)|(q.g<<8)|q.b;
    uint index=b.bounds.z+3*t;
    bool check=audit!=nullptr;
    bool discrepancy=false;
    if(b.format.w&(1u<<16)){
        // The terrain light byte packs block light above skylight, as in lightCoord.
        // Do not use skylight, texture brightness or tint as an emitter.
        uint light=uint(u[18]>>4)+uint(v[18]>>4)+uint(w[18]>>4);
        uchar value=kind==1&&!bad?uchar((light+1u)/3u):uchar(0);
        if(check)discrepancy=lamps[index/3]!=value;
        else lamps[index/3]=value;
    }
    Record u0={packed_float3(bad?float3(0):b.origin.xyz+a),packed};
    Record u1={packed_float3(bad?float3(0):b.origin.xyz+c),packed};
    Record u2={packed_float3(bad?float3(0):b.origin.xyz+d),packed};
    if(check)discrepancy|=differentTriangle(output+index,u0,u1,u2);
    else {output[index]=u0;output[index+1]=u1;output[index+2]=u2;}
    uint slot=(b.format.w&(1u<<17))?uint(b.origin.w)+3u*t:index;
    if(b.format.w&(1u<<18)){
        uint3 color=uint3(round(saturate(tint.rgb)*255.f));
        uint sky=((u[18]&15u)+(v[18]&15u)+(w[18]&15u)+1u)/3u;
        uint lamp=((u[18]>>4)+(v[18]>>4)+(w[18]>>4)+1u)/3u;
        uint tag=(lamp<<28)|(sky<<24)|(color.x<<16)|(color.y<<8)|color.z;
        uint4 material=uint4(compactWaterUV(u),compactWaterUV(v),compactWaterUV(w),tag);
        if(check)discrepancy|=any(optical[slot/3u]!=material);
        else optical[slot/3u]=material;
    }
    if(b.format.w&(1u<<17)){
        if(check)discrepancy|=differentTriangle(ordered+slot,u0,u1,u2);
        else {ordered[slot]=u0;ordered[slot+1]=u1;ordered[slot+2]=u2;}
    }
    if(check){
        uint total=simd_sum(1u),errors=simd_sum(uint(discrepancy));
        if(simd_is_first()){
            atomic_fetch_add_explicit(audit,total,memory_order_relaxed);
            if(errors)atomic_fetch_add_explicit(audit+1,errors,memory_order_relaxed);
        }
    }
}
kernel void vistaTriangles(device const uchar* vb [[buffer(0)]],device const uchar* ib [[buffer(1)]],
                           device Record* output [[buffer(2)]],constant Submission& b [[buffer(3)]],
                           device uchar* lamps [[buffer(4)]],
                           device Record* ordered [[buffer(5)]],
                           device uint4* optical [[buffer(6)]],
                           texture2d<float> atlas [[texture(0)]],uint t [[thread_position_in_grid]]){
    decodeTriangle(vb,ib,output,b,lamps,ordered,optical,atlas,t,nullptr);
}

// Each threadgroup names one range in a single declared draw. Addresses
// and constants belong to this command only. The draw, sorted ray tree,
// lighting and optical streams retain their original destinations.
struct SceneBatch {device const uchar* vb;device const uchar* ib;Submission draw;};
kernel void vistaBatches(device const SceneBatch* batches [[buffer(0)]],
                         device const uint2* jobs [[buffer(1)]],
                         device Record* output [[buffer(2)]],device atomic_uint* audit [[buffer(3)]],
                         device uchar* lamps [[buffer(4)]],device Record* ordered [[buffer(5)]],
                         device uint4* optical [[buffer(6)]],
                         texture2d<float> atlas [[texture(0)]],uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]){
    uint2 job=jobs[group];
    device const SceneBatch& b=batches[job.x];
    decodeTriangle(b.vb,b.ib,output,b.draw,lamps,ordered,optical,atlas,(job.y&0x7fffffffu)+lane,
                   (job.y&0x80000000u)?audit:nullptr);
}

// The same transport is evaluated on both sides of the last live chunk.
// Keep the game's depth private. Signed range distinguishes refractive
// water from solids in the full-resolution, linear-distance composition.
inline float3 exactNormal(float2 oct){
    float3 n=float3(oct,1.f-abs(oct.x)-abs(oct.y));
    if(n.z<0.f)n.xy=(1.f-abs(n.yx))*select(float2(-1),float2(1),n.xy>=0.f);
    return normalize(n);
}
// Most of a newly seen page can be missing. Estimate how much
// terrain exists around it, with a separable tent in world space. A
// straight, fully populated boundary has 15/25 support at the outer row.
// Let the original fog cover the unsupported edge instead of displaying
// a cliff where the observations happened to stop.
kernel void vistaBoundary(constant Frame& f [[buffer(0)]],device const Far* pages [[buffer(1)]],
                          texture2d<half,access::write> weights [[texture(0)]],
                          uint2 p [[thread_position_in_grid]]) {
    if(any(p>=uint2(f.map.zw)))return;
    uint bounds=pages[p.y*uint(f.map.z)+p.x].bounds;
    uint center=(bounds>>18)&511u;
    if(!center){weights.write(half4(0),p);return;}
    float support=0.f;
    for(int z=-4;z<=4;z++)for(int x=-4;x<=4;x++){
        int2 cell=int2(p)+int2(x,z);
        if(any(cell<0)||any(cell>=f.map.zw))continue;
        float area=float((pages[cell.y*f.map.z+cell.x].bounds>>18)&511u)/256.f;
        support+=min(1.f,area*1.15f)*float((5-abs(x))*(5-abs(z)));
    }
    float w=smoothstep(.537f,.973f,support/625.f)*smoothstep(.10f,.86f,float(center)/256.f);
    weights.write(half4(w,float(bounds>>27)/31.f,float(center)/256.f,1.f),p);
}
// Accumulate low-frequency water color and the area it represents.
// Reject dry hits and close foreground. A silhouette (or missing area)
// has no weight. Use the same brightness curve as the displayed sea.
kernel void vistaMarine(texture2d<float,access::read> color [[texture(0)]],
                       texture2d<half,access::write> field [[texture(1)]],
                       uint2 t [[thread_position_in_grid]]){
    if(any(t>=uint2(field.get_width(),field.get_height())))return;
    float4 sum=0.f;
    uint2 limit=uint2(color.get_width(),color.get_height())-1u;
    for(uint j=0;j<16;j++){
        uint2 p=uint2(j%4u,j/4u);
        float4 hit=color.read(min(t*8u+p*2u+(p.yx&1u),limit));
        if(hit.w<-40.f)sum+=float4(abs(hit.rgb),1.f);
    }
    field.write(half4(sum*(1.f/16.f)),t);
}
// A grass or tree top says very little about the material five blocks
// below it. For a missing vertical face, consult nearby measured sides.
// Stop at the first intervening surface on each spoke. Never borrow
// colour from the water, a canopy, a roof or another repaired fragment.
inline uint vistaWall(uint m,thread float& z,uint2 q,float3 ray,constant Frame& f,
                      texture2d<uint,access::read> id,depth2d<float,access::read> depth){
    uint axis=(m>>21)&7u,k=(m>>16)&31u;
    if(axis==2u||axis==3u||k>3u||z>425.f)return m;
    float span=clamp(1.f/(2.f*z*f.sample.w*f.now.ahead.w),1.f,14.f);
    int limit=clamp(int(ceil(2.25f*span)),4,19);
    int2 bounds=int2(depth.get_width(),depth.get_height());
    float3 sum=0.f;
    float norm=0.f,rangeSum=0.f;
    uint evidence=0;
    for(int i=0;i<4;i++){
        int2 step=i<2?int2(i?1:-1,0):int2(0,i==2?1:-1);
        for(int r=1;r<=limit;r++){
            int2 neighbor=int2(q)+step*r;
            if(any(neighbor<0)||any(neighbor>=bounds))break;
            float sampleZ=depth.read(uint2(neighbor));
            if(sampleZ<=1.00001e-6f)continue;
            uint code=id.read(uint2(neighbor)).x;
            uint side=(code>>21)&7u;
            float error=abs(clipNear/sampleZ-z);
            if(((code>>16)&31u)==1u && side!=2u&&side!=3u && error<12.f){
                float w=(axis==side?1.f:.64f)*exp2(-.075f*error)/(float(r)+.43f*span);
                sum+=w*float3((code>>11)&31,(code>>5)&63,code&31);
                // Continue the plane of the supporting wall onto this
                // ray. Otherwise its colour is lit in front of the cliff
                // even when the entire measured wall is in the shade.
                float3 n=faceNormal(code);
                float3 incident=rayVector((float2(neighbor)+.5f)*f.sample.zw,f);
                float denom=dot(ray,n);
                float factor=abs(denom)<.18f?1.f:dot(incident,n)/denom;
                float base=clipNear/sampleZ;
                rangeSum+=w*clamp(base*factor,base-1.5f,base+1.5f);
                norm+=w;evidence++;
            }
            break;
        }
    }
    if(evidence<2)return m;
    z=rangeSum/norm;
    uint3 color=uint3(round(sum/norm));
    return (axis<<21)|(1u<<16)|(color.r<<11)|(color.g<<5)|color.b;
}
inline float3 surveyPigment(uint m,float3 p,float width,device const Brush* palette,
                            device const Brush* means,texture2d<float> atlas);
// Query the same open intervals on both sides of the moving window.
// A maximum over a four- or sixteen-block patch is a culling bound.
// Using it as the shadow caster put a false dark band across forests.
inline uint vistaSunColumn(int3 b,constant Frame& f,device const Far* pages){
    int addr=pageIndex(b.xz>>4,f.map);
    if(addr<0||b.y< -64||b.y>=320)return 0u;
    uint c=vistaCell(b.xz);
    uint value=surfaceExact(uint(addr),c,f,pages),top=value&511u;
    uint y=uint(b.y+64);
    if(y>=top||kind(value)==6u)return 0u;
    uint spec=surfaceDirectory(f,pages)[2*addr+1];
    if(!vistaCompactAt(uint(addr),c,spec,f,pages))return top|(kind(value)<<18);
    device const uint* book=vistaStackBook(uint(addr),b.xz>>4,c,(spec&128u)!=0u,f,pages);
    if(!book){
        uint2 pair=vistaCompactRuns(value);
        if(y>=((pair.x>>9)&511u))return pair.x;
        return y<(pair.y&511u)?pair.y:0u;
    }
    uint key=book[1u+(value>>14)];
    for(uint i=0u;i<(key&31u);i++){
        uint layer=vistaBookRun(book,(key>>5)+i,f);
        uint high=layer&511u,low=(layer>>9)&511u;
        if(top<=y+high)break;
        if(top<=y+low)return (layer&0xfffc0000u)|(top-high)|((top-min(low,top))<<9);
    }
    return 0u;
}
inline float vistaDirect(float3 p,float3 n,float dist,constant Frame& f,device const Far* pages,
                         device const Fine* local,device const uint* ring,device const Far* exactMap){
    if(f.sun.y<.005f)return 1.f;
    float3 start=p+n*.119f;
    if(!(f.counts.z&1024u))return blocker(start,f.sun.xyz,clamp(.0092f*dist,.92f,25.f),7,f,pages,local);
    float visibility=1.f;
    float footprint=min(.55f,dist*f.now.ahead.w*f.sample.w);
    // A modestly wider march at great distance, continuous in world
    // space. The streaming radius must never switch the light model.
    float stride=1.f+smoothstep(540.f,2400.f,dist)*2.f;
    for(uint i=0;i<9;i++){
        float d=.63f*stride*exp2(.785f*float(i));
        float3 s=start+d*f.sun.xyz;
        if(s.y>=321.f)break;
        float width=.095f+footprint*.66f+.029f*d;
        int3 b=int3(floor(s-float3(0,width,0)));
        device const uint* tile=vistaColumnPage(b.xz,f,ring);
        uint run;
        if(tile){
            uint index=vistaCell(b.xz);
            if(s.y-width>float(tile[4+index]&511u)-64.f)continue;
            run=volumeRun(tile,index,b.y+64);
        }else run=vistaSunColumn(b,f,exactMap);
        uint id=(run>>18)&63u;
        if(!vistaOpaque(id))continue;
        float rise=float(run&511u)-64.f-s.y;
        float low=s.y-(float((run>>9)&511u)-64.f);
        float occ=smoothstep(-width,width,min(rise,low));
        if((strataInk[id]>>24)==5u)visibility*=1.f-.63f*occ;
        else visibility=min(visibility,1.f-occ);
        if(visibility<.045f)break;
    }
    return visibility;
}
// A live transparent sheet need not coincide with any hit in the
// field depth buffer. The ray often starts past this piece of water.
// Find the volume directly below the measured entry instead of using
// the depth of whatever happened to be behind it.
inline BasinHit vistaLiquidColumn(float3 p,float dist,BasinHit hit,constant Frame& f,
                                  device const uint* ring){
    if(!(f.counts.z&1024u)||dist>=448.f||hit.face)return hit;
    int3 cell=int3(floor(p-float3(0,.025f,0)));
    uint run=vistaBlock(cell,f,ring);
    if(((run>>18)&63u)!=6u||abs(float(run&511u)-64.f-p.y)>.32f)return hit;
    uint base=(run>>9)&511u;
    float depth=clamp(p.y+64.f-float(base),.1f,31.f);
    uint bed=vistaBlock(int3(cell.x,int(base)-65,cell.z),f,ring);
    uint kind=(bed>>18)&63u;
    if(kind&&kind!=6u&&kind!=7u&&kind!=8u&&(bed&511u)==base)
        hit.face=(dye(strataInk[kind])<<16)|4u;
    hit.depth=mix(depth,hit.depth,smoothstep(336.f,448.f,dist));
    return hit;
}
// Project the same short waves used for refraction onto the observed
// bed. A hardware receiver already includes focused sunlight. Only the
// remaining fraction of the surveyed bed should receive it here.
inline float vistaBedLight(texture3d<half> flux,float3 p,float3 d,float3 n,float3 eye,
                            float3 sun,BasinHit hit,float remaining){
    if(!hit.face||remaining<=0.f||hit.depth>=10.f||sun.y<=.015f)return 0.f;
    float2 xz=p.xz+hit.depth*poolPath(-d,n);
    float3 bottom=float3(xz.x,p.y-hit.depth,xz.y);
    return remaining*poolChange(flux,xz,hit.depth,sun,distance(bottom,eye));
}
kernel void vistaDistant(constant Frame& f [[buffer(0)]],
                           device const Far* pages [[buffer(1)]],device const Fine* local [[buffer(2)]],
                           constant float4& zInfo [[buffer(3)]],
                           constant float4& lightScale [[buffer(4)]],constant float4& airScale [[buffer(5)]],
                           device const uint* basin [[buffer(6)]],constant int4& region [[buffer(7)]],
                           device const Brush* palette [[buffer(8)]],device const Brush* means [[buffer(9)]],
                           device const uint* ring [[buffer(10)]],
                           device const Far* exactMap [[buffer(11)]],
                           device const uint* medium [[buffer(12)]],
                           texture2d<half> slopes [[texture(7)]],
                           texture2d<half> mirror [[texture(8)]],
                           texture2d<half,access::read> refracted [[texture(9)]],
                           texture3d<half> flux [[texture(10)]],
                           texture2d<float> atlas [[texture(6)]],
                           texture2d<uint,access::read> surfaceID [[texture(0)]],
                           depth2d<float,access::read> fieldDepth [[texture(1)]],
                           texture2d<half,access::write> result [[texture(2)]],
                           texture2d<float,access::read> geometry [[texture(3)]],
                           texture2d<float,access::read> dyeMap [[texture(4)]],
                           depth2d<float,access::read> submitted [[texture(5)]],
                           uint2 q [[thread_position_in_grid]]){
    if(any(q>=uint2(result.get_width(),result.get_height())))return;
    uint m=surfaceID.read(q).x;
    float4 face=geometry.read(q);
    float seen=clamp(zInfo.x/(submitted.read(q)+zInfo.y),.001f,4096.f);
    bool partial=(f.counts.z&16u)!=0;
    float rawDepth=fieldDepth.read(q);
    bool fallback=partial&&rawDepth>0.f&&rawDepth<=1.00001e-6f;
    float archiveZ=clipNear/max(rawDepth*(fallback?1.e6f:1.f),1.e-7f);
    bool flow=face.w>=3.f&&face.w<4.f&&dyeMap.read(q).a>.99f&&
              !partial&&(f.counts.z&1024u)&&medium[1]==0xffffffffu;
    bool live=face.w>=1.f&&(face.w<3.f||face.w>=4.f||flow)&&seen<500.f;
    // Use original surfaces within the gameplay range, including changes
    // since the checkpoint. Foliage gaps may see the next canopy behind.
    // Bedrock can submit the grass block several chunks before submitting
    // its crossed plant. Compare *plant* depth, not the ground's presence.
    // Keep live cutouts and crossed faces, even if their surveyed position
    // is slightly closer. The composite still rejects entities and water.
    bool cover=vistaCoverCard(m);
    bool plantInFront=false;
    if(cover&&live&&face.w<2.f&&archiveZ+.015f<seen&&!partial){
        float3 n=exactNormal(face.xy);
        plantInFront=max(max(abs(n.x),abs(n.z)),abs(n.y))>.995f;
    }
    bool own=live&&zInfo.w==0.f&&!plantInFront;
    if(!m&&!own){result.write(half4(0),q);return;}
    float2 uv=(float2(q)+.5f)*f.sample.zw;
    float3 ray=rayVector(uv,f);
    float z=own?seen:archiveZ;
    float dist=z*length(ray);
    bool sheet=own&&face.w>=4.f&&(f.counts.z&1024u)&&f.transit.w==0.f&&
               ray.y<0.f&&slopes.get_width()>1&&medium[1]==0xffffffffu;
    if((!sheet&&own&&face.w<3.f&&dist<23.f&&zInfo.w==0.f)||
       (!sheet&&dist<18.f)||(partial&&!own&&dist<72.f)){result.write(half4(0),q);return;}
    // A repaired coarse vertical can use a neighboring measured
    // color. It remains a closure and must not inherit full support.
    bool measured=partial&&!own&&m&&!(m>>27);
    if(fallback&&!own&&(m>>27)){
        m=vistaWall(m,z,q,ray,f,surfaceID,fieldDepth);
        dist=z*length(ray);
    }
    float3 p=f.now.eye.xyz+ray*z;
    float3 d=normalize(ray),n=own?exactNormal(face.xy):vistaSceneNormal(m,ray);
    uint k=own?(face.w>=4.f||flow?6u:(face.w>=2.f?5u:1u)):((m>>16)&31u);
    // Surface class controls light, while the original geometry and
    // depth continue to control coverage. A cutout batch can contain
    // both a tree crown and the stalk in front of it.
    uint plant=own&&face.w<3.f?vistaPlantKind(dyeMap.read(q).a,n):0u;
    if(plant)k=plant;
    if(!own&&k==15u&&vistaPlantKind(0.f,n)==7u)k=7u;
    float lamp=own?face.z:0.f;
    if(measured&&k>16u){
        lamp=float(k-16u)/15.f;k=1u;
    }
    if(own&&!plant&&face.w<2.f&&abs(seen-archiveZ)<.12f+.003f*seen){
        uint reference=(m>>16)&31u;
        if(reference==2u||reference==3u||reference==5u)k=reference;
    }
    // Bedrock can rebatch a crown from cutout to opaque by section.
    // Inside the field's near clip, archiveZ usually belongs to a
    // different block. Identify the live cube itself in the loaded page.
    // Only borrow the material class. Keep the live depth, UV and tint.
    bool crown=!partial&&plant==5u;
    if(own&&!partial&&(f.counts.z&1024u)&&dist<55.f&&(k==1u||k==5u)){
        float plane=dot(n,p);
        if(max(abs(n.x),max(abs(n.y),abs(n.z)))>.9999f&&abs(plane-round(plane))<.016f){
            uint block=vistaBlock(int3(floor(p-.023f*n)),f,ring);
            if(block)crown=(strataInk[(block>>18)&63u]>>24)==5u;
            if(crown)k=5u;
        }
    }
    bool cascade=k==6u&&(own?flow:n.y<=.77f)&&!partial&&(f.counts.z&1024u);
    bool lake=k==6u && n.y>.77f&&!cascade;
    float sky=own?fract(face.w)*2.f:1.f;
    float shade=own?1.f-.43f*(1.f-sky):1.f-.054f*float((m>>24)&(partial?3u:7u));
    float step=clamp(.0092f*dist,.92f,25.f);
    bool receives=k==5u||k==7u||k==8u||dot(f.sun.xyz,n)>-.05f;
    float3 bias=vistaShadowNormal(k,n,f.sun.xyz);
    float direct=lake?blocker(p+n*.117f,f.sun.xyz,step,7,f,pages,local):
                      (receives?vistaDirect(p,bias,dist,f,pages,local,ring,exactMap):0.f);
    float skySun=cloudVisibility(p,f)*direct;
    float3 sun=lightScale.x*sunshine(f)*skySun;
    float3 fill=1.f;
    if(f.transit.w>0.f){
        TransitSite site=fieldTransit(p,f);
        sun*=transitSun(site);
        fill=transitFill(site);
    }
    float3 c;
    float3 matched=0.f;
    float daylight=0.f;
    if(cascade){
        // A falling sheet has no horizontal bed or specular lake plane.
        // Share the same response on surveyed and submitted sides, even
        // while the stock translucent pass is entirely fog-colored.
        float2 st=float2(p.x+p.z,p.y+f.now.eye.w*2.6f);
        float streak=wheat(st*float2(4.f,1.35f))-.5f;
        float detail=1.f-smoothstep(64.f,155.f,dist);
        float facing=saturate(.4f+.55f*n.y+.16f*n.x-.08f*n.z);
        float3 scatter=float3(.006f,.063f,.134f)*(.81f+.33f*facing+.20f*detail*streak);
        c=scatter*(fill*lightScale.y/1.38f*(.044f+.89f*day(f))+.043f*sun);
    }else if(lake){
        // Keep the same short waves as the live refraction and the
        // same sky, exposure, medium and Fresnel term as the horizon.
        float3 crest=waveNormal(p,f);
        float detail=sheet?1.f-smoothstep(27.f,44.f,dist):0.f;
        if(detail>0.f)crest=normalize(mix(crest,poolSurface(slopes,p.xz/16.f),detail));
        float3 reflected=beyondPatch(p,reflect(d,crest),f,pages,local);
        float depth=((m>>16)&31u)==6u&&(!own||abs(archiveZ-seen)<.12f+.003f*seen)?float(m>>27):7.f;
        float3 smoothRay=reflect(d,float3(0,1,0));
        float3 quiet=f.transit.w>0.f?reflectedSky(smoothRay,p,f):horizonSky(smoothRay,f);
        reflected=mix(reflected,quiet,.124f);
        if(sheet&&medium[0]!=0xffffffffu&&mirror.get_width()>1&&dist<65.f){
            float waterLevel=float(int(medium[0]&65535u)-32768)*.015625f;
            float coverage=1.f-smoothstep(.02f,.12f,abs(z*ray.y-waterLevel));
            float3 tilt=crest-float3(0,1,0);
            float2 delta=float2(dot(f.now.right.xyz,tilt),-dot(f.now.up.xyz,tilt));
            float2 uvMirror=uv+delta*(.06f+.32f*saturate(1.f-dist/65.f));
            constexpr sampler linear(coord::normalized,address::clamp_to_edge,filter::linear);
            float4 localRay=float4(mirror.sample(linear,uvMirror,level(0)));
            float support=coverage*localRay.a*(1.f-smoothstep(35.f,65.f,dist));
            reflected=mix(reflected,localRay.rgb/max(.0001f,localRay.a),support);
        }
        BasinHit hit=lakeBed(basin,region,p,d,crest,max(1.f,depth),dist);
        hit=vistaLiquidColumn(p,dist,hit,f,ring);
        float2 optics=own||((f.counts.z&1024u)&&dist<448.f)?
                        float2(hit.depth,1.f-smoothstep(195.f,285.f,dist)):
                        basinOptics(hit,region,p,dist,f,pages,local);
        float3 bottom=basinMaterial(hit,f.sun.xyz,optics.y);
        float remaining=detail;
        if(detail>0.f&&refracted.get_width()==result.get_width()){
            float4 bed=float4(refracted.read(q));
            if(bed.a<0.f){
                float nv=saturate(dot(crest,-d));
                float travel=-bed.a*sqrt(.4375f+.5625f*nv*nv);
                float w=detail*smoothstep(.018f,.17f,-bed.a);
                optics.x=mix(optics.x,travel,w);
                bottom=mix(bottom,bed.rgb,w);
                remaining*=1.f-w;
            }
        }
        float focus=dist<18.f?vistaBedLight(flux,p,d,crest,f.now.eye.xyz,f.sun.xyz,hit,remaining):0.f;
        c=water(p,-d,reflected,sun,optics.x*airScale.w,f,focus,crest,bottom);
    }else{
        float3 pigment=lin565(m);
        if(own){
            float4 sample=dyeMap.read(q);
            float3 color=sample.rgb;
            pigment=color*color*(.78f+.22f*color);
        }else if((f.counts.z&1024u)&&vistaDeferred(m)){
            float3 color=vistaDeferredColor(m,p,ray,z,f,ring,palette,means,atlas);
            pigment=color*color*(.78f+.22f*color);
        }else if((m>>27)&&zInfo.z>0.f&&!partial){
            float width=2.f*z*f.now.ahead.w*f.sample.w/max(.12f,abs(dot(n,d)));
            pigment=surveyPigment(m,p,width,palette,means,atlas);
        }else if((m>>27)&&!cover){
            // Coarse pages store a mean block pigment. Calibrate the
            // low-pass reflectance to the measured canopy and grass.
            if(k==5u&&!partial)pigment*=float3(.29f,.312f,.248f);
            if(fallback)pigment*=.84f;
            if(k==2u)pigment*=float3(.67f,.741f,.68f);
            if(k==2u&&n.y<.5f)pigment=mix(pigment,float3(.203f,.103f,.053f),.73f);
            pigment*=.92f+.16f*hash13(int3(floor((p-.025f*n)*.25f)));
        }
        float3 diffuse=lightScale.y*skylight(f)*(.75f+.25f*n.y)*shade;
        float facing=saturate(dot(f.sun.xyz,n));
        if(k<=3u){
            facing=integratedCosine(p,n,z,facing,f,pages,local);
            // Modest diffuse interreflection on the dark risers of a
            // hillside. Don't bring the effect inside the near game.
            float reach=smoothstep(84.f,252.f,dist);
            diffuse+=float3(.101f,.087f,.068f)*reach*(1.f-facing)*day(f);
        }
        // The near pass uses daylight diffuse reflectance and a shoulder
        // for highlights. Reconstruct the same response on the unfogged
        // atlas sample in the transition and beyond it. Retain the field
        // response for night, storms, eclipse, emissive and distant haze.
        bool foliage=k==5u||k==7u||k==8u;
        if(!partial&&f.transit.w==0.f&&(k<=5u||foliage||k==11u||k==13u)){
            daylight=day(f)*(1.f-smoothstep(.0f,.65f,f.climate.x))*
                     (1.f-smoothstep(180.f,540.f,dist));
            float3 base=pow(max(pigment,.00001f),float3(.84f));
            float3 key=mix(float3(1.f,.81f,.53f),float3(1.f,.495f,.16f),f.climate.w);
            // Crossed grass quads stand in for a cluster of thin blades.
            // Evaluate their mean response instead of lighting one of the
            // two diagonals like a sunlit wall. The latter sparkles with yaw.
            float angle=saturate(facing*.95f+.05f);
            if(foliage){
                angle=vistaPlantSun(k,n,f.sun.xyz);
                if(k==5u)key*=float3(1.10f,1.f,.76f);
                else base*=.76f;
            }
            float3 ambient=float3(.47f,.713f,1.105f)*(.9f+.20f*n.y);
            ambient+=float3(.38f,.41f,.18f)*max(-n.y,0.f);
            float3 lit=ambient*(lightScale.y/1.38f)*shade+
                       key*(3.1f*angle+.10f)*(lightScale.x/.96f)*skySun;
            matched=base*lit*(f.now.up.w/1.12f);
            if(foliage)matched*=lightScale.z/1.32f;
            matched+=pigment*lamp*lamp*float3(1.65f,1.17f,.67f);
        }
        if(foliage){
            bool canopy=k==5u;
            // Retain the same angular response on a learned map and
            // under partial daylight, rain or an eclipse.
            facing=vistaPlantSun(k,n,f.sun.xyz);
            float leaf=canopy?lightScale.z:.86f;
            pigment*=leaf;
            diffuse+=float3(.174f,.159f,.091f)*day(f)*shade;
            diffuse+=float3(.225f,.213f,.114f)*smoothstep(.0f,.8f,dot(d,f.sun.xyz))*day(f);
        }
        c=pigment*(diffuse*fill+sun*(facing*(.72f+.28f*shade)))+emitted(k,pigment);
        c+=pigment*lamp*lamp*float3(1.65f,1.17f,.67f);
    }
    float3 air=transmittance(f.now.eye.xyz,p,dist,f);
    float3 horizonColor=f.transit.w>0.f?transitHaze(d,p,f):horizonSky(d,f);
    float3 color=mix(horizonColor,c,air);
    float value=min(31000.f,z);
    float exposure=f.now.up.w*mix(1.91f,1.f,day(f));
    float3 mapped=0.f;
    if(daylight<1.f)mapped=display(color,exposure);
    if(daylight>0.f){
        float3 top=max(0.f,matched-.57f);
        float3 near=sqrt(min(matched,.57f)+top/(1.f+2.32f*top));
        near=saturate(mix(float3(dot(near,float3(.2126f,.7152f,.0722f))),near,1.11f));
        float3 horizon=display(horizonColor,exposure);
        mapped=mix(mapped,mix(horizon,near,air),daylight);
    }
    half3 rgb=half3(mapped);
    // Preserve the color precision and signed water distance. Negative
    // red marks real remote faces in the shared distant depth interval.
    // A tower can have no observed neighbors at this height.
    // On a verified liquid receiver the sign also tells the composite
    // that near details have already been shaded into this exact ray.
    // With a complete survey and positive depth, the same sign bit
    // requests the shorter blend for a verified live crown or stem.
    bool early=crown||(!partial&&plant==7u);
    if(early||(sheet&&lake)||(measured&&(fallback||(m&(1u<<26)))))
        rgb.r=-max(rgb.r,half(.00006103515625f));
    if(cascade&&own)rgb.g=-max(rgb.g,half(.00006103515625f));
    result.write(half4(rgb,half((lake||cascade)?-value:value)),q);
}
// A 60-block interval in either direction fits in 7 bits per axis.
// The camera may move at most four blocks between matched frames, so
// two receivers 128 blocks apart cannot alias. Keep face direction,
// foliage, measured block light and indoor/outdoor state separately.
// The upper two bits hold the number of frames since a fresh ray.
inline uint vistaReceiver(float3 p,float3 n,float2 levels) {
    float3 a=abs(n);
    uint axis=a.y>a.x?1u:0u;
    if(a.z>a[axis])axis=2u;
    if(a[axis]<.999f||!all(isfinite(p))||!all(isfinite(n)))return 0u;
    uint3 cell=uint3(int3(floor(p-.042f*n)))&127u;
    uint face=1u+2u*axis+uint(n[axis]<0.f);
    uint block=uint(round(saturate(levels.x)*15.f));
    return cell.x|(cell.y<<7)|(cell.z<<14)|(face<<21)|(uint(levels.y>=2.f)<<24)|
           (block<<25)|(uint(fract(levels.y)>=.25f)<<29);
}
inline bool vistaHold(uint key,uint old,float z,float priorZ,uint2 q,uint sequence,uint period){
    if(!key||key!=(old&0x3fffffffu)||period<=1u||(old>>30)+1u>=period)return false;
    if(priorZ<=0.f||abs(z-priorZ)>=.048f+.003f*z)return false;
    // Refresh one 2x2 group per phase. This keeps neighboring rays
    // together without leaving long horizontal or vertical stripes.
    uint phase=((q.x>>1)+3u*(q.y>>1))&(period-1u);
    return (sequence&(period-1u))!=phase;
}
kernel void vistaAge(texture2d<uint,access::read> tag [[texture(0)]],
                     texture2d<half,access::read> color [[texture(1)]],
                     device atomic_uint* bins [[buffer(0)]],uint2 p [[thread_position_in_grid]]){
    if(any(p>=uint2(tag.get_width(),tag.get_height())))return;
    float4 value=float4(color.read(p));
    uint token=tag.read(p).x;
    if(!all(isfinite(value))||(value.a<=0.f&&token!=0u))
        atomic_fetch_add_explicit(&bins[4],1u,memory_order_relaxed);
    if(value.a>0.f)atomic_fetch_add_explicit(&bins[token>>30],1u,memory_order_relaxed);
}
#if HZ_RAYS
using namespace raytracing;
inline float3 ambientDir(float3 n,uint2 pixel,uint index){
    float2 u=fract(float2(noise2(int2(pixel)),noise2(int2(pixel.yx)+92))+
                   float(index%2048u)*float2(.754877666f,.56984029f));
    float3 t=abs(n.y)<.65f?float3(0,1,0):float3(1,0,0);
    float3 u1=normalize(cross(n,t)),v1=cross(u1,n);
    float angle=u.x*6.2831853f;
    return n*sqrt(1.f-u.y)+sqrt(u.y)*(cos(angle)*u1+sin(angle)*v1);
}

// A half-resolution ray is launched at full-resolution pixel 2*q+1.
// Reproject onto those centers. Interpolating across a receiver change
// (or rounding to a different ray during a pan) makes light crawl.
inline float4 solidHistory(float2 address,float expected,float z,uint key,
                           texture2d<half,access::read> last,texture2d<uint,access::read> tags){
    float2 center=address-.5f;
    int2 cell=int2(floor(center)),size=int2(last.get_width(),last.get_height());
    float2 fraction=fract(center);
    float3 sum=0.f;
    float weight=0.f;
    for(int i=0;i<4;i++){
        int2 offset=int2(i&1,i>>1),at=cell+offset;
        if(any(at<0)||any(at>=size))continue;
        uint2 q=uint2(at);
        if((tags.read(q).x&0x3fffffffu)!=key)continue;
        float4 tap=float4(last.read(q));
        if(tap.a<=0.f||abs(tap.a-expected)>=.063f+.004f*z)continue;
        float2 w=mix(1.f-fraction,fraction,float2(offset));
        sum+=tap.rgb*w.x*w.y;
        weight+=w.x*w.y;
    }
    return float4(sum/max(weight,.0001f),smoothstep(.08f,.62f,weight));
}

kernel void vistaIndirect(constant Frame& f [[buffer(0)]],
                         device const Record* geometry [[buffer(1)]],
                         primitive_acceleration_structure scene [[buffer(2)]],
                         constant float3& shift [[buffer(3)]],
                         texture2d<float,access::read> normal [[texture(0)]],
                         texture2d<float,access::read> raw [[texture(1)]],
                         texture2d<half,access::write> result [[texture(2)]],
                         texture2d<half,access::read> last [[texture(3)]],
                         texture2d<uint,access::write> currentTag [[texture(4)]],
                         texture2d<uint,access::read> lastTag [[texture(5)]],
                         uint2 q [[thread_position_in_grid]]){
    if(any(q>=uint2(result.get_width(),result.get_height())))return;
    uint2 pixel=min(q*2+uint2(1),uint2(raw.get_width(),raw.get_height())-1u);
    float4 g=normal.read(pixel);
    float2 uv=(float2(pixel)+.5f)*f.sample.zw;
    float z=raw.read(pixel).w;
    float3 rel=rayVector(uv,f)*z;
    // The full-resolution irradiance weight reaches zero at 57 blocks.
    // Leave three blocks for the depth-aware upsample footprint.
    if(g.w<1.f||g.w>=3.f||z<.15f||dot(rel,rel)>3600.f){
        result.write(half4(0),q);currentTag.write(uint4(0),q);return;
    }
    float3 n=exactNormal(g.xy);
    uint key=vistaReceiver(f.now.eye.xyz+rel,n,g.zw);
    float4 history=0.f;
    if(f.options.w>0.f&&key){
        float3 earlier=rel+(f.now.eye.xyz-f.prev.eye.xyz);
        float2 puv=previous(earlier,f);
        float expected=dot(earlier,f.prev.ahead.xyz);
        if(expected>0.f&&all(puv>=0.f)&&all(puv<1.f)){
            uint2 size=uint2(last.get_width(),last.get_height());
            float2 address=(puv/f.sample.zw-.5f)*.5f;
            uint2 old=min(uint2(max(address,0.f)),size-1u);
            uint tag=lastTag.read(old).x;
            float4 prior=float4(last.read(old));
            // Only reuse between bounded updates of the ray scene.
            // All current surfaces, edits and direct light are still
            // rendered this frame, including the geometry cutouts.
            if(vistaHold(key,tag,expected,prior.a,q,f.counts.x,f.counts.y)){
                currentTag.write(uint4(tag+(1u<<30)),q);
                result.write(half4(half3(prior.rgb),half(z)),q);
                return;
            }
            if(g.w<2.f)history=solidHistory(address,expected,z,key,last,lastTag);
            else if(key==(tag&0x3fffffffu)&&prior.a>0.f&&abs(prior.a-expected)<.063f+.004f*z)
                history=float4(prior.rgb,1.f);
        }
    }
    currentTag.write(uint4(key),q);
    ray r;
    r.origin=rel+shift+.018f*n;r.min_distance=.004f;r.max_distance=32.f;
    r.direction=ambientDir(n,q,f.counts.x);
    intersector<triangle_data> trace;
    trace.assume_geometry_type(geometry_type::triangle);
    auto hit=trace.intersect(r,scene);
    float3 value=float3(.64f,.76f,.95f);
    if(f.transit.w>0.f)value*=transitFill(transitAt(rel,f.sun.xyz,f.transit));
    if(hit.type!=intersection_type::none){
        uint j=hit.primitive_id*3;
        uint tag=geometry[j].pigment;
        float3 color=float3((tag>>16)&255,(tag>>8)&255,tag&255)*(1.f/255.f);
        float3 a=geometry[j].position,b=geometry[j+1].position,c=geometry[j+2].position;
        float3 face=normalize(cross(b-a,c-a));
        if(dot(face,r.direction)>0.f)face=-face;
        float direct=saturate(dot(f.sun.xyz,face));
        if(direct>0.f) {
            ray s;
            s.origin=r.origin+hit.distance*r.direction+.017f*face;
            s.min_distance=.006f;s.max_distance=84.f;s.direction=f.sun.xyz;
            trace.accept_any_intersection(true);
            if(trace.intersect(s,scene).type!=intersection_type::none)direct=0.f;
        }
        float3 source=skylight(f)+sunshine(f)*direct*1.73f;
        if(f.transit.w>0.f){
            float3 point=r.origin-shift+hit.distance*r.direction;
            TransitSite site=transitAt(point,f.sun.xyz,f.transit);
            source=skylight(f)*transitFill(site)+sunshine(f)*transitSun(site)*direct*1.73f;
        }
        value=color*color*source+.047f;
    }
    if(history.a>0.f)value=mix(value,history.rgb,history.a*(g.w<2.f?.91f:.866f));
    result.write(half4(half3(value),half(z)),q);
}
#endif

// Coverage is encoded in barycentric space for this triangle only. No
// atlas, texture file, material name or texture coordinate is persisted.
struct Response {uint mask[32];ushort tones[16];uint culling,sky,tints[3];ushort residual[16];};
inline uint responseTint(device const uchar* v) {
    uint3 rgb=uint3(round(tintAt(v).rgb*255.f));
    uint light=uint(v[18]);
    return (light<<24)|(rgb.r<<16)|(rgb.g<<8)|rgb.b;
}
kernel void vistaResponse(device const uchar* vb [[buffer(0)]],device const uchar* ib [[buffer(1)]],
                           device Response* output [[buffer(2)]],constant Submission& b [[buffer(3)]],
                           texture2d<float> atlas [[texture(0)]],uint2 t [[thread_position_in_grid]]) {
    if(t.x>=b.bounds.y/3||t.y>=32u)return;
    uint3 i=uint3(readIndex(ib,b,t.x*3),readIndex(ib,b,t.x*3+1),readIndex(ib,b,t.x*3+2));
    i=min(i,b.bounds.x-1u);
    device const uchar* src=vb+b.format.x;
    device const uchar* u=src+20*i.x;
    device const uchar* v=src+20*i.y;
    device const uchar* w=src+20*i.z;
    float2 p0=vbUV(u),p1=vbUV(v),p2=vbUV(w);
    float2 a=min(p0,min(p1,p2)),range=max(max(p0,max(p1,p2))-a,float2(1.f/32768.f));
    float2 x=float2(range.x,0),y=float2(0,range.y);
    constexpr sampler s(coord::normalized,address::clamp_to_edge,filter::nearest);
    device Response& o=output[b.bounds.z/3+t.x];
    uint bits=0xffffffffu;
    if(b.bounds.w==2) {
        bits=0u;
        float2 uv=a+y*((float(t.y)+.5f)/32.f);
        for(uint k=0;k<32u;k++) {
            float2 st=uv+x*((float(k)+.5f)/32.f);
            if(atlas.sample(s,st,level(0)).a>=.5f)bits|=1u<<k;
        }
    }
    o.mask[t.y]=bits;
    if(t.y==0){
        uint2 i0=uint2(round((p0-a)/range*255.f));
        uint2 i1=uint2(round((p1-a)/range*255.f));
        uint2 i2=uint2(round((p2-a)/range*255.f));
        uint light=uint(((device const ushort*)(u+16))[1]&15);
        o.culling=(b.format.w&3u)|(((b.format.w>>8)&1u)<<2)|(light<<3)|(i0.x<<8)|(i0.y<<16)|(i1.x<<24);
        o.sky=0xa6000000u|i1.y|(i2.x<<8)|(i2.y<<16);
        o.tints[0]=responseTint(u);o.tints[1]=responseTint(v);o.tints[2]=responseTint(w);
    }
    if(t.y<16u){
        float2 bc=float2(t.y%4,t.y/4)*.25f;
        float3 sum=0.f;float count=0.f;
        float4 luma=0.f,weights=0.f;
        for(uint j=0;j<16;j++){
            float2 bary=bc+(float2(j%4,j/4)+.5f)*.0625f;
            float4 c=atlas.sample(s,a+x*bary.x+y*bary.y,level(0));
            if(b.bounds.w!=2||c.a>=.5f){
                sum+=c.rgb;count++;
                uint bin=((j&2u)>>1)|((j&8u)>>2);
                luma[bin]+=dot(c.rgb,float3(.26f,.64f,.10f));weights[bin]+=1.f;
            }
        }
        float3 mean=sum/max(1.f,count);
        uint3 rgb=uint3(round(255.f*saturate(mean)));
        // Preserve local texture contrast with four signed luminance
        // residuals per chroma cell. A zero residual is code eight.
        float4 ratio=luma/max(weights,1.f)/max(dot(mean,float3(.26f,.64f,.10f)),.01f);
        uint4 r=uint4(clamp(round(8.f+12.f*(ratio-1.f)),0.f,15.f));
        o.residual[t.y]=ushort(r.x|(r.y<<4)|(r.z<<8)|(r.w<<12));
        o.tones[t.y]=count>0?ushort(((rgb.r>>3)<<11)|((rgb.g>>2)<<5)|(rgb.b>>3)):0;
    }
}

// Proof requests alone pay for this reduction. Every distance below is
// horizontal. A surface over the old sky must also have no closer live
// terrain (including the projected lake surface).
kernel void vistaEvidence(constant Frame& f [[buffer(0)]],constant float4& depthInfo [[buffer(1)]],
                     device atomic_uint* stats [[buffer(2)]],constant float4& chart [[buffer(3)]],
                     device float* ranges [[buffer(4)]],
                     constant float4* taps [[buffer(5)]],device const uint* medium [[buffer(6)]],
                     texture2d<float> farColor [[texture(0)]],
                     texture2d<float,access::read> raw [[texture(1)]],
                     texture2d<float,access::read> normal [[texture(2)]],
                     depth2d<float,access::read> projected [[texture(3)]],
                     texture2d<float> confidence [[texture(4)]],
                     depth2d<float,access::read> fieldDepth [[texture(5)]],
                     texture2d<uint,access::read> code [[texture(6)]],uint2 q [[thread_position_in_grid]]){
    if(any(q>=uint2(farColor.get_width(),farColor.get_height())))return;
    if(medium[1]!=0xffffffffu)return;
    float4 behind=farColor.read(q);
    float2 uv=(float2(q)+.5f)*f.sample.zw;
    if(uv.x<depthInfo.z||abs(behind.w)<=1.f)return;
    float seen=raw.read(q).w,kind=normal.read(q).w;
    float exact=clamp(depthInfo.x/(projected.read(q)+depthInfo.y),.001f,4096.f);
    float3 ray=rayVector(uv,f);
    float center=vistaCenterDepth(seen,exact,normal.read(q),ray,
             f.now.right.xyz*f.now.right.w,f.now.up.xyz*f.now.ahead.w,taps[0],taps[1]);
    float weight=vistaWeight(behind,center,kind,exact,ray,confidence,chart,farColor,q);
    if(center!=seen && weight>=.5f){
        float old=vistaWeight(behind,seen,kind,exact,ray,confidence,chart,farColor,q);
        if(old<.5f)atomic_fetch_add_explicit(stats+10,1u,memory_order_relaxed);
    }
    bool uncovered=seen>500.f&&(kind<1.f||exact>500.f);
    if(weight<.5f){
        if(uncovered)atomic_fetch_add_explicit(stats+5,1u,memory_order_relaxed);
        return;
    }
    atomic_fetch_add_explicit(stats,1u,memory_order_relaxed);
    if(!uncovered)return;
    atomic_fetch_add_explicit(stats+1,1u,memory_order_relaxed);
    float rawZ=fieldDepth.read(q);
    bool fallback=(f.counts.z&16u)&&rawZ>0.f&&rawZ<=1.00001e-6f;
    if(fallback)atomic_fetch_add_explicit(stats+6,1u,memory_order_relaxed);
    // The composited range is half precision. Recover the original
    // float depth of the far geometry for a block-scale distance test.
    float z=rawZ>0.f?clipNear/(fallback?rawZ*1.e6f:rawZ):abs(behind.w);
    if(abs(z-abs(behind.w))>max(.02f,.001f*z))z=abs(behind.w);
    // All coarse surfaces carry a nonzero thickness code. Only
    // measured solid faces have zero in the shared distant interval.
    uint m=code.read(q).x;
    bool detailed=fallback&&m&&!(m>>27);
    ranges[q.y*farColor.get_width()+q.x]=detailed?-z:z;
    float dist=z*length(ray.xz);
    if(detailed){
        atomic_fetch_add_explicit(stats+8,1u,memory_order_relaxed);
        atomic_fetch_max_explicit(stats+9,uint(dist),memory_order_relaxed);
    }
    if(dist>8000.f)atomic_fetch_add_explicit(stats+7,1u,memory_order_relaxed);
    if(dist>128.f)atomic_fetch_add_explicit(stats+2,1u,memory_order_relaxed);
    if(dist>2048.f)atomic_fetch_add_explicit(stats+3,1u,memory_order_relaxed);
    atomic_fetch_max_explicit(stats+4,uint(dist),memory_order_relaxed);
}

// Keep the real foreground untouched. The separate ray tree gets a
// constant number of triangles per page. Whole-triangle copies keep
// the winding and material of each hit.
kernel void vistaFillSlots(device const Record* src [[buffer(0)]],
                           device Record* dst [[buffer(1)]],
                           device const uint2* spans [[buffer(2)]],
                           uint i [[thread_position_in_grid]]){
    uint2 r=spans[i>>6];
    uint k=i&63u;
    if(!r.y){
        // If this page was active at build time leave its bounds
        // local. Collapse to a point in the last known triangle,
        // with zero area and no pigment, before refitting the AS.
        if(r.x==0xffffffffu){
            Record spot=Record{dst[3u*i].position,0u};
            dst[3u*i]=spot;dst[3u*i+1]=spot;dst[3u*i+2]=spot;
            return;
        }
        // Park unoccupied pages outside the finite ray domain in their
        // own subtree. Max distance from the eye is below 178 blocks
        // (60 surface + .875 shift + 32 bounce + 84 shadow + biases).
        // Nondegenerate triangles remain eligible for later refits.
        uint page=i>>6;
        float3 p=float3(float(page&127u)*2.f+float(k&7u)*.125f,512.f,
                        float(page>>7)*2.f+float(k>>3)*.125f);
        dst[3u*i]=Record{packed_float3(p),0u};
        dst[3u*i+1]=Record{packed_float3(p+float3(.0625f,0,0)),0u};
        dst[3u*i+2]=Record{packed_float3(p+float3(0,0,.0625f)),0u};
        return;
    }
    uint a=3u*(r.x+(k<r.y?k:k%r.y));
    dst[3u*i]=src[a];dst[3u*i+1]=src[a+1u];dst[3u*i+2]=src[a+2u];
}

// A proof can ask for a full second rendering of the recorded field.
// Compare both attachments in device memory and return only counts.
kernel void vistaVerifyField(texture2d<uint,access::read> a [[texture(0)]],
                             depth2d<float,access::read> da [[texture(1)]],
                             texture2d<uint,access::read> b [[texture(2)]],
                             depth2d<float,access::read> db [[texture(3)]],
                             device atomic_uint* counts [[buffer(0)]],
                             uint2 q [[thread_position_in_grid]]){
    if(any(q>=uint2(a.get_width(),a.get_height())))return;
    if(a.read(q).r!=b.read(q).r)atomic_fetch_add_explicit(counts,1u,memory_order_relaxed);
    if(as_type<uint>(da.read(q))!=as_type<uint>(db.read(q)))
        atomic_fetch_add_explicit(counts+1,1u,memory_order_relaxed);
    if((q.x&31u)==0u)atomic_fetch_add_explicit(counts+2,min(32u,a.get_width()-q.x),memory_order_relaxed);
}
