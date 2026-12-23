// A material is learned by agreement between a real submitted face and
// its occupied voxel. Atlas coordinates never leave the graphics queue.
// The next resource pack or atlas invalidates all of these associations.
struct PaletteSamples {atomic_uint used;uint reserved[3];Brush choices[256];};
inline uint pair16(float2 x) {
    uint2 p=uint2(round(saturate(x)*32768.f));
    return p.x|(p.y<<16);
}
inline float2 fromPair16(uint x){return float2(x&65535u,x>>16)*(1.f/32768.f);}
inline uint triplet(float3 rgb) {
    uint3 q=uint3(round(saturate(rgb)*255.f));
    return q.r<<16|q.g<<8|q.b;
}
inline float3 fromTriplet(uint rgb){return float3((rgb>>16)&255,(rgb>>8)&255,rgb&255)*(1.f/255.f);}
// The two sides of a submitted grass stem can disagree on texture
// orientation. Keep their bounds, color and offset only on the GPU,
// scoped to this atlas. A world key and height reject wrapped entries.
// Two directions per plane. A double-sided draw can have mirrored
// UV coordinates. Keep both so the last scheduled triangle cannot
// flip a sprite on each recalibration.
struct VistaPlacement {atomic_uint key,position,tint,extent,corner[8];};
static_assert(sizeof(VistaPlacement)==48,"placement array stride");
inline uint plantIndex(int2 p){return (uint(p.x)&511u)+((uint(p.y)&511u)<<9);}
inline uint plantAddress(int2 p){return (uint(p.x)&65535u)|(uint(p.y)<<16);}
inline uint plantSlot(uint id,uint type,uint tall,uint layer){
    if(id==15u)return 139u;
    return 128u+(id==7u?(tall>1u?9u+min(layer,1u):1u):clamp(type,2u,8u));
}
inline void measurePlant(float3 a,float3 c,float3 d,device const uchar* u,device const uchar* v,
                         device const uchar* w,constant Submission& b,constant Frame& f,
                         device const uint* ring,device PaletteSamples* samples,device VistaPlacement* placements){
    float3 lo=min(a,min(c,d)),hi=max(a,max(c,d));
    if(any(abs(hi-lo-float3(.9f,1.f,.9f))>.014f))return;
    float3 center=.5f*(lo+hi);
    float3 p=center+b.origin.xyz+f.now.eye.xyz;
    int3 cell=int3(floor(p.x),round(p.y-.5f),floor(p.z));
    uint run=vistaBlock(cell,f,ring);
    uint id=(run>>18)&63u,base=(run>>9)&511u,high=run&511u;
    bool reed=vistaReed(run);
    if(id!=7u&&id!=8u&&!reed)return;
    uint layer=uint(cell.y+64)-base;
    if(layer>(reed?0u:1u))return;
    float2 q=vbUV(u),r=vbUV(v),s=vbUV(w);
    float2 lower=min(q,min(r,s)),upper=max(q,max(r,s));
    if(any(upper-lower<=.00006f)||any(upper-lower>.13f))return;
    float2 mid=.5f*(lower+upper);
    uint orient=uint((q.x>mid.x)!=(a.x>center.x))|(uint((q.y>mid.y)!=(a.y<center.y))<<1);
    uint plane=uint((a.x>center.x)!=(a.z>center.z));
    device VistaPlacement& site=placements[plantIndex(cell.xz)];
    uint marker=pair16(lower)|((orient&1u)<<15)|((orient&2u)<<30);
    uint winding=uint(cross(c-a,d-a).z>0.f);
    atomic_store_explicit(&site.corner[4u*layer+2u*plane+winding],marker,memory_order_relaxed);
    if(!layer){
        float2 shift=p.xz-(float2(cell.xz)+.5f);
        uint2 dx=uint2(round(clamp(shift*240.f+60.f,0.f,120.f)));
        uint dy=uint(round(clamp((float(cell.y)+.5f-p.y)*510.f,0.f,255.f)));
        uint position=(1u<<31)|base|(dx.x<<9)|(dx.y<<16)|(dy<<23);
        float3 tint=(tintAt(u).rgb+tintAt(v).rgb+tintAt(w).rgb)/3.f;
        atomic_store_explicit(&site.extent,pair16(upper-lower),memory_order_relaxed);
        uint tag=(id<<25)|(uint(b.bounds.w==1u)<<24);
        atomic_store_explicit(&site.tint,triplet(tint)|tag,memory_order_relaxed);
        atomic_store_explicit(&site.position,position,memory_order_relaxed);
        atomic_store_explicit(&site.key,plantAddress(cell.xz),memory_order_relaxed);
    }
    uint slot=plantSlot(id,run>>24,high-base,layer);
    device PaletteSamples& vote=samples[slot];
    uint at=atomic_fetch_add_explicit(&vote.used,1u,memory_order_relaxed);
    if(at<256u)vote.choices[at]=Brush{pair16(lower),pair16(upper),0xffffffu,orient};
}
kernel void vistaSamples(device const uchar* vb [[buffer(0)]],device const uchar* ib [[buffer(1)]],
                          device PaletteSamples* samples [[buffer(2)]],constant Submission& b [[buffer(3)]],
                          constant Frame& f [[buffer(4)]],device const Fine* local [[buffer(5)]],
                          constant int4& region [[buffer(6)]],device const uchar* layers [[buffer(7)]],
                          device const uint* ring [[buffer(8)]],device VistaPlacement* placements [[buffer(9)]],
                          uint t [[thread_position_in_grid]]){
    if(t>=b.bounds.y/3||b.bounds.w==3)return;
    uint3 i=uint3(readIndex(ib,b,3*t),readIndex(ib,b,3*t+1),readIndex(ib,b,3*t+2));
    if(any(i>=b.bounds.x))return;
    device const uchar* src=vb+b.format.x;
    device const uchar* u=src+20*i.x;
    device const uchar* v=src+20*i.y;
    device const uchar* w=src+20*i.z;
    float3 a=vbPosition(u),c=vbPosition(v),d=vbPosition(w);
    float3 axis=cross(c-a,d-a);
    if(!all(isfinite(a+c+d))||any(abs(a)>32.f)||any(abs(c)>32.f)||any(abs(d)>32.f))return;
    if((f.counts.z&8192u)&&(b.bounds.w==2u||(abs(axis.x)>.75f&&abs(axis.z)>.75f))){
        measurePlant(a,c,d,u,v,w,b,f,ring,samples,placements);
        return;
    }
    if(abs(dot(axis,axis)-1.f)>.002f || max(max(abs(axis.x),abs(axis.y)),abs(axis.z))<.999f)return;
    int3 block=int3(floor(f.now.eye.xyz+b.origin.xyz+(a+c+d)/3.f-axis*.057f));
    int2 page=block.xz>>4;
    int j=pageIndex(page,region),tile=pageIndex(page,f.nearby);
    int xy=(block.x&15)+16*(block.z&15);
    uint k=0;
    // Most foliage in the outer chunks uses the opaque atlas
    // variant. Mixing its ballots with the close perforated variant
    // made the result depend on which side of the forest we entered.
    if(f.counts.z&1024u){
        int address=pageIndex(page,f.map);
        device const uint* volume=address>=0?vistaVolume(page,address,ring):nullptr;
        if(volume){
            uint run=volumeRun(volume,uint(xy),block.y+64);
            k=(run>>18)&63u;
            // Only upright trunks have end grain on their top.
            if((k==4u||k==11u||k==22u||k==32u)&&(run>>24))return;
        }
    }
    if(!k&&j>=0&&tile>=0&&local[tile].visible){
        int down=int(elevation(local[tile].t[xy]))-1-block.y;
        if(down>=0&&down<8)k=layers[8*(256*j+xy)+down];
    }
    if(k==0||k>63||k==6||k==7||k==8||k==9||k==10||k==14||k==23||b.bounds.w!=1u)return;
    if(axis.y<-.5f)return;
    float2 q0=vbUV(u),q1=vbUV(v),q2=vbUV(w);
    float2 lo=min(q0,min(q1,q2)),hi=max(q0,max(q1,q2));
    if(any((hi-lo)<=.00006f)||any((hi-lo)>.13f))return;
    uint slot=vistaSlot(k,axis.y>.5f);
    device PaletteSamples& vote=samples[slot];
    uint at=atomic_fetch_add_explicit(&vote.used,1u,memory_order_relaxed);
    if(at>=256u)return;
    float3 tint=(tintAt(u).rgb+tintAt(v).rgb+tintAt(w).rgb)/3.f;
    // Recover UV orientation from the real face. Normalize the opposite
    // walls to a common outward-facing convention before voting.
    float3 base=f.now.eye.xyz+b.origin.xyz-float3(block);
    float2 st[3];
    for(uint n=0;n<3;n++){
        float3 p=base+(n==0?a:n==1?c:d);
        st[n]=abs(axis.x)>.5f?float2(axis.x>0.f?1.f-p.z:p.z,1.f-p.y):
              abs(axis.z)>.5f?float2(axis.z>0.f?p.x:1.f-p.x,1.f-p.y):p.xz;
    }
    float2 du=(q1-q0)/(hi-lo),dv=(q2-q0)/(hi-lo);
    float2 e=st[1]-st[0],g=st[2]-st[0];
    float det=e.x*g.y-e.y*g.x;
    uint orient=0;
    if(abs(det)>.98f){
        float2 right=(g.y*du-e.y*dv)/det;
        float2 down=(e.x*dv-g.x*du)/det;
        bool flip=abs(right.y)>.5f;
        orient=(flip?4u:0u)|((flip?down.x:right.x)<0.f?1u:0u)|((flip?right.y:down.y)<0.f?2u:0u);
    }
    vote.choices[at]=Brush{pair16(lo),pair16(hi),triplet(tint),orient};
}
kernel void vistaResolve(device PaletteSamples* samples [[buffer(0)]],device Brush* palette [[buffer(1)]],
                          device Brush* airborne [[buffer(2)]],texture2d<float> atlas [[texture(0)]],
                          uint k [[thread_position_in_grid]]){
    device PaletteSamples& vote=samples[k];
    uint count=min(256u,atomic_load_explicit(&vote.used,memory_order_relaxed));
    if(count<4)return;
    // Boyer-Moore, followed by a real quorum check. Ignore multipart
    // shapes or ambiguous variants instead of guessing a texture slot.
    Brush b={0,0,0,0};
    int balance=0;
    for(uint i=0;i<count;i++){
        Brush c=vote.choices[i];
        if(balance==0)b=c;
        balance+=b.corner==c.corner&&b.opposite==c.opposite?1:-1;
    }
    uint n=0;
    uint turns[8]={};
    for(uint i=0;i<count;i++){
        Brush c=vote.choices[i];
        if(b.corner!=c.corner||b.opposite!=c.opposite)continue;
        n++;turns[c.votes&7u]++;
    }
    if(n*5u<count*3u||n<4u)return;
    uint orientation=0;
    for(uint i=1;i<8;i++)if(turns[i]>turns[orientation])orientation=i;
    if(turns[orientation]*5u<n*3u)orientation=0;
    // Tint already includes directional and corner occlusion. It
    // belongs to that vertex, never to all instances of this tile.
    b.votes=n|(orientation<<16);b.color=0xffffffu;
    palette[k]=b;
    // A sky-only encoder does not declare the game's atlas. Carry a
    // single premultiplied mean per voted surface on the GPU. The two
    // UV words are explicitly zero, and there is no image to replay.
    float2 start=fromPair16(b.corner),span=fromPair16(b.opposite)-start;
    constexpr sampler point(coord::normalized,address::clamp_to_edge,filter::nearest);
    float4 moment=0.f;
    for(uint i=0;i<256;i++){
        float2 uv=(float2(i&15u,i>>4)+.5f)*(1.f/16.f);
        float4 a=atlas.sample(point,start+uv*span,level(0));
        moment+=float4(a.rgb*a.a,a.a);
    }
    float3 average=moment.rgb/max(moment.a,1.e-5f);
    airborne[k]=Brush{0,0,triplet(average*fromTriplet(b.color)),0x80000000u|uint(round(moment.a*(255.f/256.f)))};
}
inline float4 brushColor(Brush b,float2 uv,float width,texture2d<float> atlas) {
    if(b.votes&0x80000000u)return float4(fromTriplet(b.color),float(b.votes&255u)/255.f);
    float2 a=fromPair16(b.corner),size=fromPair16(b.opposite)-a;
    float2 footprint=size*float2(atlas.get_width(),atlas.get_height());
    float levelOfDetail=clamp(log2(max(1.f,width*min(footprint.x,footprint.y))),0.f,3.f);
    // A trilinear sample includes a wider level than its fractional
    // footprint. Restrict each level independently, so the safe region
    // stays continuous as the camera crosses a mip boundary.
    constexpr sampler tap(coord::normalized,address::clamp_to_edge,filter::linear,mip_filter::nearest);
    levelOfDetail=min(levelOfDetail,min(float(atlas.get_num_mip_levels()-1u),
        floor(log2(max(1.f,min(footprint.x,footprint.y))))));
    float lo=floor(levelOfDetail),hi=ceil(levelOfDetail);
    float2 sizePixels=float2(atlas.get_width(),atlas.get_height());
    float2 start=a*sizePixels,lower=round(start),upper=round(start+footprint);
    float2 pixel=start+uv*footprint;
    float sizeOfPixel=width*max(footprint.x,footprint.y);
    // Same pixel kernel, tile bounds, subpixel ramp and mip interpolation
    // as blNormals. Never sample the neighboring sprite, even at a corner.
    if(any(floor(upper/exp2(hi))<=ceil(lower/exp2(hi)))){
        float2 margin=.5f/max(footprint,1.f);
        return atlas.sample(tap,a+clamp(uv,margin,1.f-margin)*size,level(0));
    }
    float4 sample=blockLevel(atlas,pixel,sizePixels,lower,upper,sizeOfPixel,lo);
    if(hi>lo)sample=mix(sample,blockLevel(atlas,pixel,sizePixels,lower,upper,sizeOfPixel,hi),levelOfDetail-lo);
    if(atlas.get_num_mip_levels()<2 && width>.095f){
        float2 margin=.52f/max(footprint,1.f);
        float2 step=min(float2(.213f),float2(.25f*width));
        float4 filtered=0.f;
        for(int i=0;i<4;i++){
            float2 st=clamp(uv+step*float2(i&1?1:-1,i&2?1:-1),margin,1.f-margin);
            filtered+=atlas.sample(tap,a+st*size,level(0));
        }
        sample=mix(sample,.25f*filtered,smoothstep(.095f,.195f,width));
    }
    sample.rgb*=fromTriplet(b.color);
    return sample;
}
// Use the same slot on both sides of the detailed mesh boundary.
// Match the species encoded in the survey, including small variations
// in the wall pigment. Unknown rock variants keep their own coloring.
inline uint surveySlot(uint m,float3 rgb) {
    uint k=(m>>16)&31u;
    if(k==5u){
        if(rgb.r>rgb.g&&rgb.b>rgb.g*.85f)return 21u;
        if(rgb.b>rgb.g*.62f)return 19u;
        if(rgb.r>rgb.g*.765f)return 18u;
        if(rgb.g<.49f&&rgb.r<.31f)return 20u;
    }
    if(k==4u&&rgb.r<.385f)return 22u;
    if(k==1u&&(abs(rgb.r-rgb.b)>.085f||rgb.g<.48f||rgb.g>.68f))return 23u;
    return k;
}
// Climate is the biome at the exposed voxel. These are untinted
// surface observations on the laboratory profile, before directional
// attenuation and corner occlusion. Use neutral light on other blocks.
inline float3 vistaTint(uint id,uint climate,bool top){
    if(id==2u&&top){
        switch(climate){
            case 4:return float3(121,190,90)/255.f;
            case 5:case 19:case 30:case 31:return float3(133,180,128)/255.f;
            case 7:return float3(131,175,105)/255.f;
            case 16:return float3(140,186,97)/255.f;
            case 25:return float3(123,166,108)/255.f;
            case 27:case 28:case 155:case 156:return float3(135,186,101)/255.f;
            case 29:case 157:return float3(85,126,57)/255.f;
            case 32:return float3(178,206,174)/255.f;
            case 44:return float3(140,183,115)/255.f;
            case 2:case 17:case 35:case 36:case 37:case 38:case 39:return float3(185,177,93)/255.f;
            case 21:case 22:case 23:return float3(88,196,69)/255.f;
            case 6:return float3(102,136,73)/255.f;
            default:return float3(133,183,103)/255.f;
        }
    }
    if(id==18u)return float3(128,167,85)/255.f;
    if(id==19u)return float3(96,153,96)/255.f;
    if(id==30u)return float3(156,164,65)/255.f;
    // Broadleaf samples in jungle biomes share the same warmer green.
    // Apply the biome before falling back to the species default, as
    // the same oak atlas entry can appear in a temperate forest too.
    if((id==5u||id==29u)&&(climate==21u||climate==22u||climate==23u||
                            climate==149u||climate==151u||climate==168u||climate==169u))
        return float3(65,180,24)/255.f;
    if(id==29u)return float3(67,182,37)/255.f;
    if(id==5u||id==20u){
        if(climate==5u||climate==25u)return float3(101,167,85)/255.f;
        if(climate==27u||climate==155u)return float3(103,170,60)/255.f;
        if(climate==6u)return float3(87,122,54)/255.f;
        return float3(90,174,49)/255.f;
    }
    return 1.f;
}
inline float3 materialBase(uint m,uint id,float2 uv){
    uint axis=(m>>21)&7u;
    bool top=axis==2u;
    switch(id){
        case 1:return float3(128,126,125)/255.f;
        case 2:{
            if(top)return float3(.579f);
            float trim=.175f+(wheat(floor(uv*16.f)*.72f)-.5f)*.23f;
            return uv.y>trim?float3(.52f,.376f,.269f):float3(.31f,.46f,.173f);
        }
        case 3:return float3(133,97,70)/255.f;
        case 4:return (top?float3(139,111,66):float3(112,86,50))/255.f;
        case 5:return float3(.517f);
        case 11:return (top?float3(196,182,139):float3(219,216,212))/255.f;
        case 13:return float3(222,208,165)/255.f;
        case 18:return float3(.478f);
        case 19:return float3(.43f);
        case 20:return float3(.557f);
        case 22:return (top?float3(104,79,45):float3(59,39,18))/255.f;
        case 24:return float3(132,127,127)/255.f;
        case 25:return float3(.65f);
        case 26:return float3(.44f);
        case 27:return float3(145,112,97)/255.f;
        case 28:return (top?float3(98,73,38):float3(124,90,59))/255.f;
        case 29:case 30:return float3(.53f);
        case 32:return (top?float3(68,46,20):float3(59,47,26))/255.f;
        default:return float3((m>>11)&31,(m>>5)&63,m&31)/float3(31,63,31);
    }
}
inline float3 vistaPaint(uint m,uint id,float3 world,float2 uv,float width,uint climate,
                         device const Brush* palette,device const Brush* means,texture2d<float> atlas){
    uint k=(m>>16)&31u,face=(m>>21)&7u;
    bool top=face==2u;
    if((k==4u||k==11u)&&climate>0u&&climate<3u){
        uint pole=climate==1u?0u:2u;
        top=(face>>1)==pole;
        if(!top){
            float across=pole==0u?world.x:world.z;
            float along=abs(faceNormal(m).y)>.5f?(pole==0u?world.z:world.x):world.y;
            uv=fract(float2(along,-across));
        }
    }
    uint slot=vistaSlot(id,top);
    Brush mean=means[slot];
    if(!mean.votes&&k!=2u&&k!=4u&&k!=11u){
        slot^=32u;mean=means[slot];
    }
    float3 tint=vistaTint(id,climate,top);
    float3 p=world-.02f*faceNormal(m);
    // Missing species can borrow just the texture contrast of a close
    // relative. Their measured tone and biome must stay their own.
    if(!mean.votes&&k==5u&&id!=21u){
        for(uint j=0;j<4;j++){
            uint similar=j==0?5u:j==1?20u:j==2?18u:19u;
            uint other=vistaSlot(similar,top);
            if(!means[other].votes)other^=32u;
            if(!means[other].votes)continue;
            slot=other;mean=means[slot];
            tint*=materialBase(m,id,uv)/max(.10f,fromTriplet(mean.color));
            break;
        }
    }
    if(!mean.votes){
        float fine=1.f-smoothstep(.046f,.247f,width);
        float3 rgb=materialBase(m,id,uv)*tint;
        return rgb*(1.f+(hash13(int3(floor(p)))-.5f)*.052f+
                    (hash13(int3(floor(p*16.f)))-.5f)*fine*.32f);
    }
    float3 center=fromTriplet(mean.color);
    float fade=smoothstep(.49f,.97f,width);
    if(atlas.get_width()<=1u||fade>=1.f)return center*tint;
    Brush b=palette[slot];
    if(!b.votes||(b.votes&0x80000000u))return center*tint;
    if(face==0u||face==5u)uv.x=1.f-uv.x;
    uint orientation=(b.votes>>16)&7u;
    if(orientation&4u)uv=uv.yx;
    if(orientation&1u)uv.x=1.f-uv.x;
    if(orientation&2u)uv.y=1.f-uv.y;
    float4 texel=brushColor(b,uv,width,atlas);
    return mix(texel.rgb,center,fade)*tint;
}
inline float3 terrainColor(uint m,uint id,float3 world,float2 uv,float width,
                           device const Brush* palette,device const Brush* means,texture2d<float> atlas){
    return vistaPaint(m,id,world,uv,width,256u,palette,means,atlas);
}
inline float3 surveyPigment(uint m,float3 p,float width,device const Brush* palette,
                            device const Brush* means,texture2d<float> atlas){
    uint k=(m>>16)&31u,face=(m>>21)&7u;
    if(k>5u&&k!=11u&&k!=13u)return lin565(m);
    float3 base=float3((m>>11)&31,(m>>5)&63,m&31)/float3(31,63,31);
    uint slot=surveySlot(m,base);
    float2 uv=vistaFaceUV(face,p);
    float3 rgb=terrainColor(m,slot,p,uv,width,palette,means,atlas);
    // Retain measured variation without reapplying the surveyed tint.
    rgb*=vistaFaceLight(k,face,.80f);
    rgb*=1.f+.061f*(hash13(int3(floor((p-.02f*faceNormal(m))*.25f)))-.5f);
    return rgb*rgb*(.78f+.22f*rgb);
}
fragment uint recordRelief(Raster in [[stage_in]],device const Brush* palette [[buffer(0)]],
                            device const Brush* means [[buffer(1)]],device const uint* ring [[buffer(2)]],
                            constant Frame& f [[buffer(3)]],texture2d<float> atlas [[texture(0)]]) {
    uint m=in.surface;
    float width=min(.98f,max(length(dfdx(in.uv)),length(dfdy(in.uv))));
    uint face=(m>>21)&7u,k=(m>>16)&31u;
    if((f.counts.z&8192u)&&(in.faceID&(1u<<31))){
        int2 cell=int2(floor(in.world.xz));
        device const uint* tile=vistaColumnPage(cell,f,ring);
        if(tile){
            uint stem=vistaStemRun(tile,vistaCell(cell));
            if(vistaReplaceCover(stem,cell,f)){
                int y=int(floor(in.world.y+.001f))+64;
                int low=int((stem>>9)&511u),high=int(stem&511u);
                if(face>=6u&&y>=low&&y<high)discard_fragment();
                // Ground under the measured card already has its own
                // atlas color. Do not bake a second flower into it.
                if(face==2u&&y==low)in.faceID&=~(1u<<31);
            }
        }
    }
    int3 b=int3(floor(in.world-.025f*faceNormal(m)));
    uint run=(face<6u&&(f.counts.z&1024u))?vistaBlock(b,f,ring):0u;
    if(k==15u&&(f.counts.z&8192u)&&vistaMeshReed(run,b.xz,f,ring))discard_fragment();
    uint id=run?((run>>18)&63u):(in.faceID&31u);
    float3 color=vistaPaint(m,id,in.world,in.uv,width,run?run>>24:256u,palette,means,atlas);
    float corners=run?vistaCorners(b,face,in.world,f,ring):min(in.ao,3.f);
    color*=vistaFaceLight(k,face,corners);
    uint ao=uint(clamp(round(max(0.f,in.ao-corners)*1.45f),0.f,7.f));
    return groundCover(in,(m&0xf8ff0000u)|dye(triplet(color))|(ao<<24));
}

// An observed page with a real face list must never also draw solid
// height-field walls through its trees. Other pages keep their LOD.
kernel void vistaMarkFaces(device const uchar* mask [[buffer(0)]],device Fine* local [[buffer(1)]],
                           uint i [[thread_position_in_grid]]){
    if(i>=6400u)return;
    uint status=local[i].visible;
    if(mask[i])local[i].visible=3u;
    else if(status==3u)local[i].visible=1u;
}
fragment uint recordMemory(Raster in [[stage_in]]) {
    // Each record already holds the measured reflectance of this face.
    // Geometry supplies the edge detail without reusing game textures.
    return in.surface;
}
