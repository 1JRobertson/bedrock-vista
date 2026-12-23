// Multilayer terrain beyond the original relief. Slots retain block
// identity separately from the projected color and the actual UV votes.
struct Brush {uint corner,opposite,color,votes;};
inline float3 terrainColor(uint m,uint id,float3 world,float2 uv,float width,
                           device const Brush* palette,device const Brush* means,texture2d<float> atlas);
inline uint triplet(float3 rgb);
constant uint strataInk[64]={
    0,0x01969291,0x0293be59,0x03916344,0x04715136,0x05619444,0x06348d94,0x0797c451,
    0x08ffdf8c,0x093cedfc,0x0aff8124,0x0bd9d6c8,0x0cf0f6fa,0x0dead396,0x0e777a74,0x0f80aa3a,
    0x10b38452,0x1190cbea,0x0591b340,0x053e7756,0x05467336,0x05f9a9b9,0x04543b2a,0x01908f89,
    0x01908f89,0x01d8d4c8,0x01525059,0x01ad7060,0x03ab753b,0x05468c3a,0x0593a44b,0x0dc96a3d,
    0x04453521,0x01878583,0x01a1a6b4,0x0ddfd2aa,0x0378563a,0x0cf0f6fa,0x1186abeb,0x025b783c,
    0x01c92e2a,0x01946f52,0x01d2cac0,0x01747671,0x01545459,0x01504b59,0x018a8684,0x0180807c,
    0x01d2b3a2,0x01a45727,0x01935a6c,0x01796e8d,0x01b98326,0x01676f34,0x01a04e4a,0x013b2923,
    0x01886558,0x01565858,0x01764856,0x014b3e5b,0x014d3324,0x014c522a,0x018e392b,0x012a1912
};
inline float3 vistaSceneNormal(uint m,float3 ray){
    uint side=(m>>21)&7u;
    if(side<6u)return faceNormal(m);
    float3 n=float3(.70710678f,0,side==6u?-.70710678f:.70710678f);
    return dot(n,ray)>0.f?-n:n;
}
inline uint vistaSlot(uint id,bool top){
    return (id&31u)+((id&32u)<<1)+(top?0u:32u);
}
inline float3 vistaPaint(uint m,uint id,float3 world,float2 uv,float width,uint climate,
                         device const Brush* palette,device const Brush* means,texture2d<float> atlas);
inline device const uint* vistaVolume(int2 page,int id,device const uint* ring){
    int slot=(page.x&63)+64*(page.y&63);
    device const uint* tile=ring+slot*4096;
    return tile[0]==uint(id+1)?tile:nullptr;
}
inline uint volumeRun(device const uint* tile,uint cell,int y) {
    uint ref=tile[260+cell],at=ref&4095u;
    for(uint i=0;i<(ref>>12);i++){
        uint run=tile[at+i];
        if(y>=int(run&511u))break;
        if(y>=int((run>>9)&511u))return run;
    }
    return 0u;
}
inline uint volumeMaterial(device const uint* tile,uint cell,int y){
    return (volumeRun(tile,cell,y)>>18)&63u;
}
inline device const uint* vistaColumnPage(int2 cell,constant Frame& f,device const uint* ring){
    int2 page=cell>>4;
    int addr=pageIndex(page,f.map);
    return addr>=0?vistaVolume(page,addr,ring):nullptr;
}
inline uint vistaCell(int2 cell){return uint(cell.x&15)+16u*uint(cell.y&15);}
inline uint vistaBlock(int3 b,constant Frame& f,device const uint* ring){
    device const uint* tile=vistaColumnPage(b.xz,f,ring);
    return tile?volumeRun(tile,vistaCell(b.xz),b.y+64):0u;
}
inline bool vistaReed(uint run){
    // A reed has metadata 3. Bamboo and cactus share its coarse
    // pigment but have independent, solid geometry.
    return (run>>18)==(15u|(3u<<6));
}
// The original face mesh and the moving page window share one
// visibility rule. Do not draw a second, differently positioned plant
// beneath its native cutout. Keep the original when the page is absent.
inline uint vistaStemRun(device const uint* tile,uint at){
    uint ref=tile[260+at],offset=ref&4095u;
    for(uint i=0;i<min(8u,ref>>12);i++){
        uint run=tile[offset+i],id=(run>>18)&63u;
        if(id==7u||id==8u||vistaReed(run))return run;
        if((strataInk[id]>>24)!=5u)break;
    }
    return 0u;
}
// Leave an overlap with the live plant meshes. The field is still
// clipped independently at 55 blocks. Only surveyed crossed plants can
// use the overlap, never hills, tree trunks, water or canopy.
constant float vistaCoverStart=32.f;
inline bool vistaCoverCard(uint m){
    uint k=(m>>16)&31u;
    return (m>>27)==1u&&(k==7u||k==8u)&&((m>>21)&7u)>=6u;
}
inline bool vistaReplaceCover(uint run,int2 cell,constant Frame& f){
    if(!run||vistaReed(run))return false;
    float3 base=float3(float(cell.x)+.5f,float((run>>9)&511u)-64.f,float(cell.y)+.5f);
    float3 view=base-f.now.eye.xyz;
    return dot(view,view)>=vistaCoverStart*vistaCoverStart&&dot(view.xz,view.xz)<255.f*255.f;
}
// The preserved mesh treated sugar cane as a closed pillar. Only
// replace one if its footprint has a known floor and the neighboring
// sides do not rely on that solid. The card draws the hidden floor.
inline bool vistaMeshReed(uint run,int2 cell,constant Frame& f,device const uint* ring){
    uint low=(run>>9)&511u,high=run&511u;
    if(!vistaReed(run)||!low||high<=low||high-low>4u)return false;
    float3 base=float3(float(cell.x)+.5f,float(low)-64.f,float(cell.y)+.5f);
    float3 view=base-f.now.eye.xyz;
    if(dot(view,view)<55.f*55.f||dot(view.xz,view.xz)>=255.f*255.f)return false;
    uint floorRun=vistaBlock(int3(cell.x,int(low)-65,cell.y),f,ring);
    uint ground=(floorRun>>18)&63u;
    if((floorRun&511u)!=low||(ground!=2u&&ground!=3u&&ground!=13u&&ground!=28u))return false;
    for(uint side=0;side<4;side++){
        int2 other=cell+(side<2u?int2(1,0):int2(0,1))*((side&1u)?1:-1);
        device const uint* tile=vistaColumnPage(other,f,ring);
        if(!tile)return false;
        uint ref=tile[260u+vistaCell(other)];
        for(uint i=0;i<(ref>>12);i++){
            uint r=tile[(ref&4095u)+i];
            if((r&511u)<=low)break;
            uint id=(r>>18)&63u;
            if(((r>>9)&511u)<high&&id!=7u&&id!=8u&&!vistaReed(r))return false;
        }
    }
    return true;
}
inline bool vistaOpaque(uint id){
    return id!=0u&&id!=6u&&id!=7u&&id!=8u&&id!=15u;
}
// The game culls against the eye. Sunlight can still hit a tree behind
// the eye. Project missing opaque intervals into the very same light
// space as the live blocks. Never sample a recycled ring slot by itself.
struct VistaSunGrid {
    float4 right, up;
    int4 first;
    uint solid[81], leaves[81];
};
vertex float4 vistaSunBlock(uint corner [[vertex_id]], uint i [[instance_id]],
                           constant Frame& f [[buffer(0)]],
                           constant VistaSunGrid& grid [[buffer(1)]],
                           device const uint* ring [[buffer(2)]]) {
    uint page = i >> 8, c = i & 255u;
    int2 chunk = grid.first.xy + int2(page % 9u, page / 9u);
    int2 cell = 16 * chunk + int2(c & 15u, c >> 4);
    device const uint* tile = vistaColumnPage(cell, f, ring);
    const float4 skip = float4(2, 2, 2, 1);
    if (!tile) return skip;
    uint ref = tile[260 + c];
    uint at = ref & 4095u, count = ref >> 12;
    // Keep air under a canopy. Stop at the first real gap instead of
    // extruding every crown to the ground. Water and crossed plants
    // do not contribute to opaque shadow depth.
    uint high = 0, low = 0;
    for (uint j = 0; j < count; ++j) {
        uint run = tile[at + j], id = (run >> 18) & 63u;
        if (!vistaOpaque(id)) {
            if (high) break;
            continue;
        }
        uint top = run & 511u;
        if (!high) {
            if (!top || top > 384u) return skip;
            uint drawn = (strataInk[id] >> 24) == 5u ? grid.leaves[page] : grid.solid[page];
            if (drawn & (1u << ((top - 1u) >> 4))) return skip;
            high = top;
        } else if (top != low) break;
        low = (run >> 9) & 511u;
        if (high - low >= 16u) break;
    }
    if (!high) return skip;
    // Only exposed sides can cast a shadow. Bound overdraw inside
    // adjoining columns and keep the cap even on a level plateau.
    int2 facing = select(int2(-1), int2(1), f.sun.xz >= 0.f);
    int2 a = cell + int2(facing.x, 0), b = cell + int2(0, facing.y);
    device const uint* ta = vistaColumnPage(a, f, ring);
    device const uint* tb = vistaColumnPage(b, f, ring);
    // The tallest neighbor can be a floating crown. Clip a side only
    // against solid material contiguous with its foot. Otherwise tree
    // trunks and cliff sides vanish when their game section is culled.
    uint ra = ta ? volumeRun(ta, vistaCell(a), int(low)) : 0u;
    uint rb = tb ? volumeRun(tb, vistaCell(b), int(low)) : 0u;
    uint ha = vistaOpaque((ra >> 18) & 63u) ? (ra & 511u) : 0u;
    uint hb = vistaOpaque((rb >> 18) & 63u) ? (rb & 511u) : 0u;
    low = min(high, max(max(low, high - min(16u, high)), min(ha, hb)));
    uint bits = corner ^ (facing.x < 0 ? 1u : 0u) ^ (facing.y < 0 ? 4u : 0u);
    float3 p = float3(float(cell.x) + float(bits & 1u), float(bits & 2u ? high : low) - 64.f,
                      float(cell.y) + float(bits >> 2)) - f.now.eye.xyz;
    return float4(dot(p, grid.right.xyz) + grid.right.w, dot(p, grid.up.xyz) + grid.up.w,
                  .5f - dot(p, f.sun.xyz) / 256.f, 1.f);
}

inline float vistaOccluder(int3 b,constant Frame& f,device const uint* ring){
    return float(vistaOpaque((vistaBlock(b,f,ring)>>18)&63u));
}
// At a vertex the game darkens its pigment for the adjacent occupied
// voxels on the outside of the face. Reconstruct all four vertices
// from the same eight neighbors. Interpolation is fixed in world space.
inline float4 vistaCornerWeights(int3 b,uint face,constant Frame& f,device const uint* ring){
    uint axis=face>>1;
    int3 u=0,v=0;
    u[(axis+1u)%3u]=1;v[(axis+2u)%3u]=1;
    int3 q=b+int3(faceNormal(face<<21));
    float l=vistaOccluder(q-u,f,ring),r=vistaOccluder(q+u,f,ring);
    float d=vistaOccluder(q-v,f,ring),a=vistaOccluder(q+v,f,ring);
    return float4(l,r,l,r)+float4(d,d,a,a)+
                  float4(vistaOccluder(q-u-v,f,ring),vistaOccluder(q+u-v,f,ring),
                         vistaOccluder(q-u+v,f,ring),vistaOccluder(q+u+v,f,ring));
}
inline float vistaCorners(int3 b,uint face,float3 p,constant Frame& f,device const uint* ring){
    float4 corner=vistaCornerWeights(b,face,f,ring);
    uint axis=face>>1;
    float3 parts=saturate(p-float3(b));
    float x=parts[(axis+1u)%3u],y=parts[(axis+2u)%3u];
    return mix(mix(corner.x,corner.y,x),mix(corner.z,corner.w,x),y);
}
inline float vistaFaceLight(uint kind,uint face,float corners){
    if(face>5u||kind==6u||kind==9u||kind==10u)return 1.f;
    float factor=face==2u?1.f:face<2u?.60f:face==3u?.50f:.80f;
    if(kind==5u){
        factor=face==2u?1.f:face<2u?.665f:face==3u?.58f:.833f;
        return factor*max(.22f,1.f-.17f*corners);
    }
    return factor*max(.20f,1.f-.20f*corners);
}
inline float2 vistaFaceUV(uint face,float3 p){
    return fract(face<2u?float2(p.z,-p.y):face<4u?p.xz:float2(p.x,-p.y));
}
inline float vistaFootprint(uint side,float3 dir,float t,constant Frame& f){
    float3 n=faceNormal(side<<21);
    float d=dot(n,dir);
    if(abs(d)<.0001f)return 1.f;
    float3 dx=f.now.right.xyz-dir*(dot(n,f.now.right.xyz)/d);
    float3 dy=f.now.up.xyz-dir*(dot(n,f.now.up.xyz)/d);
    return min(1.f,2.f*t*max(length(dx)*f.now.right.w*f.sample.z,length(dy)*f.now.ahead.w*f.sample.w));
}
// Do not pay for paint, filtering and eight occlusion lookups on a
// face that will be replaced by live geometry. Depth code 31 is free on
// non-water survey blocks. Keep identity and climate at full precision
// until the final lighting pass, avoiding an extra RGB565 conversion.
inline bool vistaDeferred(uint m){
    return (m>>27)==31u&&((m>>16)&31u)!=6u;
}
inline float3 vistaDeferredColor(uint m,float3 p,float3 ray,float t,constant Frame& f,
                                 device const uint* ring,device const Brush* palette,
                                 device const Brush* means,texture2d<float> atlas){
    uint face=(m>>21)&7u,k=(m>>16)&31u;
    uint id=m&63u,climate=(m>>6)&255u;
    float width=vistaFootprint(face,ray,t,f);
    uint original=(m&0x00ff0000u)|dye(strataInk[id]);
    float3 color=vistaPaint(original,id,p,vistaFaceUV(face,p),width,climate,palette,means,atlas);
    float detail=min(1.f-smoothstep(.37f,.91f,t*f.now.ahead.w*f.sample.w*2.f),
                     1.f-smoothstep(260.f,432.f,t*length(ray)));
    float corners=.86f;
    if(detail>0.f&&!(m&16384u)){
        int3 b=int3(floor(p-.02f*faceNormal(m)));
        corners=mix(corners,vistaCorners(b,face,p,f,ring),detail);
    }
    return color*vistaFaceLight(k,face,corners);
}

// See FarProfiles.h. Two disjoint intervals keep the opening under a
// tree when the full page falls outside the streaming window. Soil or
// a trunk below the gap must not inherit the color of the treetop.
inline uint2 vistaCompactRuns(uint value){
    uint top=value&511u;
    if(kind(value)!=5u){
        uint id=(value>>14)&63u,meta=(value>>20)&255u;
        return uint2(top|(id<<18)|(meta<<24),0u);
    }
    uint code=(value>>14)&7u;
    uint climate=(value>>17)&3u;
    uint meta=climate==1u?5u:climate==2u?27u:climate==3u?6u:0u;
    uint id=code==0u?5u:code<5u?code+17u:code+24u;
    uint base=top-min(top,1u+((value>>19)&7u));
    uint ground=base-min(base,(value>>22)&31u);
    uint soil=value>>27;
    uint under=ground?ground|(soil<<18)|((soil==2u?meta:0u)<<24):0u;
    return uint2(top|(base<<9)|(id<<18)|(meta<<24),under);
}
inline uint vistaUnderLayer(uint id,float drop,float span){
    if(drop<=span||id==6u)return id;
    if(id==2u||id==3u||id==28u||id==36u||id==39u)return drop<span+3.f?3u:1u;
    if(id==12u||id==37u)return drop<span+1.f?2u:drop<span+3.f?3u:1u;
    if(id==13u)return 35u;
    if(id==31u||id==24u||id==34u)return 1u;
    return id;
}
inline uint vistaBookRun(device const uint* book,uint index,constant Frame& f){
    if(!(f.counts.z&16384u))return book[index];
    device const uint* pool=book+book[0];
    uint pair=pool[index>>1u];
    return (pool-65536u)[(pair>>((index&1u)*16u))&65535u];
}
struct ColumnHit {float t;uint tag;};
inline ColumnHit vistaIntersectColumn(device const uint* tile,device const uint* book,uint cell,uint value,
                                     float entry,float leave,float3 ray,float invY,uint side,
                                     thread bool& inside,constant Frame& f){
    uint2 compact=0;
    uint first=0,count=0;
    if(tile){
        uint key=tile[260+cell];
        first=key&4095u;count=key>>12;
    }else if(book){
        uint key=book[1u+(value>>14)];
        first=key>>5;count=key&31u;
    }else{
        compact=vistaCompactRuns(value);
        count=compact.y?2u:1u;
    }
    float y=f.now.eye.y+64.f;
    float top=float(value&511u);
    float from=fma(ray.y,entry,y),to=fma(ray.y,leave,y);
    bool rising=ray.y>0.f;
    float lo=min(from,to),hi=max(from,to);
    float previous=entry;
    for(uint j=0;j<count;j++){
        uint i=rising?count-1-j:j;
        uint run=tile?tile[first+i]:book?vistaBookRun(book,first+i,f):(i==0u?compact.x:compact.y);
        uint id=(run>>18)&63u;
        float high=float(run&511u),low=float((run>>9)&511u);
        if(book){
            high=top-high;low=max(0.f,top-low);
        }else if(tile&&high>top)continue;
        uint variation=run>>24;
        if(id==6u)high-=.125f;
        if(id==37u)high-=1.f-.125f*float(clamp(variation,1u,8u));
        if((id==28u||id==3u)&&variation==1u)high-=.0625f;
        if(id==7u||id==8u)continue;
        // The card pass owns crossed cane, including its fade below
        // pixel resolution. Preserve the solid support under every
        // stalk and the legacy silhouette when that pass is absent.
        if(id==15u&&(f.counts.z&8192u)&&vistaReed(run)&&(tile||book)&&
           high-low<=4.f&&i+1u<count)continue;
        if(lo>high){if(!rising)break;continue;}
        if(hi<low){if(rising)break;continue;}
        float t=entry;
        uint face=side;
        if(!rising&&from>high){t=(high-y)*invY;face=2u;}
        if(rising&&from<low){t=(low-y)*invY;face=3u;}
        if(t>leave+.0001f)continue;
        t=clamp(t,entry,leave);
        if(inside&&t<=previous+.0001f&&face!=2u&&face!=3u){
            previous=min(leave,((rising?high:low)-y)*invY);
            continue;
        }
        if(!tile&&!book&&low==0.f&&face!=2u){
            float span=kind(value)==5u?1.f:float(value>>28);
            id=vistaUnderLayer(id,high-from,span);
        }
        uint ink=strataInk[id],kindID=ink>>24;
        if(kindID==6u)return ColumnHit{t,surface(dye(ink),6u,face,uint(clamp(round(high-low),1.f,31.f)))};
        // Count cover above a face, not the depth of a cliff.
        float shadow=kindID==5u?min(1.5f,.3f*max(0.f,top-high)):max(0.f,top-high);
        uint ao=uint(clamp(round(shadow*.20f+(face==3u?1.f:0.f)),0.f,7.f));
        uint style=id|(variation<<6)|(tile?0u:16384u);
        return ColumnHit{t,surface(style,kindID,face,31u)|(ao<<24)};
    }
    if(previous<leave-.0001f)inside=false;
    return ColumnHit{0.f,0u};
}
