// Gather crossed grass, flowers and sugar cane over
// a small neighborhood of the streamed pages, then depth-test the
// cards against the traced land. The fixed near mesh owns its own plants.
// One thread can produce at most one instance, by construction.
struct VistaPlant {packed_float3 center;uint style;};
struct VistaPlantDraw {uint vertices;atomic_uint count;uint first,base;};
kernel void vistaVegetation(constant Frame& f [[buffer(0)]],
                            device const uint* ring [[buffer(1)]],
                            device VistaPlacement* placements [[buffer(2)]],
                            device VistaPlant* cards [[buffer(3)]],
                            device VistaPlantDraw* draw [[buffer(4)]],
                            device const Fine* local [[buffer(5)]],
                            device const Far* pages [[buffer(6)]],
                            uint2 q [[thread_position_in_grid]],uint2 size [[threads_per_grid]]){
    int2 cell=int2(floor(f.now.eye.xz))+int2(q)-int2(size>>1);
    int2 page=cell>>4;
    float2 delta=float2(cell)+.5f-f.now.eye.xz;
    float extent=dot(delta,delta);
    if(extent>float(size.x*size.x)*.25f)return;
    int address=pageIndex(page,f.map);
    device const uint* tile=address<0?nullptr:vistaVolume(page,address,ring);
    if(!tile)return;
    uint at=vistaCell(cell),run=vistaStemRun(tile,at);
    if(!run)return;
    uint id=(run>>18)&63u;
    bool reed=vistaReed(run),mesh=detailedTile(page,f,local);
    if(mesh&&!(reed?vistaMeshReed(run,cell,f,ring):vistaReplaceCover(run,cell,f)))return;
    uint base=(run>>9)&511u,roof=run&511u,height=min(roof-base,reed?4u:2u);
    if(!base||roof<=base||(reed&&roof-base>4u))return;
    uint spec=surfaceDirectory(f,pages)[2*address+1];
    if((spec&128u)&&((surfaceExact(uint(address),at,f,pages)^tile[4+at])&511u))return;
    float3 center=float3(float(cell.x)+.5f,float(base)-64.f,float(cell.y)+.5f);
    float3 view=center-f.now.eye.xyz;
    float3 pos=project(f.now,view);
    if(pos.z<=1.f||abs(pos.x)>pos.z+4.f||abs(pos.y)>pos.z+9.f)return;
    float width=2.f*f.now.ahead.w*pos.z*f.sample.w;
    float inner=reed?55.f:vistaCoverStart;
    if((width>(reed?.54f:.31f)&&!(mesh&&reed))||dot(view,view)<inner*inner)return;
    uint type=reed?(mesh?10u:9u):id==7u?1u:clamp(run>>24,2u,8u);
    device VistaPlacement& place=placements[plantIndex(cell)];
    uint where=atomic_load_explicit(&place.position,memory_order_relaxed);
    uint below=volumeRun(tile,at,int(base)-1);
    uint climate=((below>>18)&63u)==2u?below>>24:0u;
    float3 tint=reed?float3(.54f,.72f,.39f):id==7u?vistaTint(2u,climate,true):float3(1.f);
    uint pigment=atomic_load_explicit(&place.tint,memory_order_relaxed);
    bool measured=(where>>31)&&(where&511u)==base&&(pigment>>25)==id&&
       atomic_load_explicit(&place.key,memory_order_relaxed)==plantAddress(cell);
    if(measured){
        center.xz+=(float2((where>>9)&127u,(where>>16)&127u)-60.f)/240.f;
        if(!reed)center.y-=float((where>>23)&255u)/510.f;
        tint=fromTriplet(pigment);
    }else if(!reed){
        // Stable map-space offsets for as-yet unobserved vegetation.
        float variation=hash13(int3(cell,int(base)));
        center.xz+=(float2(variation,fract(variation*17.1f))-.5f)*.36f;
        if(id==7u)center.y-=variation*.25f;
    }
    uint opaque=measured?((pigment>>24)&1u):0u;
    uint style=type|((height-1u)<<4)|(uint(measured)<<6)|(opaque<<7)|(triplet(tint)<<8);
    uint slot=atomic_fetch_add_explicit(&draw->count,1u,memory_order_relaxed);
    cards[slot]=VistaPlant{packed_float3(center),style};
}

struct PlantVertex {
    float4 position [[position]];
    float3 world;
    float2 uv;
    uint style [[flat]],side [[flat]],site [[flat]],winding [[flat]];
    float pixel [[flat]];
};
vertex PlantVertex vistaStem(constant Frame& f [[buffer(0)]],
                            device const VistaPlant* cards [[buffer(1)]],
                            uint vertexID [[vertex_id]],uint index [[instance_id]]){
    VistaPlant plant=cards[index];
    float3 center=float3(plant.center);
    uint side=vertexID<6?6u:7u;
    uint corner=(0x0b64u>>((vertexID%6u)*2u))&3u;
    float2 st=float2(corner&1u,corner>>1);
    float height=1.f+float((plant.style>>4)&3u);
    float z=dot(center-f.now.eye.xyz,f.now.ahead.xyz);
    float pixel=max(.001f,2.f*f.now.ahead.w*z*f.sample.w);
    // Shrink the last few pixels of the card toward the support.
    if(vertexID>=12u){
        if((plant.style&15u)!=10u||f.now.eye.y<center.y)
            return PlantVertex{float4(0,0,-1,1),0.f,0.f,0u,0u,0u,0u,0.f};
        float3 ground=float3(floor(center.x)+st.x,center.y,floor(center.z)+st.y);
        return PlantVertex{clip(f,ground),ground,st,plant.style,2u,0u,0u,pixel};
    }
    bool reed=(plant.style&15u)>=9u;
    float amount=1.f-(reed?smoothstep(.37f,.54f,pixel):smoothstep(.202f,.305f,pixel));
    amount*=1.f-smoothstep(219.f,255.f,length(center.xz-f.now.eye.xz));
    // Introduce replacement geometry at its foot. At the inner limit
    // mesh grass is still present and receives normal near shading.
    if(!reed)amount*=smoothstep(vistaCoverStart,46.f,length(center-f.now.eye.xyz));
    float u=(st.x-.5f)*.90f;
    float3 p=center+float3(u,st.y*height*amount,side==6u?u:-u);
    // Match the game's half-precision local vertices at section edges.
    float2 origin=16.f*floor(center.xz/16.f);
    p.xz=origin+float2(half2(p.xz-origin));
    float2 eye=f.now.eye.xz-center.xz;
    uint winding=uint(eye.y+(side==6u?-eye.x:eye.x)>0.f);
    return PlantVertex{clip(f,p),p,float2(st.x,(1.f-st.y)*height),plant.style,side,
                       plantIndex(int2(floor(center.xz))),winding,pixel};
}

fragment uint vistaPetal(PlantVertex in [[stage_in]],device const Brush* palette [[buffer(0)]],
                          device VistaPlacement* placements [[buffer(1)]],
                          device const uint* ring [[buffer(2)]],constant Frame& f [[buffer(3)]],
                          texture2d<float> atlas [[texture(0)]]){
    // The image footprint of a vertical card changes as we turn.
    // Take derivatives before wrapping the second layer of a tall plant.
    float footprint=max(length(dfdx(in.uv)),length(dfdy(in.uv)));
    uint type=in.style&15u,height=((in.style>>4)&3u)+1u;
    if(in.side==2u){
        int3 support=int3(floor(in.world-float3(0,.025f,0)));
        uint run=vistaBlock(support,f,ring),id=(run>>18)&63u;
        if(!id)discard_fragment();
        return surface(id|((run>>24)<<6),strataInk[id]>>24,2u,31u);
    }
    bool reed=type>=9u;
    uint k=reed?15u:type==1u?7u:8u;
    uint layer=height-1u-min(uint(in.uv.y),height-1u);
    uint slot=plantSlot(k,type,height,layer);
    Brush b=palette[slot];
    float2 uv=float2(in.uv.x,fract(in.uv.y));
    // Reserve one non-water depth code for cards drawn over a verified
    // supporting block. The ordinary relief and reeds never carry it.
    uint m=surface(0u,k,in.side,reed?0u:1u);
    if(in.style&64u){
        device VistaPlacement& place=placements[in.site];
        uint index=(reed?0u:4u*layer)+2u*(in.side-6u)+in.winding;
        uint marker=atomic_load_explicit(&place.corner[index],memory_order_relaxed);
        if(!marker)marker=atomic_load_explicit(&place.corner[index^1u],memory_order_relaxed);
        uint extent=atomic_load_explicit(&place.extent,memory_order_relaxed);
        uint lo=marker&0x7fff7fffu;
        uint hi=lo+extent;
        if(marker&&extent&&!(hi&0x80008000u)){
            uint flags=((marker>>15)&1u)|((marker>>30)&2u);
            b=Brush{lo,hi,0xffffffu,1u|(flags<<16)};
        }
    }
    if(!b.votes){
        if(reed){
            float x=fract(uv.x*4.f);
            if(x<.17f||x>.83f)discard_fragment();
            float light=.74f+.18f*x+.08f*step(.75f,fract(uv.y*3.f));
            return m|dye(triplet(light*fromTriplet(in.style>>8)));
        }
        uint coverage=(1u<<31)|(type<<5)|(uint(round(in.pixel*4096.f))<<10);
        return groundCover(Raster{in.position,in.world,m,0.f,uv,coverage},m);
    }
    uint orientation=b.votes>>16;
    if(orientation&1u)uv.x=1.f-uv.x;
    if(orientation&2u)uv.y=1.f-uv.y;
    // Use the same projected footprint as the cutout pass. Clamping
    // each mip still keeps an edge-on card inside its own atlas tile.
    float4 tap=brushColor(b,uv,clamp(footprint,.001f,1.f),atlas);
    // Grass is a cutout even if the learned triangle came from a
    // distant opaque batch. Never fill a blade's transparent surround.
    if((!reed||!(in.style&128u))&&tap.a<.5f)discard_fragment();
    float3 rgb=tap.rgb*fromTriplet(in.style>>8);
    return m|dye(triplet(rgb));
}
