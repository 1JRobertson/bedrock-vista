// A screen bin holds the earliest possible positive view depth of
// any column that can reach a pixel in the bin, plus a last exit.
// Trace the original 1×1 tops in this interval. Reconstruct depth from
// the hit, never from the bound used to find it.
#if HZ_CLIENT
struct ScreenVertex {float4 position [[position]];};
vertex ScreenVertex vistaSurfaceTriangle(uint i [[vertex_id]]){
    float2 uv=float2((i<<1)&2,i&2);
    return ScreenVertex{float4(uv*float2(2,-2)+float2(-1,1),0,1)};
}
#else
// One byte can reject the common range before doing a dependent
// palette read. Reserve two codes for sea level and the exact escape.
kernel void surfaceHeights(constant Frame& f [[buffer(0)]],device const Far* pages [[buffer(1)]],
                           device uchar* height [[buffer(2)]],uint i [[thread_position_in_grid]]){
    uint m=surfaceExact(i>>8,i&255u,f,pages);
    uint value=m&511u;
    uint code=kind(m)==6u?(value==127u?254u:255u):(value<254u?value:255u);
    height[i]=uchar(code);
}
#endif

inline bool detailedTile(int2 page,constant Frame& f,device const Fine* local){
    int i=detailPage(page,f);
    return i>=0&&(local[i].visible&3u)>=2;
}
struct SurfaceSample {
    uint tag [[color(0)]];
    float depth [[depth(any)]];
};
inline uint lookupTop(int2 p,constant Frame& f,device const Far* pages){
    int i=pageIndex(p>>4,f.map);
    return i<0?0u:surfaceExact(uint(i),uint((p.x&15)+16*(p.y&15)),f,pages);
}
#if HZ_CLIENT
// v4 directories store either a compact profile or legacy color.
// Direct overrides carry eight-word masks for raw colors and for
// changed crowns. The other cells keep their original stacks.
inline bool vistaCompactAt(uint index,uint cell,uint spec,constant Frame& f,device const Far* pages){
    if(!(f.counts.z&2048u))return false;
    if(!(spec&128u))return !(spec&64u);
    if(!(spec&64u))return false;
    device const uint* dir=surfaceDirectory(f,pages);
    return !(dir[dir[index*2]+256u+(cell>>5)]&(1u<<(cell&31u)));
}
inline device const uint* vistaStackBook(uint index,int2 page,uint cell,bool edited,
                                          constant Frame& f,device const Far* pages){
    if(!(f.counts.z&4096u))return nullptr;
    device const uint* data=surfaceDirectory(f,pages);
    if(edited&&(data[data[2*index]+264u+(cell>>5)]&(1u<<(cell&31u))))return nullptr;
    uint2 group=uint2(page-f.map.xy)>>5;
    uint d=2u*uint(f.map.z*f.map.w);
    uint table=d+4u+group.y*data[d+1]+group.x;
    return data+data[table];
}
#endif
inline SurfaceSample actualHit(uint value,int2 cell,uint side,float t,float3 dir,
                              constant Frame& f,device const Far* pages){
    float3 point=f.now.eye.xyz+t*dir;
    float pad=5.e-5f+1.8e-7f*abs(dir.y*t);
    uint other=0u;
    if(side!=2u){
        int2 behind=cell;
        int a=side>=4u?1:0;
        behind[a]+=(side&1u)?-1:1;
        other=lookupTop(behind,f,pages);
        // At long range two successive plane crossings can round to
        // the same float. A vertical face with a neighboring solid
        // directly in front is not exposed. The approaching ray then
        // entered that neighbor through the other side of the corner.
        if(other&&waterline(other)>point.y+pad){
            float along=point.xz[1-a];
            bool exchange=abs(along-round(along))<=.0001f+3.e-7f*abs(t);
#if HZ_CLIENT
            if(exchange&&(f.counts.z&2048u)&&kind(other)!=6u){
                int k=pageIndex(behind>>4,f.map);
                if(k>=0&&vistaCompactAt(uint(k),vistaCell(behind),surfaceDirectory(f,pages)[2*k+1],f,pages))
                    exchange=false;
            }
#endif
            if(exchange){
                cell=behind;value=other;
                side=(a==0?4u:0u)+uint(dir.xz[1-a]>=0.f);
                behind[1-a]+=(side&1u)?-1:1;
                other=lookupTop(behind,f,pages);
            }
        }
        // A face separating two columns of equal height is internal.
        // At a page seam the last bit of a plane intersection can
        // place the roof on either side, never on that hidden wall.
        if(dir.y<0.f&&other&&waterline(other)==waterline(value)&&
           abs(point.y-waterline(value))<=pad)side=2u;
    }
    // A measured pigment already contains the game's atlas and biome
    // tint. Depth code zero keeps it out of the survey palette lookup.
    bool observed=false;
#if HZ_CLIENT
    int index=pageIndex(cell>>4,f.map);
    observed=index>=0&&(surfaceDirectory(f,pages)[2*index+1]&128u)&&kind(value)!=6u;
#endif
    uint tag=surface((value>>14)&65535u,kind(value),side,observed?0u:1+3*(value>>30));
    if(side!=2u&&kind(value)!=6u){
        float lower=other?waterline(other):max(-64.f,elevation(value)-24.f);
        float drop=max(0.f,elevation(value)-point.y);
        float ao=1.25f*saturate(drop/max(.001f,elevation(value)-lower));
        tag=landscapeColor(Raster{float4(0),point,tag,ao,float2(0,drop),observed?32u:0u});
    }
    return SurfaceSample{tag,clipNear/max(t,clipNear)};
}

fragment SurfaceSample intersectSurface(ScreenVertex in [[stage_in]],uint foreground [[color(0)]],
                                       constant Frame& f [[buffer(0)]],
                                       device const Far* pages [[buffer(1)]],device const Fine* local [[buffer(2)]],
                                       device const uint* limits [[buffer(3)]]
#if HZ_CLIENT
                                       ,device const uint* ring [[buffer(4)]]
                                       ,constant float2& cameraZ [[buffer(5)]]
                                       ,texture2d<float,access::read> submitted [[texture(0)]]
                                       ,depth2d<float,access::read> front [[texture(1)]]
#else
                                       ,device const uchar* height [[buffer(4)]]
#endif
                                       ){
    if((f.counts.z&512u)&&foreground){discard_fragment();return SurfaceSample{0u,0.f};}
    float3 dir=rayVector((in.position.xy-f.sample.xy)*f.sample.zw,f);
    float3 eye=f.now.eye.xyz;
    uint2 pixel=uint2(in.position.xy);
#if HZ_CLIENT
    // Outside the relief, a field ray starts at 55 blocks. A nearer
    // reconstructed solid already owns this exact center in vistaDistant.
    // Leave a full block for the material comparison and depth rounding.
    // The clear, water, glass and every uncovered cutout still trace.
    if(cameraZ.x!=0.f&&!(f.counts.z&512u)){
        float layer=submitted.read(pixel).w;
        float z=cameraZ.x/(front.read(pixel)+cameraZ.y);
        if(layer>=1.f&&layer<3.f&&z>0.f&&z*length(dir)<54.f){
            discard_fragment();return SurfaceSample{0u,0.f};
        }
    }
#endif
    uint first=0xffffffffu,last=0xffffffffu;
    for(uint k=0;k<4;k++){
        uint bin=startBin(pixel,k);
        first=min(first,limits[bin]);
        last=min(last,limits[binCount+bin]);
    }
    float end=as_type<float>(~last);
    if(first==0xffffffffu){discard_fragment();return SurfaceSample{0u,0.f};}
    float minimum=clipNear;
#if HZ_CLIENT
    // Outside voxel relief the survey can put a canopy beside the
    // camera that is absent from the game. A hit rejected later by
    // vistaWeight would still occlude the entire skyline behind it.
    // Start beyond the near blend, in ray distance (not view depth).
    if(!(f.counts.z&512u))minimum=55.f/length(dir);
#endif
    float begin=max(as_type<float>(first),minimum);
    if(begin>end){discard_fragment();return SurfaceSample{0u,0.f};}
    int2 page=int2(floor((eye.xz+dir.xz*begin)/16.f));
    float2 inv=copysign(1.f/max(abs(dir.xz),float2(1.e-12f)),dir.xz);
    float invY=copysign(1.f/max(abs(dir.y),1.e-12f),dir.y);
    int2 high=int2(dir.xz>=0.f),forward=2*high-1;
    int2 home=int2(floor(eye.xz/16.f));
    uint axisX=uint(high.x),axisZ=4u+uint(high.y);
    // If the near cut falls inside a hill, do not invent a vertical
    // face on the cut itself. Resume on exit into open space.
    bool buried=minimum>clipNear&&begin==minimum;
    for(int p=0;p<=int(2.f*f.options.x+4.f);p++){
        int index=pageIndex(page,f.map);
        float2 range=float2(page-home);
        if(index<0||dot(range,range)>f.options.x*f.options.x)break;
        int2 base=page*16;
        float2 near=(float2(base+16*(1-high))-eye.xz)*inv;
        float2 far=(float2(base+16*high)-eye.xz)*inv;
        float start=max(minimum,max(near.x,near.y));
        float stop=min(far.x,far.y);
        uint bounds=pages[index].bounds;
        float peak=float((bounds>>9)&511u)-64.f;

        float early=min(start*dir.y,stop*dir.y)+eye.y;
        if(early>320.f&&dir.y>=0.f)break;
        if(bounds&&stop>=start&&early<=peak&&!detailedTile(page,f,local)){
#if HZ_CLIENT
            device const uint* volume=(f.counts.z&1024u)?vistaVolume(page,index,ring):nullptr;
#endif
            uint spec=surfaceDirectory(f,pages)[2*index+1];
            bool ocean=peak==63.f&&(bounds&511u)==127u&&kind(pages[index].peak)==6u&&(spec&32u);
            if(ocean)peak=62.875f;
            bool top=fma(start,dir.y,eye.y-peak)>0.f&&dir.y<0.f;
            float time=top?(peak-eye.y)*invY:start;
            uint side=top?2u:(near.x>near.y?axisX:axisZ);
            // Evaluate entry relative to the tile. Adding a large
            // world coordinate before floor() can move a point across
            // a corner and assign a face pointing along the wrong axis.
            float2 here=fma(dir.xz,float2(time),eye.xz-float2(base));
            int2 cell=base+clamp(int2(floor(here)),int2(0),int2(15));
            float2 lower=(float2(cell+1-high)-eye.xz)*inv;
            // At simultaneous cell and page crossings, rounding the
            // entry position can advance an extra cell. Test the
            // incoming cell first on any axis whose crossing time
            // is still pending. This closes touching diagonal walls.
            if(!top){
                int2 prev=cell-select(int2(0),forward,lower>=float2(time));
                cell=clamp(prev,base,base+15);
            }
            if(ocean&&early<=peak&&(!buried||top))
                return actualHit(pages[index].peak,cell,side,time,dir,f,pages);
            if(ocean&&fma(stop,dir.y,eye.y-peak)>0.f)buried=false;
            for(int k=0;k<32&&!ocean;k++){
                float2 exit=(float2(cell+high)-eye.xz)*inv;
                float leave=min(exit.x,exit.y);
                uint j=uint((cell.x&15)+16*(cell.y&15));
#if HZ_CLIENT
                // Read directly at gameplay resolution. This avoids
                // allocating a second height field inside the client.
                bool direct=(spec&128u)!=0;
                uint value=volume&&!direct?volume[4+j]:surfaceExact(uint(index),j,f,pages);
                bool usePage=volume!=nullptr;
                if(usePage&&direct){
                    uint original=volume[4+j];
                    usePage=(value&511u)==(original&511u)&&((kind(value)==6u)==(kind(original)==6u));
                    if(!usePage&&(value&511u)<(original&511u)){
                        // If a removed tree exposes an existing roof, use
                        // its actual underlying layers, clipped to that roof.
                        uint lower=volumeRun(volume,j,int(value&511u)-1);
                        uint id=(lower>>18)&63u;
                        usePage=(lower&511u)==(value&511u)&&id!=7u&&id!=8u&&
                                ((id==6u)==(kind(value)==6u))&&
                                ((strataInk[id]>>24)==5u)==(kind(value)==5u);
                    }
                }
                bool compact=!usePage&&kind(value)!=6u&&vistaCompactAt(uint(index),j,spec,f,pages);
                if((compact||usePage)&&leave>=time){
                    if(fma(dir.y,dir.y<0.f?leave:time,eye.y-elevation(value))<=0.f){
                        device const uint* book=compact?vistaStackBook(uint(index),page,j,direct,f,pages):nullptr;
                        ColumnHit contact=vistaIntersectColumn(usePage?volume:nullptr,book,j,value,time,leave,
                                                               dir,invY,side,buried,f);
                        if(contact.tag)return SurfaceSample{contact.tag,clipNear/max(contact.t,clipNear)};
                    }else if(leave>time)buried=false;
                    value=0u;
                }
                float surfaceY=waterline(value);
#else
                uint code=height[uint(index)*256u+j];
                float surfaceY=code==254u?62.875f:float(code)-64.f;
                if(code==255u)surfaceY=waterline(surfaceExact(uint(index),j,f,pages));
#endif
                // Subtract the roof first. When a nearly horizontal
                // ray just clears a block, adding its height to eye.y
                // can round it onto the roof before the true crossing.
                float delta=eye.y-surfaceY;
                if(leave>=time&&surfaceY> -64.f&&fma(dir.y,dir.y<0.f?leave:time,delta)<=0.f){
#if !HZ_CLIENT
                    uint value=surfaceExact(uint(index),j,f,pages);
#endif
                    bool wall=fma(dir.y,time,delta)<=0.f;
                    if(!buried||!wall)
                        return actualHit(value,cell,wall?side:2u,wall?time:(surfaceY-eye.y)*invY,dir,f,pages);
                    if(fma(dir.y,leave,delta)>0.f)buried=false;
                }else if(leave>time&&surfaceY> -64.f)buried=false;
                // Visit the shared corner in a fixed order, including
                // a zero-width interval. Advancing both coordinates
                // at once could slip between two touching solid blocks.
                if(leave>=stop&&!(exit.x==exit.y&&far.x>leave))break;
                time=leave;
                if(exit.x<=exit.y){cell.x+=forward.x;side=axisX;}
                else {cell.y+=forward.y;side=axisZ;}
            }
        }else if(stop>start)buried=false;
        if(stop>end)break;
        if(far.x<=far.y)page.x+=forward.x;
        else page.y+=forward.y;
    }
    discard_fragment();
    return SurfaceSample{0u,0.f};
}
