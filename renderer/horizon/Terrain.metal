#include <metal_stdlib>
#if HZ_RAYS
#include <metal_raytracing>
#endif
using namespace metal;
struct HView {
    float4 eye;     // eye.w = time
    float4 ahead;   // ahead.w and right.w are the half-angle tangents
    float4 right;
    float4 up;      // up.w = exposure
};
struct Frame {
    HView now,prev;
    int4 map,nearby;
    float4 sun;       // w = angular radius
    float4 climate;   // rain, haze density, cloud cover, sun elevation
    float4 sample;    // jitter in pixels, inverse raster dimensions
    float4 options;   // radius in chunks, lod scale, ray reach, history valid
    uint4 counts;     // sequence, detailed lighting, diagnostics, focus
    float4 transit;   // camera - event origin, 4 + angular position, or zero if disabled
};
// Native and game fields both put one eight-byte entry per page first.
// Their middle levels have different extents and share the same stride.
struct Far {uint peak,bounds;};
struct Fine {uint t[320];uint visible;};
struct MeshVertex {packed_float3 p;uint color,bits;};
struct DrawArgs {uint indexCount;atomic_uint instances;uint indexStart;int vertexOffset;uint startInstance;};
struct Band {uint start,limit,level,compact;};
constant float clipNear=.12f;
// In a combined replay only, observations from behind the client's
// measured geometry occupy a second reverse-depth interval.
inline bool backgroundDepth(float z,constant Frame &f){
    return (f.counts.z&32u)&&z<=1.f/262144.f;
}
inline float sceneDepth(float z,constant Frame &f){
    return backgroundDepth(z,f)?z*262144.f:z;
}
inline int pageIndex(int2 p,int4 grid) {
    int2 cell=p-grid.xy;
    return any(cell<0)||any(cell>=grid.zw)?-1:cell.y*grid.z+cell.x;
}
inline float elevation(uint word) {return float(word&511)-64.f;}
inline uint kind(uint word){return (word>>9)&31;}
inline float3 project(HView v,float3 delta) {
    return float3(dot(delta,v.right.xyz)/v.right.w,dot(delta,v.up.xyz)/v.ahead.w,dot(delta,v.ahead.xyz));
}
inline float4 clip(constant Frame& f,float3 world) {
    float3 q=project(f.now,world-f.now.eye.xyz);
    return float4(q.xy+q.z*f.sample.xy*f.sample.zw*float2(2.f,-2.f),clipNear,q.z);
}
inline int lodFor(float distance,constant Frame& f) {
    float d=distance/f.options.y;
    return d<172.f?0:d<396.f?1:d<824.f?2:d<1808.f?3:4;
}
#if HZ_CLIENT
inline int midIndex(int2 page,constant Frame& f){
    int2 origin=f.nearby.xy+(f.nearby.zw-HZ_MID_SPAN)/2;
    return pageIndex(page,int4(origin,HZ_MID_SPAN,HZ_MID_SPAN));
}
#endif
inline float2 patchCenter(constant Frame& f) {
    int2 offset=f.nearby.zw/2;
#if !HZ_CLIENT
    if(f.counts.z&128u)offset=int2(f.counts.w>>16,f.counts.w&65535u)-1;
#endif
    return float2(f.nearby.xy+offset)*16.f+8.f;
}
inline int detailPage(int2 page,constant Frame& f){
#if !HZ_CLIENT
    int slope=as_type<int>(f.counts.z)>>16;
    if(slope){
        int major=f.nearby.z>f.nearby.w?0:1;
        int start=f.nearby[major],u=page[major]-start;
        if(u<0||u>=f.nearby[major+2])return -1;
        int relative=u-int(major==0?f.counts.w>>16:f.counts.w&65535u)+1;
        int steps=int(abs(relative));
        int d=clamp(2*(steps-26),0,steps);
        page[1-major]-=(((relative<0?-d:d)*slope)+512)>>10;
    }
#endif
    return pageIndex(page,f.nearby);
}
inline device const uint* surfaceDirectory(constant Frame& f,device const Far* pages){
    // Vista keeps only the two-word summit prefix alongside the
    // dictionaries. Its middle levels remain in the original field.
#if HZ_CLIENT
    return (device const uint*)pages+2u*uint(f.map.z*f.map.w);
#else
    return (device const uint*)pages+22u*uint(f.map.z*f.map.w);
#endif
}
inline uint surfaceExact(uint tile,uint cell,constant Frame& f,device const Far* pages){
    device const uint* data=surfaceDirectory(f,pages);
    uint start=data[2u*tile];
    if(!start)return 0;
    uint spec=data[2u*tile+1u],bits=spec&15u;
#if HZ_CLIENT
    if(spec&128u)return data[start+cell];
#endif
    uint pos=cell*bits,shift=pos&31u;
    uint q=start+(pos>>5);
    uint code=data[q]>>shift;
    if(shift+bits>32u)code|=data[q+1u]<<(32u-shift);
    code=min(code&((1u<<bits)-1u),(spec>>8)&255u);
    uint palette=start+8u*bits;
#if HZ_CLIENT
    // The optional Vista v7 field packs plateaus relative to their
    // lowest elevation. Legacy tiles still use the unmodified palette.
    if((f.counts.z&16384u)&&!(spec&64u)&&(spec>>29)){
        uint width=14u+2u*(spec>>29),h=(spec>>25)&15u;
        uint bit=code*width,index=palette+(bit>>5),delta=bit&31u;
        uint word=data[index]>>delta;
        if(delta+width>32u)word|=data[index+1u]<<(32u-delta);
        word&=(1u<<width)-1u;
        uint y=((spec>>16)&511u)+(word&((1u<<h)-1u));
        return y|((word>>h)<<9);
    }
#endif
    return data[palette+code];
}
inline int selectLOD(int2 page,constant Frame& f,device const Fine* local) {
    int i=detailPage(page,f);
    // Unlike surveyed voxels, observed triangles are one-sided. In that
    // mode a measured height fallback is allowed behind every real face.
    uint available=i>=0?local[i].visible:0u;
    if((available&3u)>=2&&!(f.counts.z&16u))return -1;
    // A telescope spends its vertex budget at the subject. Culling and
    // depth still use the observer, including intervening ridges.
    float2 center=f.counts.w>0?patchCenter(f):f.now.eye.xz;
    float2 point=float2(page)*16.f+8.f;
    int level=lodFor(length(point-center),f);
#if !HZ_CLIENT
    if(f.counts.z&128u){
        // At the optical axis a pixel covers 2 z tan(fovy/2) / h
        // blocks. Use horizontal range as a conservative proxy for
        // z on the high, almost level approach. Keep the subject LOD.
        float footprint=length(point-f.now.eye.xz)*2.f*f.now.ahead.w*f.sample.w;
        if(available&4u)return 4;
        level=min(level,lodFor(footprint*512.f,f));
        // Spend the saved detail at wet/dry boundaries. Never spread
        // a dry cap across a patch of water wider than a pixel.
        if((available&8u)&&footprint<.82f)level=0;
    }
#endif
#if HZ_CLIENT
    if(level<4&&midIndex(page,f)<0)return 4;
#endif
    return !available?max(level,2):level;
}
inline uint material(int2 p,int lod,constant Frame& f,device const Far* pages,device const Fine* local) {
    int2 page=p>>4;
    int tile=pageIndex(page,f.map);
    if(tile<0)return 0;
    int fine=detailPage(page,f);
    if(lod<2 && (fine<0||local[fine].visible==0))lod=2;
    int2 unit=(p&15)>>lod;
    uint index=uint(unit.x+unit.y*(16>>lod));
    if(lod<2)return local[fine].t[(lod==0?0:256)+index];
    if(lod==4)return pages[tile].peak;
#if HZ_CLIENT
    int mid=midIndex(page,f);
    if(mid<0)return pages[tile].peak;
#else
    int mid=tile;
#endif
    device const uint* samples=(device const uint*)(pages+f.map.z*f.map.w);
    return samples[mid*20+(lod==2?0:16)+index];
}
// A coarse cell has a roof and up to two walls. Compute the lower
// edge identically when testing coverage and when generating vertices.
inline float waterline(uint m){return elevation(m)-(kind(m)==6?.125f:0.f);}
inline float wallBottom(int2 base,int a,bool high,int lod,float y,constant Frame& f,
                        device const Far* pages,device const Fine* local){
    int2 neighbor=base;
    neighbor[a]+=high?(1<<lod):-1;
    int other=lod;
    if(any((neighbor>>4)!=(base>>4)))other=selectLOD(neighbor>>4,f,local);
    if(other==lod){
        uint next=material(neighbor,lod,f,pages,local);
        return next?min(y,waterline(next)):((f.counts.z&16u)?y:max(-64.f,y-24.f));
    }
    int n=pageIndex(neighbor>>4,f.map);
    float low=n>=0?elevation(pages[n].bounds)-1.f:-64.f;
    if((f.counts.z&16u)&&(n<0||!pages[n].bounds))low=y;
    return min(y,low);
}
// This pass is single-sample, including when the game uses MSAA. A
// face must intersect a pixel center along BOTH screen axes. Bound a
// projected ratio A/B around its value c at the face center using
// abs(A-c*B)/min(B) over the box. The cancellation in A-c*B matters
// for nearly horizontal faces. The bound includes projection jitter.
inline bool samplesFace(float3 relative,float3 ext,constant Frame& f){
    float3 front=f.now.ahead.xyz;
    float z=dot(front,relative);
    float nearZ=z-dot(abs(front),ext);
    if(nearZ<64.f||any(abs(f.now.eye.xz)>262144.f))return true;
    bool magnified=(f.counts.z&128u)!=0u;
    if(!magnified&&f.now.ahead.w<.052f)return true;
    float3 right=f.now.right.xyz,up=f.now.up.xyz;
    float2 ratio=float2(dot(right,relative),dot(up,relative))/z;
    float2 radius=float2(dot(abs(right-ratio.x*front),ext),dot(abs(up-ratio.y*front),ext))/nearZ;
    float2 halfSize=.5f/f.sample.zw;
    float2 scale=halfSize/float2(f.now.right.w,f.now.ahead.w);
    float2 screen=halfSize+scale*ratio*float2(1.f,-1.f)+f.sample.xy;
    // Include fixed-point raster precision and floating-point error.
    // With a very narrow lens, even the last few bits of the dot
    // products are magnified. Bound that angular error *per axis*.
    // At extreme scales the half-pixel limit naturally disables this
    // rejection. A face entirely outside the viewport still cannot hit.
    float2 pad=float2(.0625f);
    if(magnified){
        pad=max(pad,.012f+scale*(1.5e-6f*length(relative)/nearZ));
        if(any(abs(screen-halfSize)>halfSize+radius*scale+pad))return false;
    }
    return all(abs(fract(screen)-.5f)<=radius*scale+pad);
}
inline uint outerFaces(int2 page,constant Frame& f,device const Far* pages,device const Fine* local){
    int2 base=page*16;
    uint value=material(base,4,f,pages,local);
    if(!value)return 0;
    float y=waterline(value);
    float3 center=float3(float(base.x)+8.f,y,float(base.y)+8.f)-f.now.eye.xyz;
    uint mask=samplesFace(center,float3(8.f,0.f,8.f),f)?1u:0u;
    for(int a=0;a<2;a++){
        bool high=center[2*a]<0.f;
        float low=wallBottom(base,a,high,4,y,f,pages,local);
        if(low>=y)continue;
        float3 face=center,ext=float3(8.f,.5f*(y-low),8.f);
        face[2*a]+=high?8.f:-8.f;
        face.y-=ext.y;ext[2*a]=0.f;
        if(samplesFace(face,ext,f))mask|=2u<<a;
    }
    return mask;
}
// Each level is 4× coarser in each dimension. The fixed pitch also
// covers a 4096×2400 target. Depth is positive, so complementing
// its bits lets a second atomic minimum keep the latest exit.
constant uint binCount=1024u*1200u+256u*300u+64u*75u+16u*19u;
inline uint startBin(uint2 pixel,uint k){
    uint2 p=pixel>>uint2(2u+k*2u,1u+k*2u);
    return (k==0u?0u:k==1u?1228800u:k==2u?1305600u:1310400u)+
           (p.y<<(10u-2u*k))+p.x;
}
inline void markStart(constant Frame& f,device const Far* pages,device atomic_uint* limits,
                      int2 page,uint bounds){
    // Account for both the top and the two possible walls. The lower
    // bound includes the adjacent height, even at a discontinuity.
    uint low=bounds&511u;
    for(int axis=0;axis<2;axis++){
        int2 other=page;
        other[axis]+=f.now.eye.xz[axis]>float(page[axis]*16+8)?1:-1;
        int near=pageIndex(other,f.map);
        if(near<0)low=0;
        else low=min(low,pages[near].bounds&511u);
    }
    float bottom=float(low)-65.f,upper=float((bounds>>9)&511u)-63.90f;
    float3 center=float3(float(page.x)*16.f+8.f,.5f*(bottom+upper),float(page.y)*16.f+8.f)-f.now.eye.xyz;
    float3 ext=float3(8.01f,.5f*(upper-bottom),8.01f);
    float3 q=project(f.now,center);
    q.y=-q.y;
    float2 w=float2(dot(abs(f.now.right.xyz),ext)/f.now.right.w,dot(abs(f.now.up.xyz),ext)/f.now.ahead.w);
    float r=dot(abs(f.now.ahead.xyz),ext);
    if(q.z+r<clipNear)return;
    float a=max(clipNear,q.z-r-.025f),b=q.z+r+.025f;
    float2 zlo=select(float2(a),float2(b),q.xy>w);
    float2 zhi=select(float2(b),float2(a),q.xy> -w);
    float2 size=round(1.f/f.sample.zw);
    float2 origin=.5f*size+f.sample.xy;
    float2 left=origin+.5f*size*(q.xy-w)/zlo-.0625f;
    float2 right=origin+.5f*size*(q.xy+w)/zhi+.0625f;
    uint2 lo=uint2(clamp(ceil(left-.5f),0.f,size));
    int2 hi=int2(clamp(floor(right-.5f),-1.f,size-1.f));
    if(any(hi<int2(lo)))return;
    float2 extent=float2(hi-int2(lo))*float2(0.25f,0.50000f);
    float span=max(extent.x,extent.y);
    uint k=span<=24.f?0u:span<=96.f?1u:span<=384.f?2u:3u;
    uint first=startBin(lo,k),last=startBin(uint2(hi),k),pitch=1024u>>(2u*k);
    uint width=(last-first)&(pitch-1u);
    for(uint row=first;row<=last;row+=pitch)
        for(uint dx=0;dx<=width;dx++){
            atomic_fetch_min_explicit(limits+row+dx,as_type<uint>(a),memory_order_relaxed);
            atomic_fetch_min_explicit(limits+binCount+row+dx,~as_type<uint>(b),memory_order_relaxed);
        }
}
kernel void visiblePages(constant Frame& f [[buffer(0)]],device const Far* pages [[buffer(1)]],
                         device const Fine* local [[buffer(2)]],device uint* list [[buffer(3)]],
                         device DrawArgs* args [[buffer(4)]],constant Band* bands [[buffer(5)]],
#if HZ_CLIENT
                         device const uint* precisePages [[buffer(6)]],
#else
                         device atomic_uint* limits [[buffer(6)]],
#endif
                         uint ix [[thread_position_in_grid]]) {
    if(ix>=uint(f.map.z*f.map.w))return;
    uint bounds=pages[ix].bounds;
    if(!bounds)return;
#if HZ_CLIENT
    if((f.counts.z&64u)&&(precisePages[ix>>5]&(1u<<(ix&31u))))return;
#endif
    int2 page=f.map.xy+int2(ix%uint(f.map.z),ix/uint(f.map.z));
    float2 delta=float2(page)-floor(f.now.eye.xz/16.f);
    if(dot(delta,delta)>f.options.x*f.options.x)return;
    // A plateau whose whole roof is above the frustum can still
    // completely hide a building. Side walls descend to the adjacent
    // column, potentially as far as the bottom of an LOD skirt. Use
    // separate axial extents so this does not inflate the lateral test.
    float lo=-65.f,hi=float((bounds>>9)&511)-64.f;
    float3 center=float3(float(page.x)*16.f+8.f,.5f*(lo+hi),float(page.y)*16.f+8.f)-f.now.eye.xyz;
    float3 ext=float3(8.25f,.5f*(hi-lo)+.25f,8.25f);
    float3 pos=project(f.now,center);
    float reach=pos.z+dot(abs(f.now.ahead.xyz),ext);
    float2 tanHalf=float2(f.now.right.w,f.now.ahead.w);
    float2 span=float2(dot(abs(f.now.right.xyz),ext),dot(abs(f.now.up.xyz),ext))/tanHalf;
    if(reach<clipNear||any(abs(pos.xy)>reach*(1.f+2.f*f.sample.zw)+span))return;
    if(f.counts.z&256u){
        int index=detailPage(page,f);
        if(index>=0&&(local[index].visible&3u)>=2u)return;
#if HZ_CLIENT
        // Exact fixed fields bind the screen intervals in place of
        // the unused coarse draw list. The remote mask stays separate.
        markStart(f,pages,(device atomic_uint*)list,page,bounds);
#else
        markStart(f,pages,limits,page,bounds);
        uint total=simd_sum(1u);
        if(simd_is_first())atomic_fetch_add_explicit(&args[0].instances,total,memory_order_relaxed);
#endif
        return;
    }
    int level=selectLOD(page,f,local);
    if(level<0)return;
    if(level==4&&bands[4].compact){
        uint mask=outerFaces(page,f,pages,local);
        uint count=popcount(mask);
        // Reserve contiguous space for the active lanes together.
        uint total=simd_sum(count);
        uint offset=simd_prefix_exclusive_sum(count);
        uint base=0;
#if !HZ_CLIENT
        uint seen=simd_sum(uint(mask!=0));
#endif
        if(simd_is_first()&&total){
            base=atomic_fetch_add_explicit(&args[4].instances,total,memory_order_relaxed);
#if !HZ_CLIENT
            atomic_fetch_add_explicit(&args[6].instances,seen,memory_order_relaxed);
#endif
        }
        uint cursor=bands[4].start+simd_broadcast_first(base)+offset;
        // At most 2081² addresses, so three distinct sides always fit.
        for(uint side=0;side<3;side++)if(mask&(1u<<side))list[cursor++]=(ix<<2)|side;
        return;
    }
    // Each bucket has a conservative geometric upper bound. Indirect
    // arguments are produced by this dispatch, never read back to draw.
    uint slot=atomic_fetch_add_explicit(&args[level].instances,1u,memory_order_relaxed);
    if(slot<bands[level].limit)list[bands[level].start+slot]=ix;
}
#if !HZ_CLIENT
// Only a magnified native view expands the close and middle levels
// here. The ordinary map renderer and the client's buffer layout stay
// independent. Every cell keeps its original vertices and materials.
kernel void lensWork(device DrawArgs* args [[buffer(4)]],
                     device uint4* work [[buffer(7)]],uint level [[thread_position_in_grid]]){
    uint cells=256u>>(level*2u);
    uint pages=atomic_load_explicit(&args[level].instances,memory_order_relaxed);
    work[level]=uint4(max(1u,(pages*cells+127u)>>7),1u,1u,pages*cells);
}
kernel void lensFaces(constant Frame& f [[buffer(0)]],device const Far* pages [[buffer(1)]],
                      device const Fine* local [[buffer(2)]],device const uint* list [[buffer(3)]],
                      device DrawArgs* args [[buffer(4)]],constant Band* bands [[buffer(5)]],
                      constant Band& dest [[buffer(6)]],device const uint4* work [[buffer(7)]],
                      device uint* faces [[buffer(8)]],uint i [[thread_position_in_grid]]){
    uint level=dest.level;
    if(i>=work[level].w)return;
    uint logWidth=4u-level;
    uint cells=1u<<(logWidth*2u);
    uint tile=list[bands[level].start+i/cells];
    uint cell=i&(cells-1u);
    int2 page=f.map.xy+int2(tile%uint(f.map.z),tile/uint(f.map.z));
    int2 sub=int2(cell&((1u<<logWidth)-1u),cell>>logWidth);
    int size=1<<level;
    int2 base=page*16+size*sub;
    uint data=material(base,int(level),f,pages,local);
    if(!data)return;
    float y=waterline(data),r=.5f*size;
    float3 center=float3(float(base.x)+r,y,float(base.y)+r)-f.now.eye.xyz;
    uint mask=samplesFace(center,float3(r,0.f,r),f)?1u:0u;
    for(int a=0;a<2;a++){
        bool high=center[2*a]<0.f;
        float bottom=wallBottom(base,a,high,int(level),y,f,pages,local);
        if(bottom>=y)continue;
        float3 face=center,ext=float3(r,.5f*(y-bottom),r);
        face.y-=ext.y;
        face[2*a]+=high?r:-r;
        ext[2*a]=0.f;
        if(samplesFace(face,ext,f))mask|=2u<<a;
    }
    uint count=popcount(mask),total=simd_sum(count),lane=simd_prefix_exclusive_sum(count);
    uint start=0;
    if(simd_is_first()&&total)
        start=atomic_fetch_add_explicit(&args[7u+level].instances,total,memory_order_relaxed);
    uint cursor=simd_broadcast_first(start)+lane;
    if(cursor+count>dest.limit)return;
    // At most 2081² pages × 256 cells × 3 faces, below 2^32.
    for(uint k=0;k<3;k++)if(mask&(1u<<k))faces[dest.start+cursor++]=(tile*cells+cell)*3u+k;
}
// Never render a partial band. The original list is still resident, so
// an overfull scratch area can use the full draw without CPU readback.
kernel void lensChoose(device DrawArgs* args [[buffer(4)]],constant Band* bands [[buffer(6)]],
                       uint level [[thread_position_in_grid]]){
    device DrawArgs& draw=args[7u+level];
    uint count=atomic_load_explicit(&draw.instances,memory_order_relaxed);
    if(count<=bands[level].limit)args[level].indexCount=0;
    else {
        draw.indexCount=0;
        atomic_store_explicit(&draw.instances,0u,memory_order_relaxed);
    }
}
#endif
struct Raster {
    float4 position [[position]];
    float3 world;
    uint surface [[flat]];
    float ao;
    float2 uv;
    uint faceID [[flat]];
};
inline uint dye(uint rgb){return ((rgb>>8)&0xf800)|((rgb>>5)&0x7e0)|((rgb>>3)&31);}
inline uint surface(uint rgb565,uint k,uint axis,uint depth){return rgb565|(k<<16)|(axis<<21)|(depth<<27);}
// UV.y runs down from the tip. Plant and ground share the same
// projected pixel size even when a crossed plane is seen nearly edge-on.
// The low five bits identify a material for the live texture vote.
inline uint coverID(uint id,uint bits,float3 p,constant Frame& f) {
    uint type=bits>>26;
    if(!type)return id;
    float z=max(0.f,dot(p-f.now.eye.xyz,f.now.ahead.xyz));
    float footprint=2.f*f.now.ahead.w*z*f.sample.w;
    return (1u<<31)|id|(type<<5)|(uint(min(4095.f,round(footprint*4096.f)))<<10);
}
vertex Raster blockFace(uint i [[vertex_id]],constant Frame& f [[buffer(0)]],
                        device const MeshVertex* blocks [[buffer(1)]]) {
    MeshVertex v=blocks[i];
    float3 p=float3(v.p);
    uint face=v.bits&7;
    uint tag=surface(dye(v.color),(v.color>>24)&31,face,(v.bits>>5)&31);
    bool skip=(f.counts.z&4u)&&(v.bits&(1u<<10));
    uint id=(f.counts.z&2u)?i/4:coverID(0,v.bits,p,f);
    float2 st=float2(i&1,(i>>1)&1);
    if(face>=6u)st.y=1.f-st.y;
    return Raster{skip?float4(0,0,-1,1):clip(f,p),p,tag,float((v.bits>>3)&3),st,id};
}
vertex Raster terrainFace(uint i [[vertex_id]],uint instance [[instance_id]],
                          constant Frame& f [[buffer(0)]],device const Far* pages [[buffer(1)]],
                          device const Fine* local [[buffer(2)]],device const uint* list [[buffer(3)]],
                          constant Band& band [[buffer(4)]]) {
    uint item=list[band.start+instance];
    uint tile=band.compact?item>>2:item;
    int lod=int(band.level),size=1<<lod,width=16>>lod;
    int cell=int(i/12);
    uint side=band.compact?(item&3u):(i/4)%3,axis=2;
#if !HZ_CLIENT
    if(band.compact==2u){
        uint cells=uint(width*width);
        tile=(item/3u)/cells;
        cell=int((item/3u)&(cells-1u));
        side=item%3u;
    }
#endif
    int2 page=f.map.xy+int2(tile%uint(f.map.z),tile/uint(f.map.z));
    int2 sub=int2(cell%width,cell/width);
    int2 base=page*16+size*sub;
    uint value=material(base,lod,f,pages,local);
    float y=waterline(value);
    float2 st=float2(i&1,(i>>1)&1);
    float2 xz=float2(base)+st*size;
    if(side){
        bool eastWest=side==1;
        int a=eastWest?0:1;
        bool high=f.now.eye.xz[a]>float(base[a])+.5f*size;
        axis=(eastWest?0u:4u)+(high?0u:1u);
        xz[a]=float(base[a])+float(high?size:0);
        xz[1-a]=float(base[1-a])+st.x*size;
        if(st.y==0.f)y=wallBottom(base,a,high,lod,y,f,pages,local);
    }
    float3 p=float3(xz.x,y,xz.y);
    uint tag=surface((value>>14)&65535u,kind(value),axis,1+3*(value>>30));
    return Raster{value?clip(f,p):float4(0,0,-1,1),p,tag,side?(1.f-st.y)*1.25f:0.f,
                  float2(st.x,elevation(value)-y),band.level|((f.counts.z&16u)<<1)};
}
inline uint scramble(uint v) {
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;
    return v;
}
inline float hash13(int3 v){
    return float(scramble(uint(v.x)*134775813u+uint(v.y)*334214467u+uint(v.z)*2654435761u)>>8)*5.96046448e-8f;
}
// A distance cell knows the visible top. Its vertical closure can be
// much deeper than a block at a cliff or between LODs. Separate canopy,
// shaded understory and exposed soil. Never pull a grass cap or a bright
// leaf all the way down the side of a mountain.
inline uint landscapeColor(Raster in) {
    uint m=in.surface;
    uint k=(m>>16)&31u,axis=(m>>21)&7u;
    if(k==6||(axis==2u&&in.faceID==0u))return m;
    float3 rgb=float3((m>>11)&31,(m>>5)&63,m&31)/float3(31,63,31);
    float dist=in.uv.y;
    float noise=hash13(int3(floor(in.world*.48f)));
    float large=hash13(int3(floor(in.world*.119f)));
    uint real=k;
    if((in.faceID&32u)&&axis!=2u&&k==1u&&rgb.g>1.08f*rgb.r&&rgb.g>1.18f*rgb.b){
        // The visible top may be grass or the crown of a tree. The
        // measured green reflectance belongs on that top, not a cliff.
        real=dist<1.25f?1u:3u;
        rgb=mix(rgb,float3(.309f,.238f,.158f),smoothstep(.18f,1.45f,dist));
    }
    if(axis!=2u) {
        if(k==5u){
            float crown=3.25f+large*2.31f;
            float under=smoothstep(crown-.62f,crown+.54f,dist);
            rgb=mix(rgb,float3(.228f,.261f,.144f)*(.79f+.38f*noise),under);
            if(dist>crown+2.3f){
                real=3u;
                rgb=mix(float3(.245f,.211f,.176f),float3(.389f,.375f,.324f),large);
            }
        }else if(k==2u&&dist>.32f){
            real=dist<3.88f?3u:1u;
            rgb=real==3u?float3(.487f,.324f,.215f):float3(.424f,.423f,.41f);
        }
    }
    float jitter=1.f+.127f*(noise-.5f)+.11f*(large-.5f);
    uint3 q=uint3(round(saturate(rgb*jitter)*float3(31,63,31)));
    uint ao=uint(clamp(round(in.ao*(7.f/3.f)),0.f,7.f));
    return (m&0xf8e00000u)|(real<<16)|(ao<<24)|(q.r<<11)|(q.g<<5)|q.b;
}
fragment uint recordLandscape(Raster in [[stage_in]]) {return landscapeColor(in);}
struct FaceProbes {uint mask[32];ushort tones[16];uint culling,sky,tints[3];ushort residual[16];};
inline float4 probeTint(uint x) {
    return float4((x>>16)&255u,(x>>8)&255u,x&255u,(x>>24)&15u)*float4(float3(1.f/255.f),1.f);
}
fragment uint recordClient(Raster in [[stage_in]],bool front [[front_facing]],
                           device const FaceProbes* faces [[buffer(0)]]) {
    device const FaceProbes& p=faces[in.faceID];
    bool smooth=(p.sky>>24)==0xa6u;
    bool rect=smooth||(p.sky>>24)==0xa5u;
    uint cull=p.culling&3u;
    bool facing=((p.culling>>(rect?2:8))&1u)?!front:front;
    if((cull==2u&&!facing)||(cull==1u&&facing))discard_fragment();
    float2 st=in.uv;
    if(rect){
        float2 u=float2((p.culling>>8)&255u,(p.culling>>16)&255u);
        float2 v=float2(p.culling>>24,p.sky&255u);
        float2 w=float2((p.sky>>8)&255u,(p.sky>>16)&255u);
        st=(u+in.uv.x*(v-u)+in.uv.y*(w-u))*(1.f/255.f);
    }
    uint2 cell=min(uint2(saturate(st)*32.f),uint2(31));
    if(!(p.mask[cell.y]&(1u<<cell.x)))discard_fragment();
    uint j=(cell.x>>3)+4*(cell.y>>3);
    uint shade=p.tones[j];
    uint m=in.surface;
    uint skylight=rect?((p.culling>>3)&15u):p.sky;
    uint block=0;
    if(smooth){
        float3 levels=float3(p.tints[0]>>28,p.tints[1]>>28,p.tints[2]>>28);
        block=uint(clamp(round(dot(levels,float3(1.f-in.uv.x-in.uv.y,in.uv))),0.f,15.f));
        float4 tint=probeTint(p.tints[0])*(1.f-in.uv.x-in.uv.y)+
            in.uv.x*probeTint(p.tints[1])+in.uv.y*probeTint(p.tints[2]);
        skylight=uint(clamp(round(tint.w),0.f,15.f));
        float3 rgb=float3((shade>>11)&31,(shade>>5)&63,shade&31);
        uint atom=((cell.x>>2)&1u)|((cell.y>>1)&2u);
        float ratio=1.f+(float((p.residual[j]>>(4u*atom))&15u)-8.f)/12.f;
        uint3 out=uint3(round(clamp(rgb*tint.rgb*ratio,float3(0.f),float3(31,63,31))));
        shade=(out.r<<11)|(out.g<<5)|out.b;
    }
    if(shade||smooth)m=(m&0xffff0000u)|shade;
    // For observed opaque faces only, the unused AO field and bit 31
    // carry a four-bit light level. Do not alter the water thickness.
    if(((m>>16)&31u)!=6u)m=(m&0xffffffu)|(skylight<<27)|((block&7u)<<24)|((block>>3)<<31);
    return m;
}
inline float3 plantPigment(uint type) {
    switch(type){
        case 1u:return float3(.385f,.533f,.207f);
        case 3u:case 7u:return float3(.94f,.723f,.176f);
        case 4u:case 8u:return float3(.86f,.494f,.617f);
        case 5u:return float3(.345f,.491f,.776f);
        case 6u:return float3(.83f,.236f,.141f);
        default:return float3(.863f,.855f,.724f);
    }
}
// Grass and flower stems share a low reflectance. Colour only the
// petals. Once the bloom is less than a pixel across, integrate its
// small area into the turf rather than leaving a flashing point light.
inline uint groundCover(Raster in,uint m){
    if(!(in.faceID&(1u<<31)))return m;
    uint type=(in.faceID>>5)&31u;
    if(!type)return m;
    uint face=(m>>21)&7u;
    float width=float((in.faceID>>10)&4095u)*(1.f/4096.f);
    float3 tint=plantPigment(type);
    float3 color;
    bool carpet=type>=7u;
    if(face>=6u){
        if(width>(carpet?.128f:.284f))discard_fragment();
        float2 unit=float2(in.uv.x,1.f-in.uv.y);
        float2 q=floor(saturate(unit)*15.99f)+.5f;
        float x=abs(q.x-8.f);
        float2 delta=q-float2(8.f,12.f);
        bool head=type>1u&&dot(delta,delta)<7.1f;
        bool stem=x<1.f&&q.y<=(type>1u?11.f:14.f);
        bool blade=abs(x-.53f*q.y)<1.21f&&q.y<(type>1u?8.f:12.f);
        bool branch=type==1u&&abs(x-.28f*q.y)<1.04f&&q.y<12.f;
        if(carpet){
            float2 bud=fmod(q,float2(5.f,7.f))-float2(2.5f,3.5f);
            head=dot(bud,bud)<3.3f;
            if(!head)discard_fragment();
        }else if(!(head||stem||blade||branch))discard_fragment();
        float phase=hash13(int3(floor(in.world)));
        float fade=smoothstep(.025f,carpet?.115f:.232f,width);
        float3 green=mix(float3(.164f,.276f,.096f),float3(.383f,.517f,.199f),unit.y)*(.86f+.28f*phase);
        color=mix(head?tint:green,float3(.193f,.296f,.112f),fade);
    }else{
        float3 rgb=float3((m>>11)&31,(m>>5)&63,m&31)/float3(31,63,31);
        float weight=smoothstep(.041f,carpet?.122f:.271f,width);
        float3 mean=mix(float3(.28f,.419f,.138f),tint,carpet?.51f:type==1u?.32f:.247f);
        color=mix(rgb,mean,(carpet?.194f:.131f)*weight);
    }
    uint3 q=uint3(round(saturate(color)*float3(31,63,31)));
    return (m&0xffff0000u)|(q.r<<11)|(q.g<<5)|q.b;
}
fragment uint recordSurface(Raster in [[stage_in]]) {
    uint m=groundCover(in,in.surface);
    return m | (uint(clamp(round(in.ao*(7.f/3.f)),0.f,7.f))<<24);
}
