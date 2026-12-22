// Groups cover at most 64 real faces and one 16x16 chunk. The GPU
// rejects whole groups before expanding the surviving face vertices.
struct Facet {uint position,color,attributes;};
struct Group {uint page,first,count,bounds;};
inline int2 groupPage(Group g,int4 region,constant Frame& f){
#if HZ_CLIENT
    if((f.counts.z&64u)&&(g.page&0x80000000u)){
        uint address=g.page&0x7fffffffu;
        return f.map.xy+int2(address%uint(f.map.z),address/uint(f.map.z));
    }
#endif
    return region.xy+int2(g.page%uint(region.z),g.page/uint(region.z));
}
kernel void visibleRelief(constant Frame& f [[buffer(0)]],
                          device const Group* groups [[buffer(1)]],
                          constant int4& region [[buffer(2)]],
                          device uint* list [[buffer(3)]],
                          device const Fine* detail [[buffer(5)]],uint i [[thread_position_in_grid]],
                          uint count [[threads_per_grid]]){
    list[count+i]=0;
    Group g=groups[i];
    int2 page=groupPage(g,region,f);
    int localID=detailPage(page,f);
    if(!(g.page&0x80000000u)&&(localID<0||(detail[localID].visible&3u)!=3))return;
    float2 delta=float2(page)-floor(f.now.eye.xz/16.f);
    if(dot(delta,delta)>f.options.x*f.options.x)return;
    float lo=float(g.bounds&511)-64.f,hi=float((g.bounds>>9)&511)-64.f;
    float3 mid=float3(float(page.x)*16.f+8.f,.5f*(lo+hi),float(page.y)*16.f+8.f)-f.now.eye.xyz;
    float radius=sqrt(136.f+.25f*(hi-lo)*(hi-lo));
    float3 p=project(f.now,mid);
    if(p.z < -radius || abs(p.x)>p.z+radius*(1.f+1.f/f.now.right.w) ||
       abs(p.y)>p.z+radius*(1.f+1.f/f.now.ahead.w))return;
    list[count+i]=1;
}
// Two adjacent faces can tie at the same representable depth. Atomic
// appends changed which one won at a seam even on an unmoving camera.
// Each thread compacts a consecutive range. Prefix counts preserve the
// original packet order. The scratch half is separate from the draw.
kernel void orderRelief(constant uint& count [[buffer(0)]],
                        device uint* list [[buffer(3)]],device DrawArgs* args [[buffer(4)]],
                        uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint totals[256];
    uint span=(count+255u)/256u;
    uint start=lane*span,end=min(start+span,count),n=0;
    for(uint i=start;i<end;i++)n+=list[count+i];
    totals[lane]=n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint step=1;step<256;step*=2){
        uint prev=lane>=step?totals[lane-step]:0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        totals[lane]+=prev;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint cursor=totals[lane]-n;
    if(lane==255u)atomic_store_explicit(&args->instances,totals[lane],memory_order_relaxed);
    if(n)for(uint i=start;i<end;i++)if(list[count+i])list[cursor++]=i;
}
vertex Raster reliefFace(uint i [[vertex_id]],uint instance [[instance_id]],
                         constant Frame& f [[buffer(0)]],device const Group* groups [[buffer(1)]],
                         constant int4& region [[buffer(2)]],device const uint* list [[buffer(3)]],
                         device const Facet* faces [[buffer(4)]]) {
    Group g=groups[list[instance]];
    uint j=i/4;
    Raster empty={float4(0,0,-1,1),0.f,0u,0.f,0.f,0u};
    if(j>=g.count)return empty;
    Facet v=faces[g.first+j];
    uint key=v.position,face=v.attributes&7u;
    int2 origin=region.xy;
#if HZ_CLIENT
    bool remote=(f.counts.z&64u)&&(g.page&0x80000000u);
    if(remote)origin=groupPage(g,region,f);
#endif
    float3 p=float3(origin.x*16+int(key&2047u),int(key>>22)-64,origin.y*16+int((key>>11)&2047u));
    float2 st=float2(i&1,(i>>1)&1);
    float2 uv=st;
    if(face<6) {
        uint axis=face/2;
        p[axis]+=(face&1)?0.f:1.f;
        if((f.now.eye[axis]-p[axis])*((face&1)?-1.f:1.f)<-.01f)return empty;
        p[(axis+1)%3]+=st.x;
        p[(axis+2)%3]+=st.y;
        uv=axis==0?float2(st.y,1.f-st.x):axis==1?st.yx:float2(st.x,1.f-st.y);
        if((v.attributes&(1u<<25)) && p.y>float(int(key>>22)-64))p.y-=.11328125f;
    }else{
        float high=(v.attributes>>26)>=7u?.155f:.88f;
        p+=float3(.1f+.8f*st.x,high*st.y,.5f+(st.x-.5f)*(face==6?.8f:-.8f));
        uv.y=1.f-uv.y;
    }
    uint k=v.color>>24;
    uint depth=(v.attributes>>11)&31u;
    float ao=float((v.attributes>>(3u+(i&3u)*2))&3u);
    if(k!=6u){
        ao+=.13f*float((v.attributes>>21)&15u);
        depth=0;
    }
    uint tag=surface(dye(v.color),k,face,depth);
#if HZ_CLIENT
    // Observed faces have no baked ambient-occlusion bits. Use one
    // only in that format for prominent, independently measured pages.
    if((f.counts.z&16u)&&(g.bounds&(1u<<18)))tag|=1u<<26;
#endif
#if HZ_OPTICS
    // A recorded field in the standalone telescope can associate a
    // previously measured response with this exact retained face.
    uint id=g.first+j;
#else
    uint id=coverID((v.attributes>>16)&31u,v.attributes,p,f);
#endif
    float4 position=clip(f,p);
#if HZ_CLIENT
    // Compare far faces in the same interval as intervening hills.
    // A near one-sided observation continues to outrank both layers.
    if(remote)position.z*=1.e-6f;
#endif
    return Raster{position,p,tag,ao,uv,id};
}
