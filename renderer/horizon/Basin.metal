// Parameterize a transmitted ray by vertical descent. Crossing a grid
// boundary costs two comparisons and an addition. No ray marching steps
// skip thin terraces. A vertical ray has no boundary in either direction.
struct BasinHit {float depth;uint face;};
inline BasinHit basinTrace(device const uint* table,int4 region,float3 p,float2 slope,float fallback){
    BasinHit miss={fallback,0u};
    int2 span=region.zw*16;
    float2 local=p.xz-float2(region.xy*16);
    int2 cell=int2(floor(local));
    if(any(cell<0)||any(cell>=span))return miss;
    uint id=uint(cell.y*span.x+cell.x),sample=table[id];
    uint level=(sample>>5)&511u;
    float surface=float(level)-64.f-p.y;
    if(!sample||abs(surface)>.32f)return miss;
    miss.depth=float(sample&31u)-surface;
    int2 delta=select(int2(-1),int2(1),slope>0.f);
    float2 period=1.f/max(abs(slope),float2(1.e-8f));
    float2 phase=fract(local);
    float2 edge=select(phase,1.f-phase,slope>0.f)*period;
    edge=select(edge,float2(1.e8f),abs(slope)<1.e-8f);
    float entry=0.f;
    uint area=uint(span.x*span.y);
    // At ordinary wave slopes this covers the entire 31-block record.
    // In very steep waves, stop at the limit of the optical data.
    for(uint i=0;i<48;i++){
        float boundary=min(edge.x,edge.y);
        // At an exactly shared step, use the top plane first, then
        // its neighbor's top. Bound accumulated reciprocal error so
        // the wall's next layer cannot win a tie with either floor.
        float layer=boundary+surface;
        float end=abs(layer-round(layer))<.00001f?round(layer)-surface:boundary;
        float bottom=float(sample&31u)-surface;
        if(bottom<=end){
            if(bottom<entry||!(sample&0x4000u))return miss;
            return BasinHit{bottom,(sample&0xffff0000u)|4u};
        }
        bool2 cross=edge<=boundary;
        int2 next=cell+select(int2(0),delta,cross);
        if(any(next<0)||any(next>=span))return miss;
        uint address=uint(next.y*span.x+next.x),other=table[address];
        if(((other>>5)&511u)!=level||float(other&31u)-surface<end){
            // A dry bank and a riser both need an observed, facing
            // wall. Never borrow the top color of an overhanging tree.
            if(all(cross))return miss;
            uint side=cross.x?uint(delta.x<0):2u+uint(delta.y<0);
            uint key=4u*uint(max(0.f,floor(end+surface)))+side;
            uint wall=table[area+id];
            for(uint j=0;wall&&j<124u;j++,wall=table[wall+1]){
                uint item=table[wall];
                if((item&65535u)==key)return BasinHit{end,(item&0xffff0000u)|8u|side};
            }
            return miss;
        }
        entry=end;cell=next;id=address;sample=other;
        edge=select(edge,edge+period,cross);
    }
    return miss;
}
// Join the measured bed to the coarser water observation. Without
// this step a square mesh boundary can replace 31 blocks of water
// by a quantized ten in one pixel. Carry both thickness and bottom
// pigment into the overlap. Neither geometry nor wet coverage changes.
inline float2 basinOptics(BasinHit hit,int4 region,float3 p,float distanceToEye,
                          constant Frame& f,device const Far* pages,device const Fine* local){
    float2 result=float2(hit.depth,1.f-smoothstep(195.f,285.f,distanceToEye));
    if(region.z<=0||region.w<=0||(f.counts.z&16u)!=0u)return result;
    float2 offset=p.xz-float2(region.xy*16),size=float2(region.zw*16);
    float2 inside=min(offset,size-offset);
    float width=min(72.f,.2f*min(size.x,size.y));
    if(any(inside<0.f)||all(inside>=width))return result;
    int2 cell=int2(floor(p.xz));
    float2 origin=f.counts.w>0?patchCenter(f):f.now.eye.xz;
    int lod=lodFor(length(float2(cell>>4)*16.f+8.f-origin),f);
    uint reduced=material(cell,lod,f,pages,local);
    if(kind(reduced)!=6u||abs(waterline(reduced)-p.y)>.25f)return result;
    float2 w=smoothstep(float2(1.f),float2(width),inside);
    return mix(float2(1.f+3.f*float(reduced>>30),0.f),result,w.x*w.y);
}
inline float3 basinMaterial(BasinHit hit,float3 sun,float weight){
    float3 sand=float3(.51f,.47f,.242f);
    if(!hit.face)return sand;
    float3 albedo=lin565(hit.face>>16);
    if(hit.face&8u){
        uint side=hit.face&3u;
        float incident=(side<2u?sun.x:sun.z)*((side&1u)?1.f:-1.f);
        albedo*=.42f+.44f*saturate(incident);
    }
    return mix(sand,albedo,weight);
}
inline BasinHit lakeBed(device const uint* table,int4 region,float3 p,float3 d,float3 crest,float fallback,float dist){
    if(!region.z||dist>=285.f||d.y>=0.f)return BasinHit{fallback,0u};
    float2 path=poolPath(-d,crest);
    BasinHit hit=basinTrace(table,region,p,path,fallback);
    hit.depth=mix(hit.depth,fallback,smoothstep(195.f,285.f,dist));
    return hit;
}
