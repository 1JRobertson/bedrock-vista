// Trace into actual submitted solids. A second private stream follows
// the lighting tree without changing its 16-byte position records. No
// atlas coordinates or texture fragments enter the persistent map.
#if HZ_RAYS
inline float2 waterUV(uint v){return float2(v&32767u,(v>>16)&32767u)*(1.f/32768.f);}
// After a transparent fragment, advance by one representable distance.
// A fixed epsilon can tunnel through the rock directly behind a plant.
inline float afterHit(float distance){return as_type<float>(as_type<uint>(distance)+1u);}
struct BedView {
    float4 shift; // current eye minus eye used to build the acceleration structure
    float4 lens;  // projection, section-relative wave origin
    float4 key;
    uint4 count;  // compact triangles, paged triangles, probe stride, survey optics
};
kernel void vistaThroughWater(constant Frame& f [[buffer(0)]],device const Record* triangles [[buffer(1)]],
                             primitive_acceleration_structure scene [[buffer(2)]],
                             constant BedView& view [[buffer(3)]],device const uint* medium [[buffer(4)]],
                             device const uint4* tiles [[buffer(5)]],device const uint2* pages [[buffer(6)]],
                             device float4* witness [[buffer(7)]],
                             texture2d<float,access::read> normal [[texture(0)]],
                             texture2d<float,access::read> raw [[texture(1)]],
                             depth2d<float,access::read> surface [[texture(2)]],
                             texture2d<float> atlas [[texture(3)]],
                             texture2d<half> slopes [[texture(4)]],texture3d<half> flux [[texture(5)]],
                             texture2d<half,access::write> target [[texture(6)]],
                             uint2 q [[thread_position_in_grid]]){
    uint2 size=uint2(target.get_width(),target.get_height());
    if(any(q>=size))return;
    target.write(half4(0),q);
    if(medium[1]!=0xffffffffu||medium[0]==0xffffffffu||normal.read(q).w<4.f)return;
    float z=view.lens.x/(surface.read(q)+view.lens.y);
    if(!(z>.08f&&z<44.f&&z<raw.read(q).a*1.004f))return;
    float3 sheet=rayVector((float2(q)+.5f)*f.sample.zw,f)*z;
    if(sheet.y>=-.002f||dot(sheet,sheet)>=44.f*44.f)return;
    float3 incident=normalize(sheet);
    float3 crest=poolSurface(slopes,fract((sheet.xz-view.lens.zw)/16.f));
    if(dot(incident,crest)>=-.02f)return;
    ray beam;
    beam.direction=refract(incident,crest,.75f);
    if(beam.direction.y>-.35f)return;
    beam.origin=sheet+view.shift.xyz;
    beam.min_distance=.018f;beam.max_distance=26.f;
    intersector<triangle_data> trace;
    trace.assume_geometry_type(geometry_type::triangle);
    // Alpha-cut seagrass is a thin sheet. Walk through the transparent
    // texels, never through an opaque leaf or an unknown material.
    for(uint pass=0;pass<5;pass++){
        auto h=trace.intersect(beam,scene);
        if(h.type==intersection_type::none)return;
        uint source=h.primitive_id;
        if(view.count.y){
            if(source>=view.count.y)return;
            uint2 page=pages[source>>6];
            if(!page.y)return;
            source=page.x+(source&63u)%page.y;
        }
        if(source>=view.count.x)return;
        uint first=3u*h.primitive_id;
        uint kind=triangles[first].pigment>>24;
        if(kind==4u){beam.min_distance=afterHit(h.distance);continue;}
        if(kind!=1u&&kind!=2u)return;
        uint4 stamp=tiles[source];
        float2 a=waterUV(stamp.x),b=waterUV(stamp.y),c=waterUV(stamp.z);
        float2 bary=h.triangle_barycentric_coord;
        float2 uv=a+(b-a)*bary.x+(c-a)*bary.y;
        // Stay inside the voted tile even on a grazing intersection.
        float2 unit=.5f/float2(atlas.get_width(),atlas.get_height());
        float2 low=min(a,min(b,c)),high=max(a,max(b,c));
        float2 inset=min(unit,(high-low)*.49f);
        uv=clamp(uv,low+inset,high-inset);
        constexpr sampler point(coord::normalized,address::clamp_to_edge,filter::nearest);
        float4 texel=atlas.sample(point,uv,level(0));
        // The projected footprint can exceed a texel where the
        // triangle path meets the measured bed. Filter only opaque
        // solids and clamp the full sample inside the source tile.
        if(kind==1u&&z>21.f){
            constexpr sampler linear(coord::normalized,address::clamp_to_edge,filter::linear);
            float2 margin=min(1.04f*unit,(high-low)*.5f);
            float2 safe=clamp(uv,low+margin,high-margin);
            float4 filtered=atlas.sample(linear,safe,level(0));
            texel=mix(texel,filtered,smoothstep(21.f,38.f,z));
        }
        if(kind==2u&&texel.a<.5f){
            beam.min_distance=afterHit(h.distance);
            continue;
        }
        float3 pigment=texel.rgb*float3((stamp.w>>16)&255u,(stamp.w>>8)&255u,stamp.w&255u)/255.f;
        float2 levels=float2((stamp.w>>24)&15u,stamp.w>>28)*(1.f/15.f);
        float3 s=triangles[first].position,t=triangles[first+1].position,u=triangles[first+2].position;
        float3 n=normalize(cross(t-s,u-s));
        if(dot(n,beam.direction)>0.f)n=-n;
        float3 bed=sheet+beam.direction*h.distance;
        float3 key=view.key.xyz;
        float3 solar=float3(.75f*key.x,sqrt(.4375f+.5625f*key.y*key.y),.75f*key.z);
        float face=kind==1u?saturate(dot(n,solar)):.33f+.67f*abs(dot(n,solar));
        float3 fill=mix(float3(.075f,.133f,.236f),float3(.58f,.74f,.826f),view.key.w);
        float3 sun=view.key.w*float3(1.03f,.978f,.806f);
        if(f.transit.w>0.f){
            TransitSite where=transitAt(sheet,key,f.transit);
            fill*=transitFill(where);sun*=transitSun(where);
        }
        float energy=view.key.w>.06f?poolChange(flux,bed.xz-view.lens.zw,sheet.y-bed.y,key,length(bed)):0.f;
        float3 transmission=exp(-float3(.234f,.119f,.078f)*h.distance);
        float3 glow=levels.y*levels.y*float3(1.6f,.99f,.49f);
        float3 radiance=pigment*pigment*(glow+(.19f+.81f*levels.x)*
            (fill*(.58f+.24f*n.y)+sun*face*(.89f+.78f*energy)));
        float3 volume=fill*float3(.013f,.137f,.228f);
        float3 value=mix(volume,radiance,transmission);
        if(!all(isfinite(value)))return;
        // The measured survey owns absorption and the color of the
        // medium at every range. Supply the real refracted receiver
        // before attenuation so a change in ray detail cannot change
        // the entire ocean. A negative path distinguishes this record
        // from the fallback radiance consumed by the local light pass.
        if(view.count.w!=0u){
            float response=(.19f+.81f*levels.x)*(.54f+.19f*n.y+.27f*face);
            value=pigment*pigment*(glow+response*max(0.f,1.f+.62f*energy));
        }
        target.write(half4(half3(value),half(view.count.w?-h.distance:h.distance)),q);
        uint stride=view.count.z;
        if(stride&&all((q&(stride-1u))==stride/2u)){
            uint address=(q.x/stride)+((size.x+stride-1u)/stride)*(q.y/stride);
            witness[address]=float4(z,h.distance,crest.xz);
        }
        return;
    }
}
#endif
