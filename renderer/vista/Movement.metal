// A shutter in a timed flight measures two consecutive, resolved world
// colors. Neither the HUD nor the presentation buffer is sampled. The
// private intermediate gets no stored image and no disk representation.
struct VistaMark { packed_float3 position; uint state; };
inline uint movementSurface(uint2 q,constant Frame& f,constant float4& info,
                            texture2d<float,access::read> g,depth2d<float,access::read> source,
                            texture2d<uint,access::read> tags,depth2d<float,access::read> farDepth,
                            thread float3& point){
    float3 ray=rayVector((float2(q)+.5f)*f.sample.zw,f);
    float4 face=g.read(q);
    float live=info.x/(source.read(q)+info.y);
    bool near=face.w>=1.f&&face.w<3.f&&live>0.f&&live<500.f;
    uint tag=tags.read(q).r;
    // The movement test tracks the frontmost visible cube. A surveyed
    // blade in front of a live wall has no matching cube to reproject.
    // The independent overlap counters still record the occlusion.
    if(near&&face.w<2.f&&vistaCoverCard(tag)&&
       (live-.015f)*farDepth.read(q)>clipNear)return 0u;
    if(!near&&(!tag||face.w>=3.f||farDepth.read(q)<=0.f))return 0u;
    float z=near?live:clipNear/farDepth.read(q);
    float3 n=near?exactNormal(face.xy):vistaSceneNormal(tag,ray);
    float distance=z*length(ray);
    if(distance<5.f||distance>450.f||(!near&&distance<55.f)||abs(dot(n,ray))<.06f)return 0u;
    uint k=(tag>>16)&31;
    if(!near&&(k==6u||k==7u||k==8u))return 0u;
    uint axis=abs(n.x)>.999f?0u:abs(n.y)>.999f?1u:abs(n.z)>.999f?2u:3u;
    if(axis==3u)return 0u;
    uint side=2u*axis+uint(n[axis]<0.f);
    point=f.now.eye.xyz+z*ray;
    if(abs(point[axis]-round(point[axis]))>.016f)return 0u;
    return (1u+side)|(uint(near)<<3);
}
// The output grid need not be an integral multiple of the world grid.
// Identify a visible block on the native sample, then intersect the actual
// output ray with that same face. Never carry the center across a block edge.
inline uint movementAtGrid(uint2 pixel,float2 size,constant Frame& f,constant float4& info,
                           texture2d<float,access::read> g,depth2d<float,access::read> source,
                           texture2d<uint,access::read> tags,depth2d<float,access::read> farDepth,
                           thread float3& point){
    if(info.w==0.f)return movementSurface(pixel,f,info,g,source,tags,farDepth,point);
    float2 uv=(float2(pixel)+.5f)/size;
    uint key=movementSurface(uint2(uv/f.sample.zw),f,info,g,source,tags,farDepth,point);
    if(!key)return 0u;
    uint side=(key&7u)-1u,axis=side>>1;
    float3 ray=rayVector(uv,f);
    if(abs(ray[axis])<.06f)return 0u;
    float z=(round(point[axis])-f.now.eye[axis])/ray[axis];
    if(!(z>0.f))return 0u;
    float3 p=f.now.eye.xyz+z*ray,offset=.04f*faceNormal(side<<21);
    if(any(floor(point-offset)!=floor(p-offset)))return 0u;
    point=p;
    return key;
}
inline uint movementBand(float distance){
    return distance<32.f?0u:distance<55.f?1u:distance<92.f?2u:distance<129.f?3u:distance<200.f?4u:5u;
}
inline uint movementError(float3 diff){
    return uint(round(saturate(dot(float3(.26f,.64f,.10f),abs(diff)))*255.f));
}
// The separately rendered field has no submitted foreground. Compare
// the actual resolved image against it only where the same front face
// is visible. Also record the effect of final edge coverage relative
// to the center sample's own lighting, including large bright outliers.
inline void resolvedFace(device atomic_uint* bin,float z,float dist,uint side,
                         uint tag,float3 shown,float4 lit,float4 field){
    vistaCount(bin,0);
    if(field.w<=0.f||!tag||abs(field.w-z)>.035f+.00025f*dist||((tag>>21)&7u)!=side)return;
    vistaCount(bin,1);
    uint err=movementError(shown-field.rgb),residual=movementError(shown-lit.rgb);
    vistaCount(bin,16u+err);
    vistaCount(bin,272u+residual);
    if(err>24u)vistaCount(bin,2);
    if(residual>24u){
        vistaCount(bin,3);
        if(dot(shown-lit.rgb,float3(.26f,.64f,.1f))>24.f/255.f)vistaCount(bin,4);
    }
}
// Count holes on rays that see no submitted surface at all. These
// rays are absent from a comparison conditioned on a live block. The
// test is independent of the displayed sky color and sea reflection.
inline void inspectOpenRay(uint2 pixel,constant Frame& f,device atomic_uint* stats,
                           device const uint* ring,texture2d<float,access::read> g,
                           texture2d<float,access::read> lit){
    if(g.read(pixel).w!=0.f||f.now.eye.y<65.f)return;
    float3 ray=rayVector((float2(pixel)+.5f)*f.sample.zw,f);
    if(ray.y>=0.f)return;
    float t=(63.f-f.now.eye.y)/ray.y;
    float distance=t*length(ray);
    if(distance<72.f||distance>=800.f)return;
    uint i=distance<112.f?0u:distance<180.f?1u:distance<350.f?2u:distance<456.f?3u:4u;
    device atomic_uint* row=stats+528u*i;
    vistaCount(row,6u);
    float z=lit.read(pixel).w;
    if(z==0.f)vistaCount(row,7u);
    int2 cell=int2(floor(f.now.eye.xz+t*ray.xz));
    device const uint* tile=vistaColumnPage(cell,f,ring);
    if(!tile)return;
    vistaCount(row,8u);
    if(z==0.f)vistaCount(row,9u);
    if((tile[4u+vistaCell(cell)]&511u)<127u)return;
    vistaCount(row,10u);
    if(z==0.f)vistaCount(row,11u);
}
// A dark disc centered on the eye can be obscured by changes in bed
// depth. Compare two renderings of the *same* water ray, and group by
// physical water depth as well as distance. No image or HUD readback.
inline void inspectWater(uint2 q,constant Frame& f,constant float4& info,device atomic_uint* stats,
                         device const uint* ring,depth2d<float,access::read> source,
                         texture2d<float,access::read> color,texture2d<float,access::read> lit){
    float z=info.x/(source.read(q)+info.y);
    float3 ray=rayVector((float2(q)+.5f)*f.sample.zw,f);
    float dist=z*length(ray);
    if(!(dist>0.f&&dist<128.f&&ray.y<0.f))return;
    float3 sheet=f.now.eye.xyz+z*ray;
    uint block=vistaBlock(int3(floor(sheet-float3(0,.025f,0))),f,ring);
    uint deep=((block>>18)&63u)==6u?min(31u,(block&511u)-((block>>9)&511u)):0u;
    device atomic_uint* row=stats+48u*528u+12u*(32u*uint(dist)+deep);
    float3 actual=color.read(q).rgb;
    uint3 a=uint3(round(saturate(actual)*255.f));
    vistaCount(row,0);
    for(uint j=0;j<3u;j++)vistaCount(row,1u+j,a[j]);
    // A change of height affects distance without changing the view
    // angle. Record actual light in equal intervals of horizontal
    // displacement per unit drop, independently of the comparison.
    float slope=length(ray.xz)/(-ray.y);
    uint angle=uint(min(15.f,floor(8.f*slope)));
    device atomic_uint* view=stats+48u*528u+128u*32u*12u+4u*(32u*angle+deep);
    vistaCount(view,0);
    for(uint j=0;j<3u;j++)vistaCount(view,1u+j,a[j]);
    float4 other=lit.read(q);
    if(other.w>=0.f||abs(other.w+z)>.07f+.002f*z)return;
    other.r=abs(other.r);
    uint3 b=uint3(round(saturate(other.rgb)*255.f));
    vistaCount(row,4);
    for(uint j=0;j<3u;j++){
        vistaCount(row,5u+j,a[j]);
        vistaCount(row,8u+j,b[j]);
    }
    vistaCount(row,11u,movementError(other.rgb-actual));
}

kernel void vistaMovement(constant Frame& f [[buffer(0)]],constant float4& info [[buffer(1)]],
                          device VistaMark* marks [[buffer(2)]],device atomic_uint* stats [[buffer(3)]],
                          texture2d<float,access::read> g [[texture(0)]],
                          depth2d<float,access::read> source [[texture(1)]],
                          texture2d<uint,access::read> tags [[texture(2)]],
                          depth2d<float,access::read> farDepth [[texture(3)]],
                          texture2d<float,access::read> color [[texture(4)]],
                          texture2d<float,access::read> comparison [[texture(5)]],
                          texture2d<float,access::read> lit [[texture(6)]],
                          device const uint* ring [[buffer(4)]],
                          uint2 q [[thread_position_in_grid]],uint2 grid [[threads_per_grid]]){
    uint i=q.x+q.y*grid.x;
    float2 size=float2(color.get_width(),color.get_height());
    if(!uint(info.z)){
        uint2 pixel=3*q+1u;
        if(info.w==0.f){
            if(((q.x|q.y)&1u)==0u)inspectOpenRay(pixel,f,stats,ring,g,lit);
            if(g.read(pixel).w>=4.f)inspectWater(pixel,f,info,stats,ring,source,color,lit);
        }
        float3 p=0;
        uint id=movementAtGrid(pixel,size,f,info,g,source,tags,farDepth,p);
        if(id){
            uint side=(id&7u)-1u;
            float2 uv=vistaFaceUV(side,p);
            int3 cell=int3(floor(p-.04f*faceNormal(side<<21)));
            uint material=(vistaBlock(cell,f,ring)>>18)&63u;
            if(material==6u||material==7u||material==8u)id=0u;
            else{
                uint rim=uint(any(abs(uv-.5f)>.42f));
                uint leaf=uint((strataInk[material]>>24)==5u);
                float3 rgb=color.read(pixel).rgb;
                id|=(leaf<<4)|(rim<<5)|(triplet(rgb)<<8);
                float3 delta=p-f.now.eye.xyz;
                float dist=length(delta);
                // Measure the close lighting transition independently
                // of mesh accuracy. Both colors reflect the same live
                // face. Keep interior samples with known identity.
                if(info.w==0.f&&(id&8u)&&material&&!rim&&dist>=18.f&&dist<66.f){
                    float4 other=lit.read(pixel);
                    other.r=abs(other.r); // Live crown blend flag.
                    if(other.w>.01f&&abs(other.w-dot(delta,f.now.ahead.xyz))<.05f+.001f*dist){
                        uint index=5u*(uint(dist)-18u)+vistaGroup(material);
                        device atomic_uint* row=stats+48u*528u+128u*32u*12u+16u*32u*4u+12u*index;
                        uint3 a=uint3(round(saturate(rgb)*255.f)),b=uint3(round(saturate(other.rgb)*255.f));
                        vistaCount(row,0u);
                        for(uint j=0;j<3u;j++){
                            vistaCount(row,1u+j,a[j]);
                            vistaCount(row,4u+j,b[j]);
                        }
                        uint err=movementError(other.rgb-rgb);
                        vistaCount(row,7u,err);
                        if(err>24u)vistaCount(row,8u);
                        if(err>48u)vistaCount(row,9u);
                        if(g.read(pixel).w>=2.f)vistaCount(row,10u);
                        if(fract(g.read(pixel).w)>.42f)vistaCount(row,11u);
                    }
                }
                if(info.w==0.f&&(id&8u)&&dist>=55.1f&&dist<=176.f){
                    uint k=24u+12u*rim+2u*movementBand(dist)+leaf;
                    resolvedFace(stats+k*528u,dot(delta,f.now.ahead.xyz),dist,side,
                                 tags.read(pixel).r,rgb,lit.read(pixel),comparison.read(pixel));
                }
            }
        }
        marks[i]=VistaMark{packed_float3(p),id};
        return;
    }
    uint id=marks[i].state;
    if(!id)return;
    float3 p=float3(marks[i].position);
    uint side=(id&7u)-1u;
    int3 cell=int3(floor(p-.04f*faceNormal(side<<21)));
    float3 delta=p-f.now.eye.xyz,view=project(f.now,delta);
    if(view.z<1.f)return;
    float2 uv=.5f+float2(.5f,-.5f)*view.xy/view.z;
    float2 pos=(info.w==0.f?uv/f.sample.zw:uv*size)-.5f;
    if(any(pos<0.f)||any(pos+1.f>=float2(color.get_width(),color.get_height())))return;
    float distance=length(delta);
    bool rim=(id&32u)!=0u;
    uint kind=(rim?12u:0u)+movementBand(distance)*2u+((id>>4)&1u);
    device atomic_uint* bin=stats+kind*528u;
    vistaCount(bin,0);
    float3 sum=0.f,lo=1.f,hi=0.f;
    uint sources=0u,taps=0u;
    float support=0.f;
    for(uint j=0;j<4;j++){
        uint2 dx=uint2(j&1u,j>>1);
        uint2 at=uint2(pos)+dx;
        float3 v=0;
        uint key=movementAtGrid(at,size,f,info,g,source,tags,farDepth,v);
        float2 weight=1.f-abs(fract(pos)-float2(dx));
        bool same=(key&7u)==(id&7u)&&all(int3(floor(v-.04f*faceNormal(side<<21)))==cell);
        if(same){
            sources|=1u<<((key>>3)&1u);
            taps++;
            support+=weight.x*weight.y;
        }else if(!rim)return;
        float3 c=color.read(at).rgb;
        sum+=c*weight.x*weight.y;
        lo=min(lo,c);hi=max(hi,c);
    }
    // Do not count an occluded or vanished face. At a silhouette
    // the footprint may legitimately include a different block or sky.
    // Report those observations separately from face interiors.
    if(rim&&support<.25f)return;
    vistaCount(bin,1);
    if(taps<4u)vistaCount(bin,4);
    if(sources!=(1u<<((id>>3)&1u)))vistaCount(bin,2);
    // A high-frequency face can legitimately vary within the four new
    // samples. Also count excursions outside their entire color range.
    float3 rgb=fromTriplet(id>>8);
    float3 diff=abs(rgb-sum),outside=abs(rgb-clamp(rgb,lo,hi));
    uint err=movementError(diff),residual=movementError(outside);
    vistaCount(bin,16u+err);
    vistaCount(bin,272u+residual);
    if(residual>24u){
        vistaCount(bin,3);
        if(taps<4u)vistaCount(bin,5);
    }
}

// Revisit the original world point several chunks later. Reuse the
// shutter's old RGB *as shown*, never a re-render with a later palette.
// A near-to-near pair with the same travel is a control for real changes
// from shadow, distance haze, projected area and the moving camera.
kernel void vistaApproach(constant Frame& f [[buffer(0)]],constant float4& info [[buffer(1)]],
                           device const VistaMark* previous [[buffer(2)]],
                           device atomic_uint* scores [[buffer(3)]],
                           device const uint* ring [[buffer(4)]],
                           constant float4& priorEye [[buffer(5)]],
                           texture2d<float,access::read> g [[texture(0)]],
                           depth2d<float,access::read> source [[texture(1)]],
                           texture2d<uint,access::read> tags [[texture(2)]],
                           depth2d<float,access::read> farDepth [[texture(3)]],
                           texture2d<float,access::read> color [[texture(4)]],
                           uint i [[thread_position_in_grid]]){
    VistaMark before=previous[i*4u];
    uint key=before.state;
    if(!key||(key&32u))return;
    float3 p=before.position,delta=p-f.now.eye.xyz;
    float d0=length(p-priorEye.xyz),d1=length(delta);
    bool approach=d0>d1;
    float close=min(d0,d1);
    if(close<5.f||close>=176.f||max(d0,d1)<55.1f||abs(d1-d0)<20.f)return;
    float3 view=project(f.now,delta);
    if(view.z<1.f)return;
    float2 uv=.5f+float2(.5f,-.5f)*view.xy/view.z;
    if(any(uv<=0.f)||any(uv>=1.f))return;
    uint2 at=uint2(uv/f.sample.zw);
    if(any(at>=uint2(color.get_width(),color.get_height())))return;
    float3 measured=0.f;
    uint next=movementSurface(at,f,info,g,source,tags,farDepth,measured);
    if(!next||!((approach?next:key)&8u))return;
    bool field=!((approach?key:next)&8u);
    uint side=(key&7u)-1u;
    float3 inward=.04f*faceNormal(side<<21);
    int3 cell=int3(floor(p-inward));
    uint material=(vistaBlock(cell,f,ring)>>18)&63u;
    if(material==6u||material==7u||material==8u)return;
    uint category=material?vistaGroup(material):((key&16u)?3u:4u);
    uint index=((uint(!approach)*2u+uint(field))*4u+min(movementBand(close),3u))*5u+category;
    device atomic_uint* row=scores+index*272u;
    vistaCount(row,0);
    if((next&7u)!=(key&7u)||any(cell!=int3(floor(measured-inward))))return;
    if(any(abs(vistaFaceUV(side,measured)-.5f)>.42f))return;
    float3 old=fromTriplet(key>>8),current=color.read(at).rgb;
    float3 nearColor=approach?current:old,farColor=approach?old:current;
    uint step=movementError(farColor-nearColor);
    vistaCount(row,1);
    vistaCount(row,16u+step);
    if(step>24u)vistaCount(row,2);
    if(step>48u)vistaCount(row,3);
    for(uint j=0u;j<3u;j++){
        vistaCount(row,4u+j,uint(round(nearColor[j]*255.f)));
        vistaCount(row,7u+j,uint(round(farColor[j]*255.f)));
    }
    vistaCount(row,10u,uint(round(close)));
    vistaCount(row,11u,uint(round(max(d0,d1))));
}
