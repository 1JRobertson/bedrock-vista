// A private proof renders the retained scene once with game geometry
// suppressed, at the same camera and time as the actual frame. Compare
// the independent depths first. Missing or wrong faces get no color vote.
// Only histograms, not the second picture or the atlas, leave the GPU.
inline void vistaCount(device atomic_uint* dest,uint i,uint n=1u){
    atomic_fetch_add_explicit(dest+i,n,memory_order_relaxed);
}
inline uint vistaGroup(uint id) {
    uint k=strataInk[id]>>24;
    if(k==1u)return 0u;
    if(k==2u||k==3u||k==13u)return 1u;
    if(k==4u||k==11u)return 2u;
    if(k==5u)return 3u;
    return 4u;
}
// Sparse, same-plane diagnostic for miscolored cliffs and banks.
// Compare alternative corner interpolation rules against the matched
// game face. Keep only aggregate error sums, no atlas or vertex data.
// A face may still be wrong when the underlying texture is identical.
inline void inspectCorners(device atomic_uint* row,device atomic_uint* fit,uint id,uint m,float3 paint,float3 live,
                           int3 b,float3 p,constant Frame& f,device const uint* ring,
                           device const Brush* means){
    uint side=(m>>21)&7u;
    if(side>=6u||!id)return;
    uint k=strataInk[id]>>24;
    float3 weights=float3(.25f,.625f,.125f);
    float seen=dot(weights,live),present=dot(weights,paint);
    uint slot=vistaSlot(id,side==2u);
    vistaCount(row,0);
    if(!means[slot].votes)vistaCount(row,1);
    if(b.y<63)vistaCount(row,2);
    if(!vistaDeferred(m))vistaCount(row,3);
    if(vistaDeferred(m)&&((m&63u)!=id||(m&16384u)))vistaCount(row,4);
    if(abs(seen-present)>24.f/255.f)vistaCount(row,5);
    vistaCount(row,6,uint(round(seen*255.f)));
    vistaCount(row,7,uint(round(present*255.f)));
    float4 h=vistaCornerWeights(b,side,f,ring);
    uint axis=side>>1;
    float3 u=saturate(p-float3(b));
    float x=u[(axis+1u)%3u],y=u[(axis+2u)%3u];
    float base=h.x+(h.y-h.x)*x+(h.z-h.x)*y;
    float twist=h.w-h.z-h.y+h.x;
    float normal=base+twist*x*y;
    float a=base+twist*min(x,y),c=base+twist*max(0.f,x+y-1.f);
    float unit=present/max(.05f,vistaFaceLight(k,side,normal));
    // Estimate the two coefficients of y = pigment * (gain + slope *
    // occlusion) for each side. This makes a wrong material assignment
    // distinguishable from excessive darkening along its contact edges.
    // The sparse shutter holds only sums. A different route is needed
    // to check any change suggested by these measurements.
    if(vistaDeferred(m)&&!(m&16384u)&&means[slot].votes&&unit>.035f&&unit<1.1f){
        float z=unit*normal*(1.f/3.f);
        float sums[7]={unit*unit,unit*z,z*z,unit*seen,z*seen,seen*seen,unit};
        vistaCount(fit,0);
        for(uint i=0u;i<7u;i++)vistaCount(fit,i+1u,uint(round(4096.f*sums[i])));
    }
    float choices[8]={normal,0.f,a,c,min(a,c),max(a,c),normal*.5f,min(normal,1.f)};
    for(uint i=0;i<8u;i++){
        float error=abs(seen-unit*vistaFaceLight(k,side,choices[i]));
        vistaCount(row,8u+i,uint(round(255.f*error)));
    }
}
kernel void vistaContinuity(constant Frame& f [[buffer(0)]],constant float4& info [[buffer(1)]],
                             device const uint* ring [[buffer(2)]],device atomic_uint* rows [[buffer(3)]],
                             device const Brush* palette [[buffer(4)]],device const Brush* means [[buffer(5)]],
                             device VistaPlacement* placements [[buffer(6)]],
                             texture2d<float> atlas [[texture(7)]],
                             texture2d<uint,access::read> tags [[texture(0)]],
                             depth2d<float,access::read> terrain [[texture(1)]],
                             texture2d<float,access::read> farOnly [[texture(2)]],
                             texture2d<float,access::read> geometry [[texture(3)]],
                             texture2d<float,access::read> pigment [[texture(4)]],
                             depth2d<float,access::read> game [[texture(5)]],
                             texture2d<float,access::read> live [[texture(6)]],
                             uint2 q [[thread_position_in_grid]]){
    if(any(q>=uint2(live.get_width(),live.get_height())))return;
    float4 face=geometry.read(q);
    if(face.w<1.f||face.w>=3.f)return;
    float seen=info.x/(game.read(q)+info.y);
    float3 ray=rayVector((float2(q)+.5f)*f.sample.zw,f);
    float dist=seen*length(ray);
    if(dist<55.1f||dist>176.f)return;
    float3 normal=exactNormal(face.xy);
    float3 p=f.now.eye.xyz+ray*seen;
    int3 b=int3(floor(p-.023f*normal));
    uint id=(vistaBlock(b,f,ring)>>18)&63u;
    float3 axis=abs(normal);
    bool cube=max(axis.x,max(axis.y,axis.z))>.9999f;
    // Some diagonal faces are unrelated decorations. Show them
    // separately. A stem may be translated down by part of a block
    // so allow the support cell to identify a plant just above it.
    uint group=cube?vistaGroup(id):5u;
    if(!cube){
        int3 stem=int3(floor(p));
        uint run=vistaBlock(stem,f,ring);
        uint next=vistaBlock(stem+int3(0,1,0),f,ring);
        if(vistaReed(run))group=7u;
        else{
            uint k=(run>>18)&63u,above=(next>>18)&63u;
            if(k==7u||k==8u||(fract(p.y)>.5f&&(above==7u||above==8u)))group=6u;
        }
    }
    // Disaggregate the terrain most often confused with a change
    // in texture pack. The reader sums bins 8-12 into ground only once.
    if(group==1u){
        if(id==2u)group=normal.y>.5f?8u:9u;
        else if(id==3u)group=10u;
        else if(id==28u)group=11u;
        else if(id==13u)group=12u;
    }
    uint band=dist<92.f?0u:dist<129.f?1u:2u;
    device atomic_uint* bin=rows+(13u*band+group)*1056;
    vistaCount(bin,0);
    if(!id)vistaCount(bin,1);
    uint m=tags.read(q).r;
    if(!cube&&(f.counts.z&8192u)){
        // Diagnostics only. No texture coordinates leave the GPU.
        int2 xz=int2(floor(p.xz));
        if(id==7u||id==8u)vistaCount(bin,24);
        device VistaPlacement& site=placements[plantIndex(xz)];
        uint where=atomic_load_explicit(&site.position,memory_order_relaxed);
        if((where>>31)&&atomic_load_explicit(&site.key,memory_order_relaxed)==plantAddress(xz)){
            vistaCount(bin,25);
            float2 center=float2(xz)+.5f+(float2((where>>9)&127u,(where>>16)&127u)-60.f)/240.f;
            float2 v=abs(p.xz-center);
            if(abs(v.x-v.y)<.018f)vistaCount(bin,26);
        }
        uint k=(m>>16)&31u;
        if(k==7u||k==8u)vistaCount(bin,27);
        else if(k==5u)vistaCount(bin,28);
        else if(k==15u)vistaCount(bin,29);
        if(id==15u)vistaCount(bin,30);
        if(face.w>=2.f)vistaCount(bin,31);
    }else if(cube){
        // Distinguish lost faces behind thinner vegetation from
        // unrelated shape changes and fluids.
        uint k=(m>>16)&31u;
        if(k==7u||k==8u)vistaCount(bin,24);
        if(k==5u)vistaCount(bin,25);
        if(k==6u)vistaCount(bin,26);
        if(!id){
            if(!vistaColumnPage(b.xz,f,ring))vistaCount(bin,27);
            if(vistaDeferred(m)&&(m&16384u))vistaCount(bin,28);
            if(abs(dot(normal,p)-round(dot(normal,p)))>.025f)vistaCount(bin,29);
            if(vistaBlock(int3(floor(p+.023f*normal)),f,ring))vistaCount(bin,30);
        }
        if(face.w>=2.f)vistaCount(bin,31);
    }
    float z=clipNear/max(terrain.read(q),1.e-9f);
    if(!m||!farOnly.read(q).w){vistaCount(bin,2);return;}
    if(abs(z-seen)>.035f+.00025f*dist){
        // Retain the original all-face mismatch. Also count cases where
        // a known crossed plant is the nearer occluder, so we can audit
        // the uncovered solids separately without guessing from color.
        if(info.w!=0.f&&cube&&z<seen&&vistaCoverCard(m)){
            device atomic_uint* cover=rows+3u*13u*1056u+3u*6u*64u*(16u+8u);
            vistaCount(cover,band*13u+group);
        }
        vistaCount(bin,z<seen?3u:4u);return;
    }
    if(dot(normal,vistaSceneNormal(m,ray))<.999f){vistaCount(bin,5);return;}
    vistaCount(bin,6);
    float3 a=float3((m>>11)&31,(m>>5)&63,m&31)/float3(31,63,31);
    if(vistaDeferred(m))a=vistaDeferredColor(m,f.now.eye.xyz+ray*z,ray,z,f,ring,palette,means,atlas);
    float3 b0=pigment.read(q).rgb;
    float3 u=farOnly.read(q).rgb,v=live.read(q).rgb;
    uint3 raw=uint3(round(saturate(abs(a-b0))*255.f));
    uint3 lit=uint3(round(saturate(abs(u-v))*255.f));
    for(uint j=0;j<3;j++){
        vistaCount(bin,32u+raw[j]);vistaCount(bin,288u+lit[j]);
    }
    float2 st=vistaFaceUV((m>>21)&7u,p);
    float2 edge=min(st,1.f-st);
    if(min(edge.x,edge.y)<.08f)return;
    vistaCount(bin,7);
    if(info.w!=0.f&&cube&&(q.x&3u)==1u&&(q.y&3u)==1u){
        uint side=(m>>21)&7u;
        if(side<6u){
            uint address=id+64u*(side+6u*band);
            device atomic_uint* corners=rows+3u*13u*1056u;
            inspectCorners(corners+16u*address,corners+3u*6u*64u*16u+8u*address,id,m,a,b0,b,p,f,ring,means);
        }
    }
    for(uint j=0;j<3;j++){
        vistaCount(bin,544u+raw[j]);vistaCount(bin,800u+lit[j]);
        vistaCount(bin,8u+j,uint(round(saturate(a[j])*255.f)));
        vistaCount(bin,11u+j,uint(round(saturate(b0[j])*255.f)));
        vistaCount(bin,14u+j,uint(round(saturate(u[j])*255.f)));
        vistaCount(bin,17u+j,uint(round(saturate(v[j])*255.f)));
    }
    // Horizontal changes on the same physical face measure whether a
    // low mean error is hiding loss of local contrast.
    if(q.x+1u>=live.get_width())return;
    uint2 peer=q+uint2(1,0);
    float adjacent=info.x/(game.read(peer)+info.y);
    float3 neighbor=f.now.eye.xyz+rayVector((float2(peer)+.5f)*f.sample.zw,f)*adjacent;
    if(any(int3(floor(neighbor-.023f*normal))!=b)||
       abs(dot(neighbor-p,normal))>.01f||dot(exactNormal(geometry.read(peer).xy),normal)<.999f||
       abs(clipNear/max(terrain.read(peer),1.e-9f)-adjacent)>.06f||
       ((tags.read(peer).r^m)&0x00ff0000u))return;
    float3 w=float3(.26f,.64f,.10f);
    float du=dot(u-farOnly.read(peer).rgb,w),dv=dot(v-live.read(peer).rgb,w);
    vistaCount(bin,20);vistaCount(bin,21,uint(round(abs(du)*1020.f)));
    vistaCount(bin,22,uint(round(abs(dv)*1020.f)));
    vistaCount(bin,23,uint(round(abs(du-dv)*1020.f)));
}
