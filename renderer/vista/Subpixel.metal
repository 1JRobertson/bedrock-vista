// Sample the live material again on the actual output lattice. The
// filter footprint is in output pixels. Never interpolate across atlas
// entries or synthesize a block material from screen contrast.
#if BL_VISTA
fragment half4 blFineSurface(Point p [[stage_in]],texture2d<float> atlas [[texture(0)]]){
    float z=1.f/p.position.w;
    if(p.surface>=3u||z<.18f||z>125.f)return 0.h;
    float4 color=blockSample(p,atlas);
    if(cutoutHole(p,color.a,atlas))discard_fragment();
    float key=1.f+round(log2(z+1.f)*32.f);
    return half4(half3(saturate(color.rgb*p.tint.rgb)),half(key/255.f));
}

// Resolve the color before the hand, interface and later game effects.
// Those later draws are not valid sources of geometric texture detail.
struct LitSurface {float4 visible [[color(0)]];float4 world [[color(1)]];};
fragment LitSurface blEclipseSurface(DIVE_INPUTS HZ_TEXTURES){
    float4 lit=ECLIPSE_WORLD();
    return LitSurface{lit,lit};
}
fragment LitSurface blDiveSurface(DIVE_INPUTS){
    float4 lit=DIVE_WORLD();
    return LitSurface{lit,lit};
}
fragment LitSurface blWithSurface(float4 position [[position]],float4 base [[color(0)]],
                        texture2d<float> raw [[texture(0)]],texture2d<float> g [[texture(1)]],
                        depth2d<float> projected [[texture(2)]],depth2d<float> light [[texture(3)]],
                        texture2d<float,access::read> air [[texture(4)]],
                        texture2d<float> reflected [[texture(5)]],
                        constant Scene& s [[buffer(0)]],device const uint *choice [[buffer(1)]],
                        texture3d<half> fluxMap [[texture(13)]],texture2d<half> slopes [[texture(14)]] HZ_TEXTURES){
    float4 lit=rainfall(position,RESOLVE_WORLD(),raw,g,projected,s,choice);
    return LitSurface{lit,lit};
}

inline bool remainsWorld(texture2d<half,access::read> input,texture2d<half,access::read> world,uint2 q){
    half3 delta=abs(input.read(q).rgb-world.read(q).rgb);
    return all(delta<half3(.0019h));
}
// Always conserve energy in complete output quads. At a fractional
// scale their four pixel centers can cover two native rows or columns.
// Map the exact centers with integer ratios, including odd input sizes.
struct InputQuad {uint2 lo,center,hi;};
inline InputQuad inputQuad(uint2 q,texture2d<half,access::read> world){
    uint2 size=uint2(world.get_width(),world.get_height());
    uint2 p=4u*q;
    return InputQuad{((p+1u)*size)/uint2(5120,2880),
                     ((p+2u)*size)/uint2(5120,2880),
                     ((p+3u)*size)/uint2(5120,2880)};
}
inline bool safeRegion(texture2d<half,access::read> input,texture2d<half,access::read> world,InputQuad r){
    if(any(r.lo==0u)||r.hi.x+1u>=world.get_width()||r.hi.y+1u>=world.get_height())return false;
    for(uint y=r.lo.y-1u;y<=r.hi.y+1u;y++)
        for(uint x=r.lo.x-1u;x<=r.hi.x+1u;x++)
            if(!remainsWorld(input,world,uint2(x,y)))return false;
    return true;
}
// Reject the entire quad if a native tap belongs to another plane,
// a different surface, a liquid, or uncovered background.
inline bool samePlane(InputQuad r,texture2d<half,access::read> g,texture2d<half,access::read> raw,
                      half4 face,float z){
    if(all(r.lo==r.hi))return true;
    for(uint y=r.lo.y;y<=r.hi.y;y++)
        for(uint x=r.lo.x;x<=r.hi.x;x++){
            uint2 q=uint2(x,y);
            half4 other=g.read(q);
            if(floor(other.w)!=floor(face.w)||any(abs(other.xy-face.xy)>.01h)||
               abs(float(raw.read(q).w)-z)>.012f+.024f*z)return false;
        }
    return true;
}

// Exchange integer units between two children. The sum of the four
// colors is invariant, including at the black and white limits. With
// unit gain, the six unordered pairs reconstruct any zero-mean change
// e, since the sum over j of (e_i-e_j)/4 is e_i.
inline void exchangeEnergy(thread short3& a,thread short3& b,half3 correction){
    short3 step=short3(round(clamp(correction,half3(-11.h),half3(11.h))));
    short3 flow=clamp(step,max(-a,b-short3(255)),min(b,short3(255)-a));
    a+=flow;b-=flow;
}

// For a fractional scale the original geometry pass already sampled
// the visible pigment on both sides of most output pairs. Interpolate
// only inside that verified footprint. A single shared source texel
// contributes no slope. At exact doubling use the four finer samples.
inline uint2 materialTap(uint k,InputQuad r,uint2 p,bool shared){
    return shared?uint2(k&1u?r.hi.x:r.lo.x,k&2u?r.hi.y:r.lo.y):p;
}
inline half3 pigmentAt(half2 t,thread const half4* dye){
    return mix(mix(dye[0].rgb,dye[1].rgb,t.x),mix(dye[2].rgb,dye[3].rgb,t.x),t.y);
}

kernel void blSubpixel(texture2d<half,access::read> spatial [[texture(0)]],
                       texture2d<half,access::read> input [[texture(1)]],
                       texture2d<half,access::read> world [[texture(2)]],
                       texture2d<half,access::read> fine [[texture(3)]],
                       texture2d<half,access::read> g [[texture(4)]],
                       texture2d<half,access::read> raw [[texture(5)]],
                       texture2d<half,access::write> output [[texture(6)]],
                       uint2 q [[thread_position_in_grid]]){
    if(any(q>=uint2(1280u,720u)))return;
    InputQuad r=inputQuad(q,world);
    uint2 p=q*2u;
    bool shared=fine.get_width()==world.get_width()&&fine.get_height()==world.get_height();
    uint2 at[4]={p,p+uint2(1,0),p+uint2(0,1),p+1u};
    half4 base[4];
    for(int k=0;k<4;k++)base[k]=spatial.read(at[k]);
    half4 face=g.read(r.center);
    half kind=face.w;
    float z=float(raw.read(r.center).a);
    // Transparent surfaces include water. Its refractions, reflections
    // and the intervening foliage are not a plane of solid pigment.
    if(kind>=1.h&&kind<3.h&&z>.18f&&z<125.f&&remainsWorld(input,world,r.center)&&
       (!shared||any(r.lo!=r.hi))){
        half4 dye[4];
        half3 mean=0.h;
        half3 lo=1.h,hi=0.h;
        bool match=true;
        half key=half(1.f+round(log2(z+1.f)*32.f));
        for(int k=0;k<4;k++){
            dye[k]=fine.read(materialTap(k,r,at[k],shared));
            match=match&&dye[k].w>0.h&&abs(dye[k].w*255.h-key)<1.25h;
            mean+=dye[k].rgb;
            lo=min(lo,dye[k].rgb);hi=max(hi,dye[k].rgb);
        }
        half contrast=max(max(hi.x-lo.x,hi.y-lo.y),hi.z-lo.z);
        if(match&&contrast>.012h&&samePlane(r,g,raw,face,z)&&safeRegion(input,world,r)){
            // Match the local low-frequency light. The output remains
            // pinned to the exact 2x2 sum from the platform scaler.
            half3 gain=clamp((world.read(r.center).rgb+.012h)/(.25h*mean+.042h),.12h,1.25h);
            half blend=.83h*smoothstep(.012h,.069h,contrast)*(1.h-.88h*smoothstep(54.h,119.h,half(z)));
            half3 e[4];
            short3 rgb[4];
            float2 scale=float2(world.get_width(),world.get_height())/float2(2560,1440);
            if(shared)blend=.71h*smoothstep(.012h,.060h,contrast)*(1.h-.56h*smoothstep(51.h,119.h,half(z)));
            for(int k=0;k<4;k++){
                half3 color=dye[k].rgb;
                if(shared){
                    float2 uv=(float2(at[k])+.5f)*scale-.5f-float2(r.lo);
                    color=pigmentAt(half2(saturate(uv)),dye);
                }
                e[k]=(color*gain-base[k].rgb)*(63.75h*blend);
                rgb[k]=short3(round(base[k].rgb*255.h));
            }
            for(int i=0;i<3;i++)for(int j=i+1;j<4;j++)exchangeEnergy(rgb[i],rgb[j],e[i]-e[j]);
            for(int k=0;k<4;k++)base[k].rgb=half3(rgb[k])*(1.h/255.h);
        }
    }
    for(int k=0;k<4;k++)output.write(base[k],at[k]);
}

// Proof frames count every changed group and independently check the
// channel sums. No pixel of the final HUD is copied out of GPU memory.
kernel void blCheckSubpixel(texture2d<half,access::read> spatial [[texture(0)]],
                            texture2d<half,access::read> input [[texture(1)]],
                            texture2d<half,access::read> world [[texture(2)]],
                            texture2d<half,access::read> fine [[texture(3)]],
                            texture2d<half,access::read> g [[texture(4)]],
                            texture2d<half,access::read> raw [[texture(5)]],
                            texture2d<half,access::read> result [[texture(6)]],
                            device atomic_uint* counts [[buffer(0)]],
                            uint2 q [[thread_position_in_grid]]){
    if(any(q>=uint2(1280u,720u)))return;
    InputQuad r=inputQuad(q,world);
    bool ok=safeRegion(input,world,r);
    half4 face=g.read(r.center);
    bool opaque=face.w>=1.h&&face.w<3.h;
    short4 sum=0;
    int delta=0;
    float z=float(raw.read(r.center).a);
    bool plane=z>.18f&&z<125.f&&samePlane(r,g,raw,face,z);
    float key=1.f+round(log2(max(.01f,z)+1.f)*32.f);
    bool alpha=false;
    float3 better=0.f;
    float3 source=0.f;
    for(unsigned k=0;k<4;k++){
        uint2 p=q*2u+uint2(k&1u,k>>1u);
        short4 d=short4(round(result.read(p)*255.h))-short4(round(spatial.read(p)*255.h));
        bool shared=fine.get_width()==world.get_width()&&fine.get_height()==world.get_height();
        half4 pigment=fine.read(materialTap(k,r,p,shared));
        plane=plane&&pigment.a>0.h&&abs(float(pigment.a)*255.f-key)<1.4f;
        sum+=d;
        delta=max(delta,int(max(max(abs(d.x),abs(d.y)),abs(d.z))));
        alpha=alpha||d.w!=0;
        better+=float3(d.rgb)*float3(pigment.rgb);
        source+=abs(float3(d.rgb));
    }
    bool changed=delta>0;
    bool failure=any(sum!=0)||delta>33||alpha||(changed&&(!ok||!opaque||!plane));
    if(remainsWorld(input,world,r.center))atomic_fetch_add_explicit(&counts[0],1u,memory_order_relaxed);
    if(opaque&&plane)atomic_fetch_add_explicit(&counts[1],1u,memory_order_relaxed);
    if(ok&&opaque&&plane)atomic_fetch_add_explicit(&counts[2],1u,memory_order_relaxed);
    if(changed){
        atomic_fetch_add_explicit(&counts[3],1u,memory_order_relaxed);
        atomic_fetch_add_explicit(&counts[5],uint(source.x+source.y+source.z),memory_order_relaxed);
        if(better.x+better.y+better.z>0.f)atomic_fetch_add_explicit(&counts[6],1u,memory_order_relaxed);
    }
    if(failure)atomic_fetch_add_explicit(&counts[4],1u,memory_order_relaxed);
    if(!ok)atomic_fetch_add_explicit(&counts[7],1u,memory_order_relaxed);
}
#endif

#if BL_VISTA
// History contains resolved world RGB and positive camera-space depth.
// It is never populated by the UI, hand, untracked geometry or reflections.
// The first two views have the same layout as VistaFrame in Client.inc.
struct BLView {float4 eye,ahead,right,up;};
struct BLViews {BLView now,prior;};
inline float trackedDepth(uint2 q,texture2d<half,access::read> raw,
                          texture2d<half,access::read> faces,texture2d<half,access::read> field){
    float front=raw.read(q).w;
    float face=faces.read(q).w;
    if(face>=3.f)return 0.f;
    float farZ=field.read(q).w;
    if(farZ<0.f)return 0.f;
    if(front>=500.f)return farZ>1.f?farZ:0.f;
    // A submitted foreground without a terrain face can be a moving mob.
    if(face<1.f||front<1.25f)return 0.f;
    return front;
}
inline float3 reprojectBlock(float2 uv,float z,constant BLViews& f){
    float2 xy=uv*float2(2,-2)+float2(-1,1);
    float3 ray=f.now.ahead.xyz+f.now.right.xyz*(xy.x*f.now.right.w)
              +f.now.up.xyz*(xy.y*f.now.ahead.w);
    float3 p=ray*z+(f.now.eye.xyz-f.prior.eye.xyz);
    float depth=dot(p,f.prior.ahead.xyz);
    float2 v=float2(dot(p,f.prior.right.xyz)/f.prior.right.w,
                     dot(p,f.prior.up.xyz)/f.prior.ahead.w);
    return float3(.5f+v*float2(.5f,-.5f)/max(.01f,depth),depth);
}
inline float4 trackedColor(float2 pos,float expected,texture2d<half,access::read> last){
    int2 lo=int2(floor(pos));
    float2 f=fract(pos);
    float3 rgb=0.f;
    float sum=0.f;
    // Test depth before interpolation so even a single sky texel cannot
    // pull an outline into the moving canopy.
    float limit=min(.65f,.035f+.0035f*expected);
    for(int i=0;i<4;i++){
        int2 d=int2(i&1,i>>1);
        float4 sample=float4(last.read(uint2(lo+d)));
        float2 b=mix(1.f-f,f,float2(d));
        float w=b.x*b.y*(1.f-smoothstep(.5f*limit,limit,abs(sample.a-expected)));
        rgb+=w*sample.rgb;
        sum+=w;
    }
    return float4(rgb/max(sum,.0001f),sum);
}
kernel void blStableTerrain(texture2d<half,access::read> scene [[texture(0)]],
                            texture2d<half,access::read> raw [[texture(1)]],
                            texture2d<half,access::read> faces [[texture(2)]],
                            texture2d<half,access::read> field [[texture(3)]],
                            texture2d<half,access::read> prior [[texture(4)]],
                            texture2d<half,access::write> next [[texture(5)]],
                            constant BLViews& f [[buffer(0)]],constant uint& valid [[buffer(1)]],
                            device const uint *medium [[buffer(2)]],uint2 q [[thread_position_in_grid]]){
    uint2 size=uint2(scene.get_width(),scene.get_height());
    if(any(q>=size))return;
    float3 rgb=float3(scene.read(q).rgb);
    float z=medium[1]==0xffffffffu?trackedDepth(q,raw,faces,field):0.f;
    if(z<=0.f||!valid||any(q==0u)||any(q+1u>=size)){
        next.write(half4(half3(rgb),half(z)),q);return;
    }
    float3 prev=reprojectBlock((float2(q)+.5f)/float2(size),z,f);
    float2 pos=prev.xy*float2(size)-.5f;
    if(prev.z>.5f&&all(pos>=0.f)&&all(pos<float2(size-1u))){
        float4 old=trackedColor(pos,prev.z,prior);
        float motion=length(pos-float2(q));
        // Do not slowly soften a stopped camera, or smear a fast cut.
        float strength=smoothstep(.008f,.15f,motion)*(1.f-smoothstep(28.f,66.f,motion))
                      *smoothstep(.08f,.60f,old.a);
        if(strength>0.f){
            float3 low=rgb,high=rgb,mean=0.f,square=0.f;
            for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
                uint2 at=uint2(int2(q)+int2(x,y));
                float3 tap=float3(scene.read(at).rgb);
                low=min(low,tap);high=max(high,tap);
                mean+=tap;square+=tap*tap;
            }
            mean*=1.f/9.f;
            float3 sigma=sqrt(max(0.f,square*(1.f/9.f)-mean*mean));
            float3 radius=1.25f*sigma+.004f;
            float3 held=clamp(old.rgb,max(low,mean-radius),min(high,mean+radius));
            float3 diff=abs(old.rgb-held);
            float changed=max(diff.x,max(diff.y,diff.z));
            // A cut, block edit or change of illumination must win immediately.
            float react=1.f-smoothstep(.025f,.13f,changed);
            float alpha=mix(.56f,.82f,smoothstep(4.f,32.f,z));
            rgb=mix(rgb,held,alpha*strength*react);
        }
    }
    next.write(half4(half3(rgb),half(z)),q);
}
// Commit before the game's fence. Preserve sample alpha and leave every
// untracked sample untouched rather than replacing it with a resolved pixel.
fragment LitSurface blPublish(float4 position [[position]],float4 base [[color(0)]],
                              texture2d<half,access::read> filtered [[texture(0)]]){
    float4 h=float4(filtered.read(uint2(position.xy)));
    float4 c=h.a>0.f?float4(h.rgb,base.a):base;
    return LitSurface{c,c};
}
#endif
