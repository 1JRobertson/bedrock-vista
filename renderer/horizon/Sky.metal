// World units are blocks. Radiance stays linear until the display curve.
constant float PI=3.14159265359f;
inline float square(float x){return x*x;}
inline float fifth(float x){return x*x*x*x*x;}
inline float3 lin565(uint word) {
    float3 c=float3((word>>11)&31,(word>>5)&63,word&31)/float3(31,63,31);
    return c*c*(.78f+.22f*c);
}
inline float3 faceNormal(uint m) {
    switch((m>>21)&7u){
        case 0:return float3(1,0,0);
        case 1:return float3(-1,0,0);
        case 3:return float3(0,-1,0);
        case 4:return float3(0,0,1);
        case 5:return float3(0,0,-1);
        default:return float3(0,1,0);
    }
}
// Use explicit fused operations so fragment and compute projections
// agree even when a component of a grazing ray nearly cancels out.
inline float3 rayVector(float2 uv,constant Frame& f) {
    float2 xy=fma(uv,float2(2.f,-2.f),float2(-1.f,1.f));
    float3 d=fma(f.now.right.xyz,float3(xy.x*f.now.right.w),f.now.ahead.xyz);
    return fma(f.now.up.xyz,float3(xy.y*f.now.ahead.w),d);
}
inline float2 previous(float3 relative,constant Frame& f) {
    float3 before=project(f.prev,relative);
    return before.xy/max(before.z,.00001f)*float2(.5f,-.5f)+.5f;
}
inline float noise2(int2 p) {
    return float(scramble(uint(p.x)*23765173u+uint(p.y)*827171u)>>8)*5.96046448e-8f;
}
inline float wheat(float2 p){
    int2 c=int2(floor(p));
    float2 s=fract(p);s=s*s*(3.f-2.f*s);
    return mix(mix(noise2(c),noise2(c+int2(1,0)),s.x),
               mix(noise2(c+int2(0,1)),noise2(c+1),s.x),s.y);
}
inline float day(constant Frame& f){return smoothstep(-.115f,.105f,f.sun.y);}
inline float amber(constant Frame& f){
    float tint=1.f-smoothstep(.05f,.58f,f.sun.y);
#if HZ_CLIENT
    tint=max(tint,.916f*f.climate.w);
#endif
    return tint;
}
inline float3 sunshine(constant Frame& f){
    float3 temp=mix(float3(1.f,.93f,.81f),float3(1.10f,.42f,.162f),amber(f));
    return temp*mix(1.86f,1.49f,amber(f))*smoothstep(-.06f,.15f,f.sun.y)*(1.f-.82f*f.climate.x);
}
inline float3 skylight(constant Frame& f) {
    float3 v=mix(float3(.32f,.44f,.59f),float3(.244f,.217f,.30f),amber(f));
    return mix(float3(.027f,.055f,.127f),v,day(f))*(1.f-.33f*f.climate.x);
}
inline float cloudShape(float2 p,constant Frame& f,device const float2* cache=nullptr) {
    if(cache){int i=weatherIndex(p,cache);if(i>=0)return cache[i].x;}
    float2 uv=(floor(p*.25f)*4.f+f.now.eye.w*float2(3.31f,1.22f))*.0095f;
    float n=wheat(uv)*.66f+wheat(uv*2.7f+2.7f)*.235f+wheat(uv*6.1f+9.2f)*.105f;
    return n+f.climate.z*.38f+.17f*f.climate.x-.72f;
}
#if !HZ_CLIENT
kernel void windField(constant Frame& f [[buffer(0)]],device float2* cache [[buffer(1)]],
                      uint2 q [[thread_position_in_grid]]){
    int2 origin=int2(floor(f.now.eye.xz*.25f+f.now.ahead.xz*120.f))-384;
    if(all(q==0u))cache[0]=float2(origin);
    float2 world=4.f*float2(origin+int2(q));
    float cloud=cloudShape(world,f);
    float storm=f.climate.x>.002f?frontCell(world,f.now.eye.w):0.f;
    cache[1u+q.x+768u*q.y]=float2(cloud,storm);
    // The visible sky and the clouds casting shadows are far apart
    // when the sun is low. Predict a second patch around the slant
    // path to a typical receiver. A miss always evaluates the original
    // weather at the requested point.
    if(all(q<512u)){
        float2 light=f.sun.xz*((345.f-96.f)/max(.12f,f.sun.y));
        int2 sun=int2(floor((f.now.eye.xz+light)*.25f+f.now.ahead.xz*42.f))-256;
        if(all(q==0u))cache[1+768*768]=float2(sun);
        float2 at=4.f*float2(sun+int2(q));
        float clear=cloudShape(at,f);
        float front=f.climate.x>.002f?frontCell(at,f.now.eye.w):0.f;
        cache[2+768*768+q.x+512u*q.y]=float2(clear,front);
    }
}
#endif
inline float cloudVisibility(float3 p,constant Frame& f,device const float2* cache=nullptr) {
    float2 xy=p.xz+f.sun.xz*((352.f-p.y)/max(.11f,f.sun.y));
    float clear=1.f-(.58f+.22f*f.climate.x)*smoothstep(-.035f,.122f,cloudShape(xy,f,cache));
    if(f.climate.x<=.002f)return clear;
    return mix(clear,frontSun(p,f.sun.xyz,f.now.eye.w,cache),f.climate.x);
}
inline float forwardPhase(float mu,float g) {
    float t=1.f+g*g-2.f*g*mu;
    return (1.f-g*g)*rsqrt(t*t*t);
}
inline TransitSite fieldTransit(float3 p,constant Frame& f){
    return transitAt(p-f.now.eye.xyz,f.sun.xyz,f.transit);
}
inline float3 transitHaze(float3 dir,float3 end,constant Frame& f){
    // Composite a dark foreground and any lit air beyond it. The
    // distance weights integrate two exponential half-segments.
    float3 eye=f.now.eye.xyz;
    float range=distance(eye,end);
    float3 near=transitMist(dir,f.sun.xyz,fieldTransit(mix(eye,end,.21f),f),.42f*range);
    float3 far=transitMist(dir,f.sun.xyz,fieldTransit(mix(eye,end,.71f),f),1.42f*range);
    return mix(near,far,1.f/(1.f+exp(.5f*f.climate.y*range)));
}
inline float3 horizonSky(float3 d,constant Frame& f) {
    if(f.transit.w>0.f)return transitAir(d,f.sun.xyz,transitAt(0.f,f.sun.xyz,f.transit));
    float mu=dot(d,f.sun.xyz);
    float z=saturate(d.y);
    float3 edge=mix(float3(.59f,.769f,.978f),float3(1.24f,.515f,.277f),amber(f));
    float3 zenith=mix(float3(.068f,.298f,.725f),float3(.052f,.137f,.289f),amber(f));
    float path=1.f/(.089f+sqrt(z*z+.017f));
    float3 scatter=(1.f-exp(-path*float3(.175f,.234f,.314f)))*(.75f+.19f*mu*mu);
    float3 tint=mix(zenith,edge,scatter);
    float3 rain=float3(.2f,.27f,.32f)+.18f*(1.f-z);
    float3 sky=mix(float3(.007f,.020f,.06f)+float3(.025f,.038f,.062f)*square(1.f-z),
                   mix(tint,rain,f.climate.x),day(f));
    return sky+sunshine(f)*(.015f*forwardPhase(mu,.782f)+.13f*pow(saturate(mu),7.f));
}
inline float3 clouds(float3 sky,float3 d,float3 from,constant Frame& f,device const float2* cache=nullptr) {
    if(d.y<.025f||from.y>401.f)return sky;
    float amount=smoothstep(.025f,.19f,d.y);
    float2 stepToSun=6.f*f.sun.xz/max(.17f,f.sun.y);
    float3 light=sunshine(f),ambient=skylight(f);
    for(int j=2;j>=0;j--){
        float h=329.f+float(j)*9.f;
        if(h<from.y)continue;
        float2 p=from.xz+d.xz*((h-from.y)/d.y);
        float a=cloudShape(p,f,cache);
        float cover=smoothstep(float(j)*.048f,float(j)*.048f+.018f,a);
        if(cover<=0.f)continue;
        float trim=1.f-smoothstep(.045f,.176f,cloudShape(p+stepToSun,f,cache));
        float3 color=ambient*(1.06f+.24f*j-.44f*f.climate.x)+light*(trim*.68f+.073f*j+.05f);
        sky=mix(sky,color,amount*cover*.923f);
    }
    return sky;
}
inline float3 solarSky(float3 d,float3 eye,constant Frame& f,float cone){
    TransitSite origin=fieldTransit(eye,f);
    float3 sky=transitSky(d,f.sun.xyz,origin,f.now.eye.w,cone);
    if(d.y<.025f||eye.y>360.f)return sky;
    // Only clouds in front of the eye can obscure the corona. The
    // cloud shelf itself can still be in sunlight above the umbra.
    float3 sample=eye+d*((347.f-eye.y)/d.y);
    float opacity=smoothstep(.028f,.11f,cloudShape(sample.xz,f))*smoothstep(.025f,.18f,d.y);
    if(opacity>0.f){
        TransitSite site=fieldTransit(sample,f);
        float3 cloud=clouds(float3(.11f,.16f,.25f),d,eye,f);
        float3 tint=mix(transitFill(site)*.47f,transitSun(site),.25f);
        float limb=1.f-smoothstep(.959f,.988f,dot(d,f.sun.xyz));
        sky=mix(sky,cloud*tint,opacity*mix(.22f,.94f,limb));
    }
    return sky;
}
inline float3 skyColor(float3 d,float3 eye,constant Frame& f,device const float2* cache=nullptr) {
    if(f.transit.w>0.f)return solarSky(d,eye,f,2.f*f.now.ahead.w*f.sample.w);
    float3 sky=horizonSky(d,f);
    float mu=dot(d,f.sun.xyz);
    float disk=1.f-smoothstep(.83f*f.sun.w,f.sun.w,length(d-f.sun.xyz));
    sky+=sunshine(f)*(disk*20.f+pow(saturate(mu),400.f)*.31f);
    if(f.sun.y<.01f && d.y>.018f) {
        // Stereographic coordinates preserve the local shape of a
        // point near the horizon. Limit its footprint through an optic.
        float scale=526.f/(1.f+d.y);
        float2 p=d.xz*scale;
        int2 cell=int2(floor(p));
        float energy=smoothstep(.994f,.9999f,noise2(cell));
        float width=clamp(2.f*f.now.ahead.w*f.sample.w*scale*1.73f,.012f,.40f);
        float2 xy=fract(p)-.5f;
        float star=energy*(1.f-smoothstep(0.f,width,length(xy)));
        float moon=1.f-smoothstep(.022f,.025f,length(d+f.sun.xyz));
        float3 aurora=northern(d,f.now.eye.w);
        sky+=(aurora+(star*1.7f+moon*1.82f)*float3(.755f,.90f,1.f))*(1.f-day(f));
    }
    float3 result=clouds(sky,d,eye,f,cache);
    if(f.climate.x>.002f){
        float3 bank=frontSky(eye,d,f.sun.xyz,f.now.eye.w,sky,cache);
        result=mix(result,bank*mix(.112f,1.f,day(f)),f.climate.x);
    }
    return result;
}
inline float3 transmittance(float3 eye,float3 p,float dist,constant Frame& f) {
    float delta=(p.y-eye.y)/186.f;
    // Exact integral of exponential density along a straight segment,
    // with the finite horizontal limit for small vertical displacement.
    float integral=abs(delta)<.003f?1.f-.5f*delta:(1.f-exp(-delta))/delta;
    float optical=clamp(exp((80.f-eye.y)/186.f)*integral,.04f,2.f);
    float3 extinction=mix(float3(.64f,.81f,1.13f),float3(1.f),f.climate.x);
    return exp(-dist*f.climate.y*optical*extinction*(1.f+f.climate.x*6.8f));
}
inline float3 reflectedSky(float3 d,float3 p,constant Frame& f,device const float2* cache=nullptr){
    if(f.transit.w>0.f)return solarSky(d,p,f,max(.0065f,4.f*f.now.ahead.w*f.sample.w));
    // A water pixel integrates a small cone of cloud directions. A
    // thresholded voxel cloud here would act as an impulse, sparkling
    // on every distant crest. Use a wider coverage function at grazing
    // angles while keeping the visible cloud bank in the same place.
    float3 sky=horizonSky(d,f);
    // The same time, shape and bearing as the directly visible sky.
    // Occlusion has already been tested against both terrain ranges.
    if(f.sun.y<.01f){
        float3 light=northern(d,f.now.eye.w)*(1.f-day(f));
        sky+=light;
#if HZ_CLIENT
        // The forced polar sky in the game has no daytime cloud layer.
        if(f.sun.y<=-.2f)return sky;
#endif
    }
    if(d.y<=.022f || p.y>=328.f)return sky;
    float2 q=p.xz+d.xz*((337.f-p.y)/d.y);
    float a=cloudShape(q,f,cache);
    float width=.094f+.068f*saturate(.41f-d.y);
    float cover=smoothstep(-width,.072f+width,a)*smoothstep(.021f,.24f,d.y);
    float3 light=skylight(f)*1.14f+sunshine(f)*(.42f-.13f*saturate(a*3.f));
    float3 result=mix(sky,light,cover*.695f);
    if(f.climate.x>.002f){
        float3 bank=frontSky(p,d,f.sun.xyz,f.now.eye.w,sky,cache);
        result=mix(result,bank*mix(.112f,1.f,day(f)),f.climate.x);
    }
    return result;
}
inline float2 slopeNoise(float2 p){
    int2 i=int2(floor(p));
    float2 d=fract(p);
    float2 t=d*d*(3.f-2.f*d);
    float a=noise2(i),b=noise2(i+int2(1,0)),c=noise2(i+int2(0,1)),e=noise2(i+1);
    return 6.f*d*(1.f-d)*float2(mix(b-a,e-c,t.y),mix(c-a,e-b,t.x));
}
inline float3 waveNormal(float3 p,constant Frame& f) {
    const float2 a=float2(.83205f,.5547f),b=float2(-.351f,.9363f),c=float2(.214f,-.977f);
    float t=f.now.eye.w;
    // Project a pixel footprint onto the water. At grazing angles it
    // stretches along the view ray, so an isotropic distance fade leaves
    // bright stripes. Integrate each normal wave over that ellipse.
    float3 delta=p-f.now.eye.xyz;
    float footprint=length(delta)*f.now.ahead.w*f.sample.w*2.f;
    float2 stretch=delta.xz/max(abs(delta.y),.42f);
    float3 slope=float3(dot(stretch,a),dot(stretch,b),dot(stretch,c));
    float3 squareWidth=footprint*footprint*(1.f+slope*slope);
    float3 cycles=float3(1.8f,4.7f,10.2f);
    float3 filter=exp(-.237f*squareWidth*cycles*cycles);
    // Wind corrugates the surface in local patches. Modulate the
    // carrier phase to break up infinite, perfectly parallel bands.
    float2 current=p.xz-.57f*t*float2(.87f,.46f);
    float2 swell=slopeNoise(current*.295f);
    float2 ripple=slopeNoise(current*1.3f-float2(.84f,-.33f)*t);
    float2 phase=swell*1.17f+ripple*(.40f*filter.y);
    float2 g=.012f*filter.x*a*cos(dot(p.xz,a)*1.8f-4.202f*t+phase.x)
            +.010f*filter.y*b*cos(dot(p.xz,b)*4.7f-6.790f*t+phase.y)
            +.007f*filter.z*c*cos(dot(p.xz,c)*10.2f-10.003f*t-phase.x);
    float blur=square(footprint)*(1.f+.51f*dot(stretch,stretch));
    g+=swell*(.014f/(1.f+.46f*blur))+ripple*(.020f/(1.f+6.f*blur));
    g+=.006f*exp(-94.f*footprint*footprint*(1.f+dot(stretch,stretch)))*
         float2(cos(p.x*18.f-p.z*2.f+t*4.f),sin(p.z*22.f+p.x*6.f+t*8.f));
    if(f.climate.x>.01f) {
        float2 center=fract(p.xz*1.87f)-.5f;
        float cycle=fract(t*1.7f+noise2(int2(floor(p.xz*1.87f))));
        float d=length(center)-cycle*.47f;
        g+=center*exp(-d*d*450.f)*(.23f*cycle*f.climate.x);
    }
    return normalize(float3(-g.x,1,-g.y));
}
inline float3 waterNormal(float3 p,constant Frame& f,texture2d<half> slopes){
    // Near reflections and the illumination underneath them share
    // one set of facet normals. Integrate longer waves at distance.
    float r=distance(f.now.eye.xyz,p);
    if(r>=31.f)return waveNormal(p,f);
    float3 n=poolSurface(slopes,p.xz/16.f);
    if(r<=18.f)return n;
    return normalize(mix(n,waveNormal(p,f),smoothstep(18.f,31.f,r)));
}
inline float3 water(float3 p,float3 view,float3 reflected,float3 sun,float depth,
                    constant Frame& f,float fluxChange,float3 n,float3 bottom) {
    float nv=max(.001f,dot(n,view));
    float fresnel=.020373f+.979627f*fifth(1.f-nv);
    float3 transmit=exp(-float3(.46f,.158f,.122f)*depth/fast::sqrt(.4375f+.5625f*nv*nv));
    float3 ambient=skylight(f);
    if(f.transit.w>0.f)ambient*=transitFill(fieldTransit(p,f));
    float3 direct=sun*max(f.sun.y,.04f);
    float3 under=bottom*transmit*.885f*(ambient+direct*(1.f+.87f*fluxChange))+
        float3(.006f,.089f,.159f)*(1.f-transmit)*(ambient+direct);
    float3 h=normalize(view+f.sun.xyz);
    float nh=saturate(dot(h,n)),nl=saturate(dot(n,f.sun.xyz));
    float spread=.015f*smoothstep(42.f,238.f,distance(f.now.eye.xyz,p));
    float a=mix(.039f+spread,.124f,f.climate.x),a2=a*a;
    float distribution=a2/(PI*square(nh*nh*(a2-1.f)+1.f));
    float geometry=.5f/max(.0001f,nv*sqrt(nl*nl*(1.f-a2)+a2)+nl*sqrt(nv*nv*(1.f-a2)+a2));
    float spec=.020373f+.979627f*fifth(1.f-saturate(dot(view,h)));
    // During occultation the reflected environment already contains
    // the finite photosphere. A second point-source lobe would draw a
    // white streak directly through the dark center of the reflection.
    if(f.transit.w>0.f)return mix(under,reflected,fresnel);
    return mix(under,reflected,fresnel)+sun*min(7.f,spec*distribution*geometry*nl);
}
inline float3 display(float3 c,float exposure){
    float3 x=max(0.f,c*exposure);
    float3 tone=saturate(x*(1.75f*x+.077f)/(x*(1.69f*x+.56f)+.193f));
    float luma=dot(tone,float3(.2126f,.7152f,.0722f));
    return sqrt(saturate(mix(float3(luma),tone,1.027f)));
}
