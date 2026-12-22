#pragma once
#include <math.h>
#include <stdint.h>
#include <simd/simd.h>

// Two independent world draws. One supplies the combined sky matrix,
// the other separates projection and rotation and moves a 16-block grid
// below it. A phase observed on a registered terrain pass can continue a
// short flight. Neither signal can identify a world or establish a fix.
typedef struct {
    simd_float4x4 vault,projection,rotation;
    simd_float3 offset;
    simd_float4 fog;
    unsigned seen;
} VistaCloud;
typedef struct {
    uint64_t sample,ground,stamp,window,rest;
    unsigned generation,measurements;
    double phase,rate,advance;
    simd_float3 previous,eye;
    double east,north;
    float plane;
    double holdEast,holdNorth;
    float holdY;
    int steady;
} VistaFlight;

static inline int vistaLens(const VistaCloud* c){
    if(c->seen!=3)return 0;
    simd_float4x4 p=c->projection,r=c->rotation;
    float a=p.columns[0].x,b=p.columns[1].y;
    if(!(a>.1f&&a<8.f&&b>.2f&&b<9.f&&p.columns[2].z>=-1.1f&&p.columns[2].z<=-1.f&&
        p.columns[2].w==-1.f&&p.columns[3].z>=-1.f&&p.columns[3].z<0.f&&p.columns[3].w==0.f))return 0;
    if(!(simd_length(r.columns[3]-(simd_float4){0,0,0,1})<.00001f &&
         simd_length(simd_cross(r.columns[0].xyz,r.columns[1].xyz)-r.columns[2].xyz)<.0002f))return 0;
    for(unsigned k=0;k<3;k++)if(!(fabsf(simd_length(r.columns[k].xyz)-1.f)<.0002f&&
                                 fabsf(r.columns[k].w)<.00001f))return 0;
    simd_float4x4 q=simd_mul(p,r);
    for(unsigned k=0;k<4;k++)if(!(simd_length(c->vault.columns[k]-q.columns[k])<.0002f))return 0;
    return simd_length(c->offset)<1450.f&&simd_length(c->fog)<4.f&&c->fog.w==1.f;
}
static inline double vistaWrap(double x){return x-16.*round(x/16.);}
static inline int vistaWind(VistaFlight* lock,const VistaCloud* c,simd_float3 eye,
                            uint64_t now,unsigned generation){
    if(!vistaLens(c)||!isfinite(simd_length(eye)))return 0;
    simd_float3 o=c->offset;
    float plane=o.y+eye.y;
    // At this ABI the cloud floor is a third of a block above a grid
    // boundary. Validate it with the actual eye before accepting drift.
    if(fabs(vistaWrap((double)eye.z+o.z))>.01||fabs(vistaWrap(plane-.33))>.01)return 0;
    double phase=(double)o.x+eye.x;
    if(lock->generation!=generation||!lock->ground||now<=lock->ground||
       now-lock->ground>350000000ull||fabsf(lock->plane-plane)>.012f){
        *lock=(VistaFlight){.sample=now,.generation=generation,.phase=phase};
    }
    double duration=(double)(now-lock->sample)*1.e-9;
    if(duration>=.65){
        double rate=vistaWrap(phase-lock->phase)/duration;
        if(isfinite(rate)&&fabs(rate)<3.2){
            if(!lock->measurements||fabs(rate-lock->rate)>.09){
                lock->rate=rate;lock->measurements=1;
            }else{
                lock->rate+=(rate-lock->rate)*.25;
                if(lock->measurements<64)lock->measurements++;
            }
        }else lock->measurements=0;
        lock->sample=now;lock->phase=phase;
    }
    lock->ground=lock->stamp=now;
    lock->plane=plane;lock->previous=o;lock->eye=eye;
    lock->east=lock->north=lock->advance=0.;
    lock->window=now;lock->rest=0;lock->steady=1;
    lock->holdEast=lock->holdNorth=0.;lock->holdY=eye.y;
    return 1;
}

static inline int vistaGlide(VistaFlight* lock,const VistaCloud* c,simd_float3 previous,
                             uint64_t now,unsigned generation,simd_float3* result){
    if(!vistaLens(c)||lock->generation!=generation||lock->measurements<2||
       !lock->ground||now<=lock->stamp||now-lock->stamp>225000000ull||
       now-lock->ground-lock->rest>30000000000ull)return 0;
    simd_float3 d=lock->previous-c->offset;
    double elapsed=(double)(now-lock->stamp)*1.e-9;
    // A pause freezes the cloud layer too. Only integrate the learned
    // wind while its texture grid advances.
    double advance=lock->advance+(d.x==0.f&&d.y==0.f&&d.z==0.f?0.:elapsed);
    double east=lock->east+vistaWrap(d.x),north=lock->north+vistaWrap(d.z);
    double dx=east+lock->rate*advance;
    // Charge the time limit to motion. A stable hover observes the
    // cloud drift locally. Require the full track in a window to stay
    // within the wind tolerance before cancelling its accumulated bias.
    // Even a short excursion which returns to the start is motion.
    float y=lock->plane-c->offset.y;
    int still=lock->steady&&fabs(dx-lock->holdEast)<.032&&fabs(north-lock->holdNorth)<.001&&
              fabsf(y-lock->holdY)<.001f;
    int reset=now-lock->window>=750000000ull;
    if(reset&&still){east+=lock->holdEast-dx;dx=lock->holdEast;}
    double unfiltered=dx;
    // Retain the known position during small timing jitter. Blend
    // smoothly out of the uncertainty interval for horizontal flight.
    double guard=fmin(.19,.018+.008*(double)(now-lock->ground-lock->rest)*1.e-9);
    // A fast lateral step is already distinguishable in this frame.
    double step=fabs(vistaWrap(d.x)+lock->rate*(advance-lock->advance));
    double motion=fmin(1.,fmax(0.,(step-.012)/.025));
    dx*=fmax(motion,fmin(1.,fmax(0.,(fabs(dx)-guard)/(2.*guard))));
    simd_float3 eye={lock->eye.x+(float)dx,lock->plane-c->offset.y,lock->eye.z+(float)north};
    if(!(simd_distance(eye,previous)<fmin(4.,fmax(.94,38.*elapsed))))return 0;
    if(reset){
        if(still)lock->rest+=now-lock->window;
        lock->window=now;lock->steady=1;
        lock->holdEast=unfiltered;lock->holdNorth=north;lock->holdY=y;
    }else lock->steady=still;
    lock->east=east;lock->north=north;lock->advance=advance;
    lock->stamp=now;lock->previous=c->offset;
    *result=eye;return 1;
}
