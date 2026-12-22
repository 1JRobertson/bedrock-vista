#include "Flight.h"
#include <stdio.h>
#include <stdlib.h>
#define VERIFY(x) do{if(!(x)){fprintf(stderr,"Flight test failed at %d\n",__LINE__);exit(1);}}while(0)
typedef simd_float3 Point;
static VistaCloud sample(Point eye,double time,double rate){
    float angle=sin(.33*time);
    VistaCloud c={.seen=3,.projection=matrix_identity_float4x4,.rotation=matrix_identity_float4x4,
                  .fog={.6f,.83f,.957f,1.f}};
    c.projection.columns[0].x=.87f;c.projection.columns[1].y=1.556f;
    c.projection.columns[2]=(simd_float4){0,0,-1.00005f,-1};
    c.projection.columns[3]=(simd_float4){0,0,-.025f,0};
    c.rotation.columns[0]=(simd_float4){cosf(angle),0,sinf(angle),0};
    c.rotation.columns[2]=(simd_float4){-sinf(angle),0,cosf(angle),0};
    c.vault=simd_mul(c.projection,c.rotation);
    c.offset=(Point){-520.f+vistaWrap(rate*time-eye.x+7.73),192.33f-eye.y,-520.f+vistaWrap(-eye.z+8.)};
    return c;
}
static void trial(double rate,int direction){
    VistaFlight flight={0};
    uint64_t epoch=10000000000ull;
    Point start={24.25f,140,87.25f},eye=start;
    VistaCloud c=sample(start,0,rate);
    VERIFY(!vistaGlide(&flight,&c,start,epoch,2,&eye));
    int n=0;
    for(;n<480;n++){
        double t=n*.008;
        c=sample(start,t,rate);
        VERIFY(vistaWind(&flight,&c,start,epoch+n*8000000ull,2));
    }
    VERIFY(flight.measurements>=3&&fabs(flight.rate-rate)<.0002);
    double worst=0;
    for(int j=0;j<3020;j++,n++){
        double t=n*.008,u=(j+1)*.008;
        Point where=start+(Point){direction*12.25*u,6.1*u,-9.25*u};
        c=sample(where,t,rate);
        uint64_t now=epoch+n*8000000ull;
        VERIFY(vistaGlide(&flight,&c,eye,now,2,&eye));
        worst=fmax(worst,simd_distance(eye,where));
    }
    if(worst>=.002)fprintf(stderr,"Drift %.6f, worst lateral error %.7f\n",flight.rate,worst);
    VERIFY(worst<.002);
    uint64_t t=epoch+n*8000000ull;
    Point same=eye;
    VERIFY(vistaGlide(&flight,&c,eye,t,2,&same)&&simd_distance(same,eye)==0);
    VERIFY(!vistaGlide(&flight,&c,eye,t+10000000,3,&same));
    VERIFY(!vistaGlide(&flight,&c,eye,t+240000000,2,&same));
    VistaFlight stale=flight;stale.ground=t-31000000000ull;
    VERIFY(!vistaGlide(&stale,&c,eye,t+10000000,2,&same));
    VistaCloud fault=c;fault.seen=1;VERIFY(!vistaLens(&fault));
    fault=c;fault.vault.columns[1].x+=.15f;VERIFY(!vistaLens(&fault));
    fault=c;fault.rotation.columns[2].z=NAN;VERIFY(!vistaLens(&fault));
    fault=c;fault.fog.w=.9f;VERIFY(!vistaLens(&fault));
    fault=c;fault.offset.y+=73.f;VERIFY(!vistaGlide(&flight,&fault,eye,t+10000000,2,&same));
    fault=c;fault.offset.z+=4.f;VERIFY(!vistaGlide(&flight,&fault,eye,t+10000000,2,&same));
    printf("Cloud grid drift %.3f east %d, 3020 poses, peak error %.7f, pause and rejection controls passed\n",
           rate,direction,worst);
}
static void hover(void){
    VistaFlight lock={0};
    Point start={11.7f,171.f,35.2f},position=start;
    uint64_t epoch=7000000000ull;
    int step=0;
    for(;step<400;step++){
        VistaCloud c=sample(start,step*.01,-.4);
        VERIFY(vistaWind(&lock,&c,start,epoch+step*10000000ull,3));
    }
    lock.rate-=.004; // A deliberately biased calibration.
    double worst=0.;
    for(;step<20400;step++){
        VistaCloud c=sample(start,step*.01,-.4);
        VERIFY(vistaGlide(&lock,&c,position,epoch+step*10000000ull,3,&position));
        worst=fmax(worst,simd_distance(position,start));
    }
    VERIFY(worst<.002&&lock.rest>199000000000ull);
    int accepted=0;
    for(int j=1;j<3400;j++,step++){
        Point actual=start+(Point){0,0,.098f*j};
        VistaCloud c=sample(actual,step*.01,-.4);
        if(!vistaGlide(&lock,&c,position,epoch+step*10000000ull,3,&position))break;
        accepted++;
    }
    VERIFY(accepted>2850&&accepted<=3000);
    printf("200 s hover, worst error %.7f, stopped after %.2f s of continuous travel\n",worst,accepted*.01);
}
int main(void){
    trial(-.6,1);trial(-1.17,0);trial(.38,-1);trial(0,0);hover();return 0;
}
