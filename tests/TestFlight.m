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
        VERIFY(vistaWind(&flight,&c,start,epoch+n*8000000ull,2,start,flight.stamp));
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
        VERIFY(vistaWind(&lock,&c,start,epoch+step*10000000ull,3,start,lock.stamp));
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
static void landing(void){
    VistaFlight lock={0};
    Point eye={520.5f,142.f,51.6f};
    uint64_t t=1000000000;
    for(int i=0;i<=150;i++,t+=10000000){
        VistaCloud c=sample(eye,i*.01,-.4);
        VERIFY(vistaWind(&lock,&c,eye,t,8,eye,lock.stamp));
    }
    Point high=eye+(Point){-1.25f,-.13f,0};
    VistaCloud c=sample(high,1.51,-.4);
    VERIFY(vistaGlide(&lock,&c,eye,t,8,&eye));
    VERIFY(simd_distance(eye,high)<.002f);
    const float advance[]={1.155f,7.372f,6.074f,1.081f,1.298f,1.240f,.998f};
    const int micros[]={28740,266730,217050,16600,33320,17670,17360};
    for(int i=0;i<7;i++){
        Point step={-advance[i],-.10f*advance[i],0};
        uint64_t next=t+1000ull*micros[i];
        c=sample(eye+step,(next-1000000000)*1.e-9,-.4);
        VERIFY(vistaLanding(&lock,&c,eye,step,t,next,8,0));
        VERIFY(!vistaLanding(&lock,&c,eye,step,t,next,9,0));
        VERIFY(!vistaLanding(&lock,&c,eye,step,t-1,next,8,0));
        VERIFY(!vistaLanding(&lock,&c,eye,-step,t,next,8,0));
        VistaCloud fault=c;fault.seen=1;
        VERIFY(!vistaLanding(&lock,&fault,eye,step,t,next,8,0));
        fault=c;fault.offset.z+=1.f;
        VERIFY(!vistaLanding(&lock,&fault,eye,step,t,next,8,0));
        eye+=step;t=next;
        VERIFY(vistaWind(&lock,&c,eye,t,8,eye-step,t-1000ull*micros[i]));
    }
    VistaCourse course={0};
    Point recovered={0},wrapped={6.04f,-1.06f,0},actual={-9.96f,-1.06f,0};
    VERIFY(!vistaCourseStep(course,wrapped,.45f,&recovered));
    for(int i=0;i<60;i++)vistaCourseUpdate(&course,actual/27.f,.45f/27.f);
    VERIFY(vistaCourseStep(course,wrapped,.45f,&recovered));
    VERIFY(simd_distance(actual,recovered)<.001f);
    c=sample(eye+actual,(t-1000000000)*1.e-9+.45,-.4);
    VERIFY(vistaLanding(&lock,&c,eye,recovered,t,t+450000000,8,1));
    VERIFY(!vistaLanding(&lock,&c,eye,wrapped,t,t+450000000,8,0));
    VERIFY(!vistaCourseStep(course,-wrapped,.45f,&recovered));
    VERIFY(!vistaCourseStep(course,wrapped,.85f,&recovered));
    c.offset.y+=16.f;
    VERIFY(!vistaLanding(&lock,&c,eye,actual,t,t+450000000,8,1));
    puts("Sparse 450 ms glide recovered the correct section and rejected inconsistent positions.");
    puts("Seven Elytra shoreline steps accepted. Stale, reversed and mismatched controls rejected.");
}
static void intermittentTerrain(void){
    VistaFlight lock={0};
    Point start={520.5f,246.f,51.5f},last=start;
    const Point velocity={-24.f,-2.4f,0};
    uint64_t now=10000000000ull;
    for(int i=-180;i<=0;i++,now+=16666667ull){
        VistaCloud c=sample(start,i/60.,-.6);
        VERIFY(vistaWind(&lock,&c,start,now,4,start,lock.stamp));
    }
    for(int i=1;i<=1380;i++,now+=16666667ull){
        Point actual=start+velocity*(i/60.f);
        VistaCloud c=sample(actual,i/60.,-.6);
        // Four returning terrain frames followed by half a second
        // without draws, then two more short gaps during the descent.
        if(i==1201){
            for(int fault=0;fault<4;fault++){
                VistaFlight copy=lock;
                Point prior=last;
                if(fault==0)prior.z+=1.f;
                VERIFY(vistaWind(&copy,&c,actual,now+(fault==1?250000000ull:0),
                                 fault==2?5:4,prior,lock.stamp-(fault==3)));
                VERIFY(copy.measurements==0);
            }
        }
        if(i<=1200||(i>=1205&&i<1236)||(i>=1259&&i<1282)||(i>=1300&&i<1312)){
            VERIFY(vistaGlide(&lock,&c,last,now,4,&last));
            VERIFY(simd_distance(last,actual)<.003f);
        }else{
            VERIFY(vistaWind(&lock,&c,actual,now,4,last,lock.stamp));
            VERIFY(lock.measurements>=2&&fabs(lock.rate+.6)<.001);
            last=actual;
        }
    }
    puts("Intermittent terrain kept all 1380 descent poses. Stale and conflicting handoffs rejected.");
}
int main(void){
    trial(-.6,1);trial(-1.17,0);trial(.38,-1);trial(0,0);hover();landing();intermittentTerrain();return 0;
}
