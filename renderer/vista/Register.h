#pragma once
#include "Format.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// A camera-relative model matrix is ambiguous by any multiple of 16.
// Resolve that ambiguity from independently observed, upward-facing block
// tops. No game memory offsets, seed synthesis or world-file access here.
// The exact same C routine runs in the adapter and in the replay tests.
typedef struct {
    int shift[3]; // whole blocks to add to the provisional world position
    unsigned hits,runnerUp,total,land,tiles,overlap,agreed;
    int valid;
    unsigned waterAgreement,submerged;
    // Independent exposed faces beneath surveyed tops. Continuation
    // only, never a vote for initial placement or correction.
    unsigned underlay;
} VistaMatch;

// The fixed survey stores the water surface. The opaque pass can expose
// the lakebed instead. Only discount those lower faces when the water
// itself corroborates the tracked pose. Never use them to acquire a fix.
static inline int vistaSurveyConflict(VistaMatch m){
    // Beyond the fine field there may be nothing to compare against.
    // Unmapped columns cannot contradict a continuous camera track.
    unsigned evidence=m.overlap;
    if(m.waterAgreement>=48 && m.waterAgreement==m.total-m.land)
        evidence-=m.submerged;
    return evidence>=168 && m.hits*3<evidence;
}
typedef struct {int16_t y;uint16_t type;} VistaTop;
typedef struct {int8_t dx,dz;uint16_t cell;VistaTop top;} VistaProbe;
enum {VProbeCount=320,VProbeWater=64,VProbeEdge=512};
static inline unsigned vistaMix(unsigned v){
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;
    return v^(v>>16);
}
static inline int vistaFloor16(int x){return x>=0?x/16:-1-(-1-x)/16;}
// A fixed survey has contiguous 321-word pages. The client can also
// recognize a place using only previously observed, disjoint 256-cell
// pages. Missing cells cast no vote and never overwrite an observation.
typedef struct {int begin,end;} VistaInterval;
static inline void vistaInterval(VistaInterval* ranges,int x,int z,int width,int height){
    for(int b=z>16?z-16:0;b<height && b<=z+16;b++){
        VistaInterval* r=&ranges[b];
        int lo=x>16?x-16:0,hi=x+17<width?x+17:width;
        if(!r->end||lo<r->begin)r->begin=lo;
        if(hi>r->end)r->end=hi;
    }
}
static inline uint32_t vistaTopAt(const uint32_t* table,const uint32_t* const* sparse,
                                  const int32_t* rect,unsigned x,unsigned z,unsigned cell){
    if(x>=(unsigned)rect[2]||z>=(unsigned)rect[3])return 0;
    unsigned index=z*(unsigned)rect[2]+x;
    if(sparse)return sparse[index]?sparse[index][cell]:0;
    const uint32_t* tile=table+index*321;
    return tile[320]?tile[cell]:0;
}
// A small island can be the only recognizable ground among thousands
// of lakebed triangles. Look for one unambiguous shoreline in the full
// grid before releasing it. Unlike a vote from the open sea this requires
// the exact shape, relief and waterline of a 16 x 16 patch. Fixed maps
// only. Reject competing locations, even when one receives more votes.
static inline void vistaShore(const VistaTop* grid,const int* base,const uint32_t* table,
                              const int32_t* rect,VistaMatch* result){
    int found=0,shift[3]={0};
    unsigned tested=0;
    for(int dz=-16;dz<16;dz++)for(int dx=-16;dx<16;dx++){
        const VistaTop* page=grid+(dz+16)*16*512+(dx+16)*16;
        unsigned wet=0,dry=0;
        int line=0;
        for(unsigned i=0;i<256;i++){
            VistaTop t=page[(i>>4)*512+(i&15)];
            if(t.type==4){
                if(wet&&t.y!=line){wet=0;break;}
                line=t.y;wet++;
            }
        }
        if(wet<16||wet>192)continue;
        unsigned cell[256];
        for(unsigned i=0;i<256;i++){
            VistaTop t=page[(i>>4)*512+(i&15)];
            if(t.type&&t.type!=4&&t.y>line)cell[dry++]=i;
        }
        if(dry<64)continue;
        if(++tested>12)return;
        for(int z=0;z<80;z++)for(int x=0;x<80;x++){
            const uint32_t* tile=table+(z*80+x)*321;
            if(!tile[320])continue;
            int height=0;
            unsigned agree=0,levels=0;
            for(unsigned j=0;j<dry;j++){
                unsigned i=cell[j];
                VistaTop t=page[(i>>4)*512+(i&15)];
                unsigned k=(tile[i]>>9)&31;
                int h=(int)(tile[i]&511)-64-t.y;
                if(k!=6&&k&&(t.type!=2||k==5)&&h%16==0&&(!agree||height==h)){
                    height=h;agree++;
                    levels|=1u<<((t.y-line)&31);
                }
                if((j+1-agree)*8>dry)break;
            }
            if(agree*8<dry*7||__builtin_popcount(levels)<6)continue;
            unsigned coast=0;
            for(unsigned i=0;i<256;i++){
                if(page[(i>>4)*512+(i&15)].type==4&&((tile[i]>>9)&31)==6&&
                   (int)(tile[i]&511)-64==line+height)coast++;
            }
            if(coast*8<wet*7)continue;
            int delta[3]={16*(rect[0]+x-dx-base[0]),height-16*base[1],16*(rect[1]+z-dz-base[2])};
            if(found&&memcmp(shift,delta,sizeof shift))return;
            memcpy(shift,delta,sizeof shift);found=1;
        }
    }
    if(found){
        result->valid=1;result->tiles=1;
        memcpy(result->shift,shift,sizeof shift);
    }
}
// Optionally keep the highest actual solid face as well as the visible
// surface. A water sheet can otherwise mask every distinctive observation.
static inline VistaTop* vistaProbeLayers(const VistaVertex* mesh,size_t count,const float* eye,int* base,
                                          VistaTop* ground){
    if(!mesh||!eye||count%3||count>VMaxRecords)return NULL;
    float relative[3];
    for(int d=0;d<3;d++){
        if(!isfinite(eye[d])||fabsf(eye[d])>30000000.f)return NULL;
        base[d]=(int)floorf(eye[d]/16.f);relative[d]=eye[d]-16.f*base[d];
    }
    VistaTop* grid=(VistaTop*)calloc(VProbeEdge*VProbeEdge,sizeof(VistaTop));
    if(!grid)return NULL;
    for(size_t j=0;j<count;j+=3){
        unsigned k=mesh[j].color>>24;
        if(k==0||k==3||k>4)continue;
        const float* a=mesh[j].xyz;
        const float* b=mesh[j+1].xyz;
        const float* c=mesh[j+2].xyz;
        if(!(fabsf(a[1]-b[1])<.016f && fabsf(a[1]-c[1])<.016f))continue;
        float area=(b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]);
        if(!(area>.78f&&area<1.21f))continue;
        float x=relative[0]+(a[0]+b[0]+c[0])/3.f;
        float y=relative[1]+a[1];
        float z=relative[2]+(a[2]+b[2]+c[2])/3.f;
        if(!(fabsf(x)<256.f&&fabsf(z)<256.f&&fabsf(y)<768.f))continue;
        int h=(int)lroundf(y);
        if(fabsf(y-h)>(k==4?.27f:.043f))continue;
        size_t loc=(size_t)(256+(int)floorf(z))*512+256+(int)floorf(x);
        VistaTop* dst=&grid[loc];
        if(!dst->type||dst->y<h){dst->y=(int16_t)h;dst->type=(uint16_t)k;}
        if(ground&&k!=4){
            dst=&ground[loc];
            if(!dst->type||dst->y<h){dst->y=(int16_t)h;dst->type=(uint16_t)k;}
        }
    }
    return grid;
}
static inline VistaTop* vistaProbeGrid(const VistaVertex* mesh,size_t count,const float* eye,int* base){
    return vistaProbeLayers(mesh,count,eye,base,NULL);
}
static inline VistaMatch vistaLocate(const VistaVertex* mesh,size_t count,const float* eye,
                                    const uint32_t* table,const int32_t* rect,
                                    const uint32_t* const* sparse,const VistaInterval* ranges){
    VistaMatch result={{0,0,0},0,0,0,0,0,0,0,0,0,0,0};
    if(!mesh||!eye||!rect||count%3||count>VMaxRecords||
       labs((long)rect[0])>1876100||labs((long)rect[1])>1876100)return result;
    if(sparse) {
        if(!ranges||rect[2]<1||rect[3]<1||rect[2]>1217||rect[3]>1217)return result;
    }else if(!table||ranges||rect[2]!=80||rect[3]!=80)return result;
    int base[3];
    VistaTop* grid=vistaProbeGrid(mesh,count,eye,base);
    if(!grid)return result;
    // Stratify by material so miles of flat ocean cannot supply a fix.
    VistaProbe selected[VProbeCount];
    unsigned land=0,water=0;
    for(unsigned i=0;i<VProbeEdge*VProbeEdge;i++){
        VistaTop t=grid[i];
        if(!t.type)continue;
        int x=(int)(i%512)-256,z=(int)(i/512)-256;
        unsigned n=t.type==4?++water:++land;
        unsigned limit=t.type==4?VProbeWater:VProbeCount-VProbeWater;
        unsigned at=n<=limit?n-1:vistaMix(n^i^0x33b0815du)%n;
        if(at>=limit)continue;
        if(t.type==4)at+=VProbeCount-VProbeWater;
        VistaProbe p={(int8_t)vistaFloor16(x),(int8_t)vistaFloor16(z),(uint16_t)((x&15)+16*(z&15)),t};
        selected[at]=p;
    }
    if(land<40){free(grid);return result;}
    if(land>VProbeCount-VProbeWater)land=VProbeCount-VProbeWater;
    if(water>VProbeWater)water=VProbeWater;
    memmove(selected+land,selected+VProbeCount-VProbeWater,water*sizeof(VistaProbe));
    unsigned size=land+water;
    result.land=land;result.total=size;
    // Each 2D candidate votes for its possible vertical translations.
    // A histogram replaces a third loop over all vertical sections.
    for(int z=0;z<rect[3];z++)for(int x=ranges?ranges[z].begin:0;x<(ranges?ranges[z].end:rect[2]);x++){
        uint16_t votes[96]={0};
        unsigned best=0;
        int dy=0;
        for(unsigned j=0;j<size;j++){
            const VistaProbe* p=&selected[j];
            unsigned a=(unsigned)(x+p->dx),b=(unsigned)(z+p->dz);
            uint32_t v=vistaTopAt(table,sparse,rect,a,b,p->cell),k=(v>>9)&31;
            if(!v)continue;
            int height=(int)(v&511)-64-p->top.y;
            int same=((p->top.type==4)==(k==6))&&(p->top.type!=2||k==5);
            if(x+rect[0]==base[0]&&z+rect[1]==base[2]){
                result.overlap++;
                if(same&&height==16*base[1]){
                    result.agreed++;
                    if(k==6)result.waterAgreement++;
                }else if(k==6&&p->top.type!=4&&height>16*base[1]){
                    result.submerged++;
                }
            }
            if(!same)continue;
            if(height%16||height<-512||height>=1024)continue;
            unsigned n=++votes[(height+512)/16];
            if(n>best){best=n;dy=height;}
        }
        if(best>result.hits){
            result.runnerUp=result.hits;result.hits=best;
            result.shift[0]=16*(x+rect[0]-base[0]);
            result.shift[1]=dy-16*base[1];
            result.shift[2]=16*(z+rect[1]-base[2]);
        }else if(best>result.runnerUp)result.runnerUp=best;
    }
    int majority=result.hits*100>=size*58 && result.hits>=result.runnerUp+size/5;
    // A sparse map can have a small, very distinctive common shoreline.
    // Unknown cells give no information either way. Require a separated
    // peak, enough *known* land, varied elevations and independent pages.
    if(!majority&&(!sparse||result.hits<48||result.hits<result.runnerUp+24)){
        if(!sparse&&water>=16&&land>=64)vistaShore(grid,base,table,rect,&result);
        free(grid);return result;
    }
    unsigned landMatches=0,known=0,distinct=0;
    int elevations[6]={0};
    uint32_t rows[32]={0};
    for(unsigned j=0;j<land;j++){
        VistaProbe p=selected[j];
        unsigned x=(unsigned)(base[0]+result.shift[0]/16-rect[0]+p.dx);
        unsigned z=(unsigned)(base[2]+result.shift[2]/16-rect[1]+p.dz);
        uint32_t v=vistaTopAt(table,sparse,rect,x,z,p.cell);
        if(v)known++;
        if(!v||((v>>9)&31)==6||(((v>>9)&31)!=5&&p.top.type==2))continue;
        if((int)(v&511)-64!=p.top.y+result.shift[1]+16*base[1])continue;
        landMatches++;
        if(distinct<6){
            unsigned i=0;
            for(;i<distinct&&elevations[i]!=p.top.y;i++){}
            if(i==distinct)elevations[distinct++]=p.top.y;
        }
        unsigned bit=1u<<(p.dx+16);
        if(!(rows[p.dz+16]&bit)){rows[p.dz+16]|=bit;result.tiles++;}
    }
    result.valid=(majority && landMatches*2>land && result.tiles>=3) ||
                 (sparse && landMatches>=48 && landMatches*100>=known*88 &&
                  result.hits>=result.runnerUp+24 && result.tiles>=5 && distinct==6);
    if(!result.valid&&!sparse&&water>=16&&land>=64)vistaShore(grid,base,table,rect,&result);
    free(grid);
    return result;
}
static inline VistaMatch vistaRegister(const VistaVertex* mesh,size_t count,const float* eye,
                                       const uint32_t* table,const int32_t* rect){
    return vistaLocate(mesh,count,eye,table,rect,NULL,NULL);
}
