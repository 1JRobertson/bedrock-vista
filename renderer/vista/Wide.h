#pragma once
#include "Register.h"
#include "ProfileBook.h"

// The renderer learns no absolute coordinates from the save or process.
// A submitted mesh determines position modulo one chunk. Sixteen fixed
// probes per chunk have a translation-invariant residue (height mod 16).
// Use them to shortlist candidates, never to establish a camera pose.
// Reject a non-unique answer and require independent full-column checks.
typedef struct {
    const uint32_t* index;     // immutable two-word surface directory
    const uint32_t* data;      // immutable dictionary payload, not the overrides
    const uint64_t* signatures;
    int32_t region[4];
    size_t words;
    int encoded;
} VistaWide;
typedef struct {int dx,dz;unsigned merit;uint64_t heights,mask;} VistaPatch;
static inline uint32_t vistaReadTop(const VistaWide* w,unsigned addr,unsigned c){
    unsigned at=w->index[addr*2],spec=w->index[addr*2+1];
    if(!at)return 0;
    unsigned bits=spec&15u;
    if(bits>8)return 0;
    size_t start=at+8u*bits;
    if(start>=w->words)return 0;
    if(!bits)return w->data[start];
    unsigned i=c*bits;
    size_t pos=at+(i>>5);
    uint64_t pair=w->data[pos]|((uint64_t)w->data[pos+1]<<32);
    unsigned code=(unsigned)(pair>>(i&31u))&((1u<<bits)-1u);
    unsigned width=w->encoded?vistaPaletteWidth(spec):32u;
    if(code>((spec>>8)&255u)||start+((code+1u)*width+31u)/32u>w->words)return 0;
    return w->encoded?vistaPaletteRead(w->data+start,code,spec):w->data[start+code];
}
static inline uint64_t vistaSignature(const VistaWide* w,unsigned addr){
    uint64_t value=0;
    for(unsigned i=0;i<16;i++)value|=(uint64_t)(vistaReadTop(w,addr,vistaKeyCell(i))&15u)<<(i*4);
    return value;
}
static inline unsigned vistaSignatureMisses(uint64_t bits){
    bits|=bits>>2;bits|=bits>>1;
    return (unsigned)__builtin_popcountll(bits&0x1111111111111111ull);
}
static inline const VistaTop* vistaPatchBase(const VistaTop* grid,int x,int z){
    return grid+(z+16)*16*VProbeEdge+(x+16)*16;
}
static inline VistaTop vistaProbeCell(const VistaTop* patch,unsigned cell){
    return patch[(cell>>4)*VProbeEdge+(cell&15)];
}
static inline unsigned vistaPatches(const VistaTop* grid,VistaPatch* best,unsigned limit){
    unsigned count=0;
    for(int dz=-16;dz<16;dz++)for(int dx=-16;dx<16;dx++){
        const VistaTop* t=vistaPatchBase(grid,dx,dz);
        uint64_t key=0,mask=0;
        unsigned levels=0,dry=0;
        for(unsigned k=0;k<16;k++){
            VistaTop v=vistaProbeCell(t,vistaKeyCell(k));
            if(!v.type)continue;
            key|=(uint64_t)(v.y&15)<<(4*k);
            mask|=15ull<<(4*k);
            if(v.type!=4){dry++;levels|=1u<<(v.y&31);}
        }
        unsigned distinct=(unsigned)__builtin_popcount(levels);
        if(dry<4||distinct<2||__builtin_popcountll(mask)<40)continue;
        unsigned merit=distinct*20+dry+(unsigned)__builtin_popcountll(mask);
        unsigned i=count;
        while(i&&best[i-1].merit<merit)i--;
        if(i==limit)continue;
        if(count<limit)count++;
        if(count>i+1)memmove(best+i+1,best+i,(count-i-1)*sizeof(*best));
        VistaPatch sample={dx,dz,merit,key,mask};best[i]=sample;
    }
    return count;
}
static inline int vistaValidatePatch(const VistaWide* w,const VistaTop* grid,
                                     int x,int z,VistaPatch sample,int* height,unsigned* correct,
                                     unsigned* examined,int* shore){
    unsigned width=(unsigned)w->region[2],rows=(unsigned)w->region[3];
    x+=sample.dx;z+=sample.dz;
    if((unsigned)x>=width||(unsigned)z>=rows)return 0;
    unsigned addr=(unsigned)z*width+(unsigned)x;
    if(!w->index[addr*2]||
       vistaSignatureMisses((w->signatures[addr]^sample.heights)&sample.mask)>4)return 0;
    const VistaTop* t=vistaPatchBase(grid,sample.dx,sample.dz);
    int offset=0;
    unsigned dry=0,wet=0,found=0,right=0,levels=0;
    // A median offset prevents a single differing branch near a seam
    // from fixing the vertical address of every other cell.
    int possible[16],n=0;
    for(unsigned k=0;k<16;k++){
        unsigned c=vistaKeyCell(k);
        VistaTop v=vistaProbeCell(t,c);
        if(!v.type||v.type==4)continue;
        unsigned m=vistaReadTop(w,addr,c);
        int delta=(int)(m&511)-64-v.y;
        if(!m||delta%16||((m>>9)&31)==6)continue;
        int j=n++;
        while(j&&possible[j-1]>delta){possible[j]=possible[j-1];j--;}
        possible[j]=delta;
    }
    if(n<3)return 0;
    offset=possible[n/2];
    for(unsigned c=0;c<256;c++){
        VistaTop v=vistaProbeCell(t,c);
        if(!v.type)continue;
        unsigned m=vistaReadTop(w,addr,c);
        unsigned kind=(m>>9)&31;
        int same=m&&(int)(m&511)-64==v.y+offset;
        if(v.type==4){wet++;right+=same&&kind==6;continue;}
        dry++;
        if(!same||kind==6||(v.type==2&&kind!=5))continue;
        found++;levels|=1u<<(v.y&31);
    }
    if(found<48||found*100<dry*88||right*8<wet*7||__builtin_popcount(levels)<3)return 0;
    *height=offset;*correct=found;*examined=dry;
    *shore=wet>=16&&found>=64&&__builtin_popcount(levels)>=6;
    return 1;
}
// A discontinuity by a whole number of chunks can have zero apparent
// motion. Recheck the tracked position directly in the current map
// before accepting observations outside the original detail square.
// A single changed tree, an ocean or an absent page is never a loss
// of lock. This fast path cannot acquire or translate the camera.
static inline VistaMatch vistaWideTrack(const VistaVertex* mesh,size_t count,const float* eye,
                                         const VistaWide* w){
    VistaMatch result={{0,0,0},0,0,0,0,0,0,0,0,0,0,0};
    if(!w||!w->data||!w->signatures||!w->index||w->region[2]<1||w->region[3]<1||
       w->region[2]>1217||w->region[3]>1217||labs((long)w->region[0])>1876100||
       labs((long)w->region[1])>1876100||w->words>VBookWords)return result;
    int base[3];
    VistaTop* grid=vistaProbeGrid(mesh,count,eye,base);
    if(!grid)return result;
    VistaPatch patches[8];
    unsigned used=vistaPatches(grid,patches,8);
    int x=base[0]-w->region[0],z=base[2]-w->region[1];
    unsigned width=(unsigned)w->region[2],rows=(unsigned)w->region[3];
    unsigned known=0,misses=0,submerged=0;
    for(unsigned i=0;i<used;i++){
        VistaPatch probe=patches[i];
        int a=x+probe.dx,b=z+probe.dz;
        if((unsigned)a>=width||(unsigned)b>=rows)continue;
        unsigned addr=(unsigned)b*width+(unsigned)a;
        if(!w->index[2*addr])continue;
        int height,shore;
        unsigned hits,total;
        if(vistaValidatePatch(w,grid,x,z,probe,&height,&hits,&total,&shore)&&height==16*base[1]){
            result.tiles++;result.hits+=hits;result.total+=total;
            if(shore||result.tiles>=2){
                result.valid=3;
                result.overlap=result.land=result.total;result.agreed=result.hits;
                break;
            }
        }else{
            // Signature misses alone can be selective. Require full
            // columns at several independent positions before using
            // this as evidence for a fresh search.
            const VistaTop* t=vistaPatchBase(grid,probe.dx,probe.dz);
            unsigned n=0,wrong=0,below=0;
            for(unsigned c=0;c<256;c++){
                VistaTop v=vistaProbeCell(t,c);
                if(!v.type||v.type==4)continue;
                unsigned m=vistaReadTop(w,addr,c);
                if(!m)continue;
                n++;
                int delta=(int)(m&511)-64-v.y-base[1]*16;
                if(abs(delta)>1)wrong++;
                if(((m>>9)&31u)==6u&&delta>0)below++;
            }
            if(n>=80&&wrong*4>n*3){known+=n;submerged+=below;misses++;}
        }
    }
    if(!result.valid&&misses>=3&&!result.tiles){
        result.land=result.total=result.overlap=known;
        // The high-variation patches can all be lakebed. Check the
        // independent liquid plane, including flatter patches passed
        // over by the search. A matching waterline only discounts
        // submerged samples. It cannot acquire a position or offset.
        if(submerged){
            unsigned right=0,wrong=0;
            for(int dz=-16;dz<16;dz++)for(int dx=-16;dx<16;dx++){
                if((unsigned)(x+dx)>=width||(unsigned)(z+dz)>=rows)continue;
                unsigned a=(unsigned)(z+dz)*width+(unsigned)(x+dx);
                if(!w->index[2*a])continue;
                const VistaTop* row=vistaPatchBase(grid,dx,dz);
                for(unsigned c=0;c<256;c++){
                    VistaTop t=vistaProbeCell(row,c);
                    if(t.type!=4)continue;
                    unsigned m=vistaReadTop(w,a,c);
                    if(((m>>9)&31u)==6u&&(int)(m&511)-64==t.y+16*base[1])right++;
                    else wrong++;
                }
            }
            if(right>=48&&!wrong){
                // Bound the water vote to the same size as the local
                // tracker. Even a wide sea cannot outweigh dry land.
                unsigned votes=right<VProbeWater?right:VProbeWater;
                result.submerged=submerged;
                result.waterAgreement=result.hits=result.agreed=votes;
                result.total+=votes;result.overlap+=votes;
            }
        }
    }
    free(grid);
    return result;
}

static inline VistaMatch vistaWideLocate(const VistaVertex* mesh,size_t count,const float* eye,
                                          const VistaWide* w){
    VistaMatch result={{0,0,0},0,0,0,0,0,0,0,0,0,0,0};
    if(!w||!w->data||!w->index||!w->signatures||w->region[2]<1||w->region[3]<1||
       w->region[2]>1217||w->region[3]>1217||labs((long)w->region[0])>1876100||
       labs((long)w->region[1])>1876100||w->words>VBookWords)return result;
    int base[3];
    VistaTop* grid=vistaProbeGrid(mesh,count,eye,base);
    if(!grid)return result;
    VistaPatch patches[8];
    unsigned used=vistaPatches(grid,patches,8);
    unsigned width=(unsigned)w->region[2],rows=(unsigned)w->region[3];
    unsigned tested=0;
    int ambiguous=0;
    for(unsigned i=0;i<used&&!ambiguous;i++){
        VistaPatch probe=patches[i];
        for(unsigned addr=0;addr<width*rows;addr++){
            uint64_t changed=(w->signatures[addr]^probe.heights)&probe.mask;
            if(vistaSignatureMisses(changed)>2||!w->index[addr*2])continue;
            // Validation requires at least three distinct heights.
            // Uniform ocean tiles can share most of a coastal key.
            // Never exhaust the ambiguity budget on impossible hits.
            if(((w->index[addr*2+1]>>8)&255u)<2u)continue;
            if(++tested>512){ambiguous=1;break;}
            int x=(int)(addr%width)-probe.dx,z=(int)(addr/width)-probe.dz;
            if((unsigned)x>=width||(unsigned)z>=rows)continue;
            unsigned hits=0,total=0;
            int height=0,shore=0;
            if(!vistaValidatePatch(w,grid,x,z,probe,&height,&hits,&total,&shore))continue;
            int shift[3]={16*(w->region[0]+x-base[0]),height-16*base[1],
                          16*(w->region[1]+z-base[2])};
            if(result.valid&&!memcmp(result.shift,shift,sizeof(shift)))continue;
            unsigned pages=1;
            for(unsigned j=0;j<used;j++)if(j!=i){
                unsigned h,k;
                int q,island;
                if(vistaValidatePatch(w,grid,x,z,patches[j],&q,&h,&k,&island)&&q==height){
                    pages++;hits+=h;total+=k;shore|=island;
                }
            }
            if(!shore&&(pages<2||hits<160))continue;
            if(result.valid){ambiguous=1;break;}
            result.valid=3;result.hits=hits;result.tiles=pages;
            result.total=result.land=total;
            memcpy(result.shift,shift,sizeof(shift));
            if(!shift[0]&&!shift[1]&&!shift[2]){result.overlap=total;result.agreed=hits;}
        }
    }
    free(grid);
    if(ambiguous){result.runnerUp=result.hits;result.valid=0;}
    return result;
}

// The mesh may contain nothing above water. Use paired liquid and
// opaque triangles from the same columns. The extra table only locates
// promising pages. A positive result requires independent full profiles
// from the same immutable survey as the renderer, including the waterline.
typedef int (*VistaBedRead)(void* context,unsigned addr,uint32_t* page);
static inline uint64_t vistaBedKey(const uint32_t* keys,unsigned address){
    return keys[address*2]|((uint64_t)keys[address*2+1]<<32);
}
static inline int vistaMatchBedPatch(const uint32_t* page,const VistaTop* sheet,const VistaTop* bed,
                                      VistaPatch patch,int* height,unsigned* hits,unsigned* total,
                                      unsigned* levels){
    const VistaTop* liquid=vistaPatchBase(sheet,patch.dx,patch.dz);
    const VistaTop* solid=vistaPatchBase(bed,patch.dx,patch.dz);
    unsigned count=0,found=0,distinct=0;
    int offset=0;
    for(unsigned c=0;c<256;c++){
        VistaTop v=vistaProbeCell(solid,c);
        if(!v.type)continue;
        count++;
        unsigned floor=vistaSeaFloor(page,c);
        if(!floor)continue;
        VistaTop w=vistaProbeCell(liquid,c);
        int delta=(int)(page[VStrataHead+c]&511u)-64-w.y;
        if(delta%16||(int)floor-64!=v.y+delta)continue;
        if(found&&delta!=offset)return 0;
        offset=delta;
        found++;
        distinct|=1u<<(floor&31);
    }
    if(found<64||found*10<count*9||__builtin_popcount(distinct)<3)return 0;
    *height=offset;
    *hits+=found;*total+=count;*levels|=distinct;
    return 1;
}
static inline VistaMatch vistaLocateBed(const VistaVertex* mesh,size_t count,const float* eye,
                                        const VistaWide* w,const uint32_t* keys,
                                        void* context,VistaBedRead readPage){
    VistaMatch result={{0,0,0},0,0,0,0,0,0,0,0,0,0,0};
    if(!w||!keys||!readPage||w->region[2]<1||w->region[3]<1||
       w->region[2]>1217||w->region[3]>1217||labs((long)w->region[0])>1876100||
       labs((long)w->region[1])>1876100)return result;
    int base[3];
    VistaTop* bed=(VistaTop*)calloc(VProbeEdge*VProbeEdge,sizeof(VistaTop));
    if(!bed)return result;
    VistaTop* sheet=vistaProbeLayers(mesh,count,eye,base,bed);
    if(!sheet){free(bed);return result;}
    for(unsigned i=0;i<VProbeEdge*VProbeEdge;i++)
        if(sheet[i].type!=4||bed[i].type!=1||bed[i].y>=sheet[i].y)bed[i].type=0;
    VistaPatch patches[8];
    unsigned used=vistaPatches(bed,patches,8);
    unsigned width=(unsigned)w->region[2],rows=(unsigned)w->region[3];
    // Proposals are deduplicated before any I/O. Excess ambiguity
    // returns no fix, never the first plausible position.
    unsigned proposed[128],n=0,reads=0;
    int ambiguous=0;
    for(unsigned i=0;i<used&&used>=2&&!ambiguous;i++){
        VistaPatch probe=patches[i];
        unsigned tolerance=__builtin_popcountll(probe.mask)>=52?2:1;
        for(unsigned addr=0;addr<width*rows;addr++){
            uint64_t stored=vistaBedKey(keys,addr);
            if(!stored||vistaSignatureMisses((stored^probe.heights)&probe.mask)>tolerance)continue;
            int x=(int)(addr%width)-probe.dx,z=(int)(addr/width)-probe.dz;
            if((unsigned)x>=width||(unsigned)z>=rows)continue;
            unsigned id=(unsigned)z*width+(unsigned)x,k=0;
            while(k<n&&proposed[k]!=id)k++;
            if(k<n)continue;
            if(n>=128){ambiguous=1;break;}
            proposed[n++]=id;
        }
    }
    for(unsigned i=0;i<n&&!ambiguous;i++){
        int x=(int)(proposed[i]%width),z=(int)(proposed[i]/width);
        unsigned addr[8],possible=0;
        for(unsigned j=0;j<used;j++){
            VistaPatch p=patches[j];
            int a=x+p.dx,b=z+p.dz;
            addr[j]=UINT32_MAX;
            if((unsigned)a>=width||(unsigned)b>=rows)continue;
            unsigned cell=(unsigned)b*width+(unsigned)a;
            uint64_t stored=vistaBedKey(keys,cell);
            if(stored&&vistaSignatureMisses((stored^p.heights)&p.mask)<=3){
                addr[j]=cell;possible++;
            }
        }
        if(possible<2)continue;
        unsigned pages=0,hits=0,total=0,levels=0;
        int height=0;
        for(unsigned j=0;j<used;j++){
            VistaPatch p=patches[j];
            if(addr[j]==UINT32_MAX)continue;
            if(++reads>96){ambiguous=1;break;}
            uint32_t page[VStrataWords];
            if(!readPage(context,addr[j],page))continue;
            int offset;
            if(!vistaMatchBedPatch(page,sheet,bed,p,&offset,&hits,&total,&levels))continue;
            if(pages&&offset!=height){pages=0;break;}
            height=offset;pages++;
        }
        if(pages<2||pages*2<used||hits<192||__builtin_popcount(levels)<5)continue;
        if(result.valid){ambiguous=1;break;}
        result.valid=4;result.hits=hits;result.total=total;result.tiles=pages;
        result.shift[0]=16*(w->region[0]+x-base[0]);
        result.shift[1]=height-16*base[1];
        result.shift[2]=16*(w->region[1]+z-base[2]);
        result.land=total;
        if(!result.shift[0]&&!result.shift[1]&&!result.shift[2]){
            result.overlap=total;result.agreed=hits;
        }
    }
    free(sheet);free(bed);
    if(ambiguous){result.runnerUp=result.hits;result.valid=0;}
    return result;
}
