#pragma once
#include "FarProfiles.h"

// A 32x32 group contains at most 2^18 columns. All of them can
// therefore address a local catalogue using only the upper 18 bits of
// a roof word. Heights are relative to the summit. A shared shape
// keeps the same layers when it occurs at a different elevation.
// Liquid tops keep the original water word.
enum { VLocalBooks=5, VSharedBooks=6, VBookVersion=7, VSoundingVersion=8, VBookWords=96u<<20,
       VCodeMagic=0x37474256, VCodeTable=65536, VCodeHeader=3,
       VBookMagic=0x35474256, VBookSide=32, VBookLimit=31,
       VBookHeader=4, VBookLargest=1<<18 };
static inline unsigned vistaBookPitch(unsigned n){return (n+31u)>>5;}
// V8 adds two words per slot following the V7 code header. They are
// a search hint only. Never use a residue to confirm a location, draw a
// block or shade the water. The underlying pages are verified separately.
static inline unsigned vistaSoundingOffset(unsigned w,unsigned h){
    return 2u*w*h+VBookHeader+vistaBookPitch(w)*vistaBookPitch(h)+VCodeHeader;
}
static inline unsigned vistaKeyCell(unsigned k){return 34+4*(k&3u)+64*(k>>2);}
static inline unsigned vistaSeaFloor(const uint32_t* page,unsigned cell){
    unsigned m=page[VStrataHead+cell];
    if(((m>>9)&31u)!=6u)return 0;
    unsigned ref=page[VStrataOffsets+cell];
    const uint32_t* p=page+(ref&4095u);
    // Require contiguous water directly above the first occupied bed.
    // A cavity, hidden vein or a second lake below it cannot be a match.
    unsigned bottom=m&511u;
    for(unsigned i=0;i<(ref>>12);i++){
        unsigned run=p[i],id=(run>>18)&63u;
        if((run&511u)!=bottom)return 0;
        if(id!=6&&id!=7&&id!=8)return bottom<(m&511u)?bottom:0;
        bottom=(run>>9)&511u;
    }
    return 0;
}
static inline uint64_t vistaSounding(const uint32_t* page){
    uint64_t key=0;
    for(unsigned i=0;i<16;i++)
        key|=(uint64_t)(vistaSeaFloor(page,vistaKeyCell(i))&15u)<<(i*4);
    return key;
}
static inline unsigned vistaBookCell(unsigned addr,unsigned width){
    return ((addr/width)>>5)*vistaBookPitch(width)+((addr%width)>>5);
}
static inline unsigned vistaClimateClass(unsigned id,unsigned climate){
    // Exactly the equivalences in vistaTint. Bark direction and snow
    // heights are not climates and must survive unchanged.
    if(id==2){
        switch(climate){
            case 4:case 7:case 16:case 25:case 6:case 32:case 44:return climate;
            case 5:case 19:case 30:case 31:return 5;
            case 27:case 28:case 155:case 156:return 27;
            case 29:case 157:return 29;
            case 2:case 17:case 35:case 36:case 37:case 38:case 39:return 2;
            case 21:case 22:case 23:return 21;
            default:return 0;
        }
    }
    if(id==5||id==20){
        if(climate==5||climate==25)return 5;
        if(climate==27||climate==155)return 27;
        return climate==6?6:0;
    }
    return vistaLeafSlot(id)?0:climate;
}
static inline int vistaAirborneSlot(unsigned id){
    return vistaLeafSlot(id)||id==4||id==11||id==15||id==22||id==32||
           id==40||id==41||id==42;
}
// Count only the unbroken foundation. A cave opening, water or a
// partial layer must leave neighboring faces accessible. Page edges have
// no proof of coverage from outside this tile and retain the longer stack.
static inline unsigned vistaFoundation(const uint32_t* p,unsigned c){
    unsigned ref=p[VStrataOffsets+c],floor=0;
    const uint32_t* src=p+(ref&4095u);
    for(unsigned n=ref>>12;n;n--){
        unsigned run=src[n-1],id=(run>>18)&63u;
        if(((run>>9)&511u)!=floor||vistaAirborneSlot(id)||id==6||id==7||
           id==8||id==37||id==39||((id==28||id==3)&&(run>>24)==1))break;
        floor=run&511u;
    }
    return floor;
}
static inline unsigned vistaEnclosed(const unsigned* floor,unsigned c){
    if(!(c&15u)||(c&15u)==15u||c<16||c>=240)return 0;
    unsigned bottom=floor[c];
    if(bottom>floor[c-1])bottom=floor[c-1];
    if(bottom>floor[c+1])bottom=floor[c+1];
    if(bottom>floor[c-16])bottom=floor[c-16];
    if(bottom>floor[c+16])bottom=floor[c+16];
    return bottom;
}
static inline unsigned vistaStack(const uint32_t* p,unsigned c,uint32_t* layers,unsigned enclosed){
    unsigned top=p[VStrataHead+c]&511u,ref=p[VStrataOffsets+c];
    const uint32_t* src=p+(ref&4095u);
    unsigned count=0,depth=512;
    for(unsigned j=0;j<(ref>>12)&&count<VBookLimit;j++){
        unsigned run=src[j],id=(run>>18)&63u;
        if(id==7||id==8)continue;
        unsigned high=top-(run&511u),low=top-((run>>9)&511u);
        if(high>384||low>384||low<=high)return 0;
        unsigned meta=vistaClimateClass(id,run>>24);
        uint32_t style=(id<<18)|(meta<<24);
        if(depth==512&&!vistaAirborneSlot(id))depth=high;
        // Keep the entire canopy and the outer soil layers beneath it.
        // The streaming window owns deep cliff faces and underground
        // detail. A terminal interval need not encode bedrock depth.
        if(count&&(layers[count-1]&0xfffc0000u)==style&&
           ((layers[count-1]>>9)&511u)==high){
            high=layers[--count]&511u;
        }
        layers[count++]=style|high|(low<<9);
        if(top-low<=enclosed||low>depth+3)break;
    }
    if(!count||(layers[0]&511))return 0;
    layers[count-1]|=511u<<9;
    return count;
}
static inline uint32_t vistaUnpackLayer(uint32_t run,unsigned top){
    unsigned high=run&511u,low=(run>>9)&511u;
    return (run&0xfffc0000u)|(top>high?top-high:0u)|((top>low?top-low:0u)<<9);
}
// V7 land palettes use 16-28 bit records when the local height
// range permits it. Zero in the top three bits means uncompressed.
// Bit 6 still denotes a legacy tile and bit 7 a direct GPU override.
static inline unsigned vistaPaletteWidth(unsigned spec){
    return (spec&192u)||!(spec>>29)?32u:14u+2u*(spec>>29);
}
static inline uint32_t vistaPaletteRead(const uint32_t* data,unsigned code,unsigned spec){
    unsigned width=vistaPaletteWidth(spec);
    if(width==32u)return data[code];
    unsigned p=code*width,shift=p&31u;
    uint32_t word=data[p>>5]>>shift;
    if(shift+width>32u)word|=data[(p>>5)+1u]<<(32u-shift);
    word&=(1u<<width)-1u;
    unsigned bits=(spec>>25)&15u;
    unsigned y=((spec>>16)&511u)+(word&((1u<<bits)-1u));
    if(bits>9u||y>384u||(word>>bits)>0x7fffffu)return 0;
    return y|((word>>bits)<<9);
}
// The v7 table is immediately before the packed 16-bit layer IDs.
// Every value is a complete, exact 32-bit interval, including climate.
static inline uint32_t vistaBookLayer(const uint32_t* book,unsigned index,int encoded){
    if(!encoded)return book[index];
    const uint32_t* stream=book+book[0];
    uint32_t pair=stream[index>>1];
    return (stream-VCodeTable)[(pair>>((index&1u)*16u))&65535u];
}
// Called only on an immutable, checked catalogue and its directory.
static inline const uint32_t* vistaBookAt(const uint32_t* data,unsigned w,unsigned h,
                                          unsigned addr,unsigned value,unsigned* count,uint32_t* scratch){
    const uint32_t* header=data+2u*w*h;
    const uint32_t* directory=header+VBookHeader;
    const uint32_t* book=data+directory[vistaBookCell(addr,w)];
    uint32_t ref=book[1u+(value>>14)];
    *count=ref&31u;
    if(*header!=VCodeMagic)return book+(ref>>5);
    for(unsigned i=0;i<*count;i++)scratch[i]=vistaBookLayer(book,(ref>>5)+i,1);
    return scratch;
}
static inline uint32_t vistaBookSummary(const uint32_t* data,unsigned w,unsigned h,
                                         unsigned addr,unsigned value){
    if(((value>>9)&31u)==6u)return value;
    unsigned count;
    uint32_t p[(unsigned)VStrataFirst+VBookLimit];
    const uint32_t* rows=vistaBookAt(data,w,h,addr,value,&count,p+VStrataFirst);
    p[VStrataHead]=value;
    p[VStrataOffsets]=VStrataFirst|(count<<12);
    for(unsigned i=0;i<count;i++)p[VStrataFirst+i]=vistaUnpackLayer(rows[i],value&511u);
    uint32_t result=vistaProfile(p,0);
    // A second branch is not the ground. Observed geometry can remove
    // all old branches, including a lower canopy or a displaced trunk.
    unsigned first=(p[VStrataFirst]>>18)&63u;
    if(vistaAirborneSlot(first)){
        for(unsigned j=1;j<count;j++){
            unsigned lower=p[VStrataFirst+j],id=(lower>>18)&63u;
            if(vistaAirborneSlot(id))continue;
            if(!vistaLeafSlot(first)){
                // Expose the actual substrate to the changed-crown
                // classifier instead of treating a log as solid terrain.
                return (lower&511u)|((id==6u?6u:1u)<<9)|(id<<14)|((lower>>24)<<20)|(1u<<28);
            }
            unsigned depth=1u+((result>>19)&7u);
            unsigned layers=(value&511u)-(lower&511u);
            if(layers<depth)depth=layers;
            unsigned gap=layers-depth;
            if(gap>31u)gap=31u;
            return (result&0x7ffffu)|((depth-1)<<19)|(gap<<22)|(vistaShortSlot(id)<<27);
        }
    }
    return result;
}
