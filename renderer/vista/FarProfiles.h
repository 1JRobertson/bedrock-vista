#pragma once
#include "Strata.h"
// A surface only gets 32 bits in the resident dictionary. Preserve the
// low 14 height/type bits for culling, camera checks and edits. Water
// keeps its entire word. On other blocks store a material and climate.
// Canopies get a crown, open interval and lower material even when the
// full vertical stack has left the moving GPU window.
enum { VProfileVersion=4 };

static inline int vistaLeafSlot(unsigned slot){
    return slot==5||(slot>=18&&slot<=21)||slot==29||slot==30;
}
static inline unsigned vistaShortSlot(unsigned id){
    if(id==32)return 22;
    if(id==35)return 13;
    if(id==37)return 12;
    if(id==38)return 17;
    if(id==39)return 2;
    return id>31?1:id;
}
static inline uint32_t vistaProfile(const uint32_t* p,unsigned c){
    uint32_t value=p[VStrataHead+c];
    unsigned ref=p[VStrataOffsets+c];
    const uint32_t* start=p+(ref&4095u);
    unsigned count=ref>>12;
    for(unsigned j=0;j<count;j++){
        unsigned run=start[j],id=(run>>18)&63;
        if(id==7||id==8)continue;
        if(id==6)return value;
        unsigned meta=run>>24;
        if(!vistaLeafSlot(id)){
            unsigned span=(run&511)-((run>>9)&511);
            if(span>15)span=15;
            return (value&16383u)|(id<<14)|(meta<<20)|(span<<28);
        }
        unsigned code=id==5?0:id>=29?id-24:id-17;
        unsigned climate=meta==5||meta==25?1:meta==27||meta==155?2:meta==6?3:0;
        unsigned y=run&511,bottom=(run>>9)&511;
        unsigned lower=3,gap=0;
        for(unsigned k=j+1;k<count;k++){
            unsigned next=start[k],other=(next>>18)&63,high=next&511;
            if(other==7||other==8)continue;
            if(vistaLeafSlot(other)&&high==bottom){
                bottom=(next>>9)&511;
                continue;
            }
            gap=bottom-high;
            lower=vistaShortSlot(other);
            break;
        }
        unsigned depth=y-bottom;
        if(depth>8){gap+=depth-8;depth=8;}
        if(gap>31)gap=31;
        return (value&16383u)|(code<<14)|(climate<<17)|((depth-1)<<19)|(gap<<22)|(lower<<27);
    }
    return value;
}
