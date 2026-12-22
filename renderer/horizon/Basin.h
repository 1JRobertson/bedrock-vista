#pragma once
#include "Relief.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

// From the same faces as the current relief upload, independent of draw
// order. Each wet column has one elevation, thickness and optional RGB565
// bed. Store only exposed banks actually touching that water. A step may
// have a different material on its side than the block at the top.
typedef struct {uint32_t* data;size_t count;} Basin;

static inline uint32_t basinColor(uint32_t c){
    return (((c>>8)&0xf800u)|((c>>5)&0x7e0u)|((c>>3)&31u))<<16;
}
static inline Basin buildBasin(unsigned w,unsigned h,const void* input,unsigned count){
    Basin empty={NULL,0};
    if(!input||!w||!h||w>2048||h>2048||!count||count>ReliefMaxFaces)return empty;
    const uint8_t* bytes=(const uint8_t*)input;
    unsigned area=w*h,capacity=2*area;
    Basin b={(uint32_t*)calloc(capacity,sizeof(uint32_t)),capacity};
    if(!b.data)return empty;
    for(unsigned i=0;i<count;i++){
        ReliefFace f;
        memcpy(&f,bytes+sizeof(f)*i,sizeof(f));
        if((f.color>>24)!=6u||(f.attributes&7u)!=2u)continue;
        unsigned x=f.position&2047u,z=(f.position>>11)&2047u,y=(f.position>>22)+1u;
        unsigned d=(f.attributes>>11)&31u;
        if(x>=w||z>=h||y>384u||!d||d>y){free(b.data);return empty;}
        uint32_t* cell=b.data+z*w+x;
        if(y>(*cell>>5))*cell=(y<<5)|d;
    }
    for(unsigned i=0;i<count;i++){
        ReliefFace f;
        memcpy(&f,bytes+sizeof(f)*i,sizeof(f));
        unsigned side=f.attributes&7u;
        if((f.color>>24)==6u||side==3u||side>=6u)continue;
        unsigned x=f.position&2047u,z=(f.position>>11)&2047u,y=(f.position>>22)+1u;
        if(x>=w||z>=h||y>384u){free(b.data);return empty;}
        if(side==2u){
            uint32_t* cell=b.data+z*w+x;
            if(*cell&&y+(*cell&31u)==((*cell>>5)&511u))
                *cell=(*cell&0x3fffu)|0x4000u|basinColor(f.color);
            continue;
        }
        // Walk the normal to the wet side. The low two bits encode
        // which boundary the viewing ray crosses (+X,-X,+Z,-Z).
        if(side<2)x+=side?-1:1;
        else z+=side==5u?-1:1;
        if(x>=w||z>=h)continue;
        unsigned id=z*w+x;
        uint32_t cell=b.data[id];
        unsigned layer=((cell>>5)&511u)-y;
        if(layer>=(cell&31u))continue;
        if(b.count+2>capacity){
            capacity+=16384;
            uint32_t* grown=(uint32_t*)realloc(b.data,capacity*sizeof(uint32_t));
            if(!grown){free(b.data);return empty;}
            b.data=grown;
        }
        b.data[b.count]=basinColor(f.color)|(layer<<2)|((side>=4u?2u:0u)+(1u-(side&1u)));
        b.data[b.count+1]=b.data[area+id];
        b.data[area+id]=(uint32_t)b.count;
        b.count+=2;
    }
    return b;
}
