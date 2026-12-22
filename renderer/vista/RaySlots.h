#pragma once
#include "Format.h"
#include "RayOrder.h"
#include <stdbool.h>
#include <string.h>

// A page always contains whole triangles. The page count is the AS
// topology. Each active span comes from this frame only. Duplicate a
// real triangle to fill a partial page. A whole vacant page either
// collapses to a point or stays outside the domain of all rays.
enum {VSlotTris=64, VSlotLimit=VMaxRecords/(VSlotTris*3)};
typedef struct { uint32_t first,count; } VistaSlotSpan;
typedef struct {
    int32_t x,y,z;
    uint32_t kind,serial,first,pages;
} VistaSlotRun;

typedef struct {
    uint32_t capacity,draws,active,initial;
    VistaSlotRun run[VMaxSections];
} VistaSlotLayout;

typedef struct {
    VistaSlotLayout prior;
    uint32_t cursor[VSlotLimit];
    bool reset;
    VistaSlotSpan spans[VSlotLimit];
    uint32_t kept;
} VistaSlots;

static inline int vistaCompareRun(const VistaSlotRun* a,const VistaRayBatch* b,uint32_t serial){
    if(a->x!=b->x)return a->x<b->x?-1:1;
    if(a->z!=b->z)return a->z<b->z?-1:1;
    if(a->y!=b->y)return a->y<b->y?-1:1;
    if(a->kind!=b->kind)return a->kind<b->kind?-1:1;
    return (a->serial>serial)-(a->serial<serial);
}

// Input batches are already sorted by vistaOrderRays. Their lengths
// refer to the consecutive vertices of the new, compact GPU gather.
// Only slot numbers carry over. No color or position is cached here.
static inline uint32_t vistaScheduleSlots(VistaSlots* s,const VistaRayBatch* list,uint32_t n,
                                           uint32_t vertices,bool continuous){
    if(!s||!list||!n||n>VMaxSections||!vertices||vertices>VMaxRecords)return 0;
    uint32_t pages=0,total=0;
    for(uint32_t i=0;i<n;i++){
        uint32_t count=list[i].count;
        if(!count||count%3||count>vertices-total)return 0;
        pages+=(count/3+VSlotTris-1)/VSlotTris;
        total+=count;
    }
    if(total!=vertices||pages>VSlotLimit)return 0;

    VistaSlotLayout* old=&s->prior;
    uint32_t capacity=old->capacity;
    uint32_t held=0;
    bool keep=continuous&&capacity&&pages<=capacity&&pages*10>=old->initial*7;
    if(keep){
        // Keep the mapping from the original BUILD, not the previous
        // refit. When the observer turns back a section returns to
        // its exact old branch, even after hundreds of substitutions.
        uint32_t k=0,serial=0,page=0;
        memset(s->cursor,0xff,pages*sizeof(*s->cursor));
        for(uint32_t i=0;i<n;i++){
            const VistaRayBatch* b=&list[i];
            uint32_t length=(b->count/3+VSlotTris-1)/VSlotTris;
            serial=i&&list[i-1].x==b->x&&list[i-1].z==b->z&&list[i-1].y==b->y&&
                        list[i-1].kind==b->kind?serial+1:0;
            while(k<old->draws&&vistaCompareRun(old->run+k,b,serial)<0)k++;
            if(k<old->draws&&!vistaCompareRun(old->run+k,b,serial)){
                VistaSlotRun match=old->run[k++];
                uint32_t common=match.pages<length?match.pages:length;
                for(uint32_t j=0;j<common;j++)s->cursor[page+j]=match.first+j;
                held+=common;
            }
            page+=length;
        }
        // A new area must fit in the original spare subtree. Never
        // drag an old leaf into an unrelated section across the map.
        keep=pages-held<=capacity-old->initial;
    }
    if(!keep){
        capacity=pages+(pages+5)/6;
        if(capacity>VSlotLimit)capacity=VSlotLimit;
        old->initial=pages;old->draws=n;
        held=0;
    }
    for(uint32_t i=0;i<capacity;i++)
        s->spans[i]=(VistaSlotSpan){i<old->initial?UINT32_MAX:0,0};
    uint32_t page=0,serial=0,slot=old->initial,first=0;
    for(uint32_t i=0;i<n;i++){
        const VistaRayBatch* b=&list[i];
        uint32_t left=b->count/3;
        if(!keep){
            uint32_t length=(left+VSlotTris-1)/VSlotTris;
            serial=i&&list[i-1].x==b->x&&list[i-1].z==b->z&&list[i-1].y==b->y&&
                        list[i-1].kind==b->kind?serial+1:0;
            old->run[i]=(VistaSlotRun){b->x,b->y,b->z,b->kind,serial,page,length};
        }
        while(left){
            uint32_t count=left>VSlotTris?VSlotTris:left;
            uint32_t target=keep?s->cursor[page]:page;
            if(target==UINT32_MAX)target=slot++;
            if(target>=capacity)return 0;
            s->spans[target]=(VistaSlotSpan){first,count};
            page++;left-=count;first+=count;
        }
    }
    s->kept=held;s->reset=!keep;
    old->capacity=capacity;old->active=pages;
    return capacity;
}
