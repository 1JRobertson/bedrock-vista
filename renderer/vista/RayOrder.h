#pragma once
#include <stdint.h>
#include <stdlib.h>

// Bedrock can reorder almost every section while the underlying
// triangles stay still. Refitting a tree in submission order then
// stretches old branches over unrelated pages. Assign contiguous
// primitive slots by world section, render class and vertex count.
// Break indistinguishable ties in their original order. Every vertex
// is still read again, including equal-size edits to an existing page.
typedef struct {
    int32_t x,y,z;
    uint32_t kind,count,draw;
} VistaRayBatch;

static inline int vistaCompareRayBatch(const void* left,const void* right){
    const VistaRayBatch *a=left,*b=right;
    if(a->x!=b->x)return a->x<b->x?-1:1;
    if(a->z!=b->z)return a->z<b->z?-1:1;
    if(a->y!=b->y)return a->y<b->y?-1:1;
    if(a->kind!=b->kind)return a->kind<b->kind?-1:1;
    if(a->count!=b->count)return a->count<b->count?-1:1;
    return (a->draw>b->draw)-(a->draw<b->draw);
}
// Input draw numbers are the consecutive loop indices in the caller.
static inline uint32_t vistaOrderRays(VistaRayBatch* list,unsigned n,uint32_t* offsets){
    qsort(list,n,sizeof(*list),vistaCompareRayBatch);
    uint32_t first=0;
    for(unsigned i=0;i<n;i++){
        offsets[list[i].draw]=first;
        first+=list[i].count;
    }
    return first;
}
