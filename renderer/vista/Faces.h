#pragma once
#include "Format.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

// Local chunk coordinates, absolute map-local y, outward direction and
// average reflected pigment. No UVs, texture resources or game IDs.
typedef struct {uint32_t cell,color;} VistaFace;
typedef struct {uint32_t address,count;} VistaPageFaces;
typedef struct {
    uint32_t magic,version,pages,faces;
    char world[32];
    uint8_t observations[32],digest[32];
} VistaFaceHeader;
enum {VFaceMagic=0x53464356,VStoredFaces=2250000,VResidentFaces=1400000,
      VResidentGroups=30000,VPageLimit=12288};
static_assert(sizeof(VistaFaceHeader)==112 && sizeof(VistaFace)==8,"compact surface layout");
static inline int vistaDirection(uint32_t cell){return (int)(cell>>17);}
static inline unsigned vistaY(uint32_t cell){return (cell>>8)&511u;}
// Version two uses the previously empty high nibble for Bedrock's
// block light level. Keep material, reflected color and light separate.
static inline unsigned vistaFaceKind(VistaFace item){return (item.color>>24)&15u;}
static inline unsigned vistaFaceLight(VistaFace item){return item.color>>28;}
static inline int vistaFaceValid(VistaFace item){
    unsigned k=vistaFaceKind(item);
    return vistaY(item.cell)<384&&vistaDirection(item.cell)<6&&(k==1||k==5||k==6)&&
           (k==1||!vistaFaceLight(item));
}
static inline int vistaFaceAt(const VistaVertex* p,const float* eye,int* cx,int* cz,VistaFace* out){
    unsigned kind=p->color>>24;
    if(kind!=1&&kind!=2&&kind!=4)return 0;
    const float* u=p[0].xyz;
    const float* v=p[1].xyz;
    const float* w=p[2].xyz;
    float a[3],b[3],middle[3];
    for(int i=0;i<3;i++){
        a[i]=v[i]-u[i];b[i]=w[i]-u[i];middle[i]=eye[i]+u[i]+(a[i]+b[i])/3.f;
        if(!isfinite(middle[i])||fabsf(middle[i])>30000000.f||fabsf(a[i])>1.01f||fabsf(b[i])>1.01f)return 0;
    }
    // Keep one-block, axis-aligned surfaces. Partial geometry such as
    // flowers or fences must never be expanded into a solid cube.
    float n[3]={a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
    int axis=fabsf(n[0])>fabsf(n[1])?0:1;
    if(fabsf(n[2])>fabsf(n[axis]))axis=2;
    if(fabsf(fabsf(n[axis])-1.f)>.022f)return 0;
    unsigned face=2*axis+(n[axis]<0.f);
    if(kind==4&&face!=2)return 0;
    for(int i=0;i<3;i++){
        if(i!=axis&&fabsf(n[i])>.013f)return 0;
        float q=eye[i]+u[i]+(i==1&&kind==4?.125f:0.f);
        if(fabsf(q-roundf(q))>.02f||fabsf(a[i]-roundf(a[i]))>.02f||fabsf(b[i]-roundf(b[i]))>.02f)return 0;
    }
    middle[axis]-=.055f*n[axis];
    int x=(int)floorf(middle[0]),z=(int)floorf(middle[2]);
    *cx=x>=0?x/16:-1-(-1-x)/16;*cz=z>=0?z/16:-1-(-1-z)/16;
    x-=16*(*cx);z-=16*(*cz);
    int y=(int)floorf(middle[1])+64;
    if((unsigned)x>=16||(unsigned)z>=16||(unsigned)y>=384)return 0;
    out->cell=(unsigned)x|((unsigned)z<<4)|((unsigned)y<<8)|(face<<17);
    out->color=kind==4?0x06348d94u:((kind==2?5u:1u)<<24)|(p->color&0xffffffu);
    return 1;
}
static inline int vistaPlane(const VistaVertex* p,const float* eye,const VistaSection* s,VistaFace* out){
    int x,z;
    return vistaFaceAt(p,eye,&x,&z,out)&&x==s->x&&z==s->z;
}
static inline int vistaOrderFaces(const void* x,const void* y) {
    const VistaFace* a=(const VistaFace*)x;
    const VistaFace* b=(const VistaFace*)y;
    return (int)a->cell-(int)b->cell;
}
static inline size_t vistaMergeFaces(VistaFace* faces,size_t count) {
    if(!count)return 0;
    qsort(faces,count,sizeof(*faces),vistaOrderFaces);
    size_t used=0;
    for(size_t j=0;j<count;){
        size_t start=j;
        unsigned r=0,g=0,b=0,light=0;
        do {
            uint32_t c=faces[j++].color;
            r+=(c>>16)&255;g+=(c>>8)&255;b+=c&255;light+=c>>28;
        }while(j<count&&faces[j].cell==faces[start].cell);
        unsigned n=(unsigned)(j-start);
        uint32_t type=vistaFaceKind(faces[start])<<24;
        if(type==(1u<<24))type|=((light+n/2)/n)<<28;
        faces[used].cell=faces[start].cell;
        faces[used++].color=type|((r/n)<<16)|((g/n)<<8)|(b/n);
    }
    return used;
}
