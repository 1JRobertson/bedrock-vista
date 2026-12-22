#pragma once
#include <stdint.h>
// The circular field touches the outer record once per page for culling.
// Lower levels are separate dense, concentric regions. Keep the middle
// 288 pages wide so a camera up to 26 chunks off-center still gets the
// complete 1808-block band and adjacent samples for the edge skirts.
enum {VFieldVersion=2,VMidSpan=288};
typedef struct {uint32_t peak,bounds;} VistaOuter;
typedef struct {uint32_t texels[20];} VistaMiddle;
static inline uint64_t vistaDetailOffset(uint64_t slots) {
    return slots*sizeof(VistaOuter)+VMidSpan*VMidSpan*sizeof(VistaMiddle);
}
typedef struct {
    uint32_t magic,version;
    int32_t grid[4],detail[4];
    uint32_t radius,columns;
    char world[32];
    uint8_t checksum[32];
} VistaField;
// Optional fixed-world tops. The old field stays byte-for-byte intact.
// One word address and one descriptor per slot precede its dictionaries.
enum {VSurfaceMagic=0x53565248,VSurfaceVersion=1,VSurfaceWords=64u<<20};
typedef struct {
    uint32_t magic,version,words,columns;
    int32_t grid[4];
    char world[32];
    uint8_t field[32],checksum[32];
} VistaSurface;
static_assert(sizeof(VistaSurface)==128,"survey surface header");
typedef struct {
    uint32_t magic,version,count,width,height,draws,sections,anchored;
    float eye[4],forward[4],right[4],up[4],light[4],projection[16],view[16];
    uint32_t reserved[4];
} VistaSnapshot;
typedef struct {
    uint32_t mask[32];uint16_t tones[16];uint32_t culling,sky;
    uint32_t tints[3];uint16_t residual[16];
} VistaResponse;
enum {VLegacyResponseSize=168};
static_assert(sizeof(VistaResponse)==212,"triangle lighting format");
typedef struct {float xyz[3];uint32_t color;} VistaVertex;
typedef struct {int32_t x,y,z;uint32_t first,count,type,unused0,unused1;} VistaSection;
enum {VFieldMagic=0x474e5248,VShotMagic=0x54535248,VMaxRecords=3000000,VMaxSections=8192};
static_assert(sizeof(VistaField)==112,"field format");
static_assert(sizeof(VistaSnapshot)==256,"camera format");
static_assert(sizeof(VistaSection)==32 && sizeof(VistaVertex)==16,"mesh format");
