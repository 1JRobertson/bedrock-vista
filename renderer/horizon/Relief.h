#pragma once
#include <stdint.h>
// Vertex pulling for the ring of exposed blocks. No texture data lives in
// this file. Faces and the eight highest material codes in each column
// come from the same verified snapshot as the distant height hierarchy.
typedef struct {uint32_t position,color,attributes;} ReliefFace;
typedef struct {uint32_t page,first,count,bounds;} ReliefGroup;
typedef struct {
    uint32_t magic,version,groups,faces;
    int32_t region[4];  // chunk rectangle
    char world[32];
    uint8_t field[32],checksum[32];
} ReliefHeader;
enum {ReliefMagic=0x464c5248,ReliefBatch=64,ReliefMaxFaces=5000000,ReliefMaxGroups=90000};
static_assert(sizeof(ReliefHeader)==128 && sizeof(ReliefFace)==12 && sizeof(ReliefGroup)==16,"relief layout");
