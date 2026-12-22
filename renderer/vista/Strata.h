#pragma once
#include <stdint.h>

// Only the private renderer uses this file. A page occupies one bounded
// GPU slot. Header, surface words, span offsets, then solid intervals
// ordered from sky to bed. The gap between two intervals is real air.
enum {VStrataMagic=0x31545356, VStrataVersion=3, VStrataWords=4096,
      VStrataEdge=64,VStrataHead=4,VStrataOffsets=260,VStrataFirst=516};
typedef struct {
    uint32_t magic,version,columns,words;
    int32_t grid[4];
    char world[32];
    uint8_t field[32],checksum[32];
} VistaStrataHeader;
typedef struct {uint32_t offset,length,crc;} VistaStrataEntry;
static_assert(sizeof(VistaStrataHeader)==128&&sizeof(VistaStrataEntry)==12,"strata storage");
