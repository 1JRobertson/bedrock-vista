#pragma once
#include <math.h>
// Two slow contacts in a 32-second cycle. Offsets are in solar
// radii. A zero at six seconds puts totality in a 12-second reel.
static inline float transitPhase(float seconds){
    float x=sinf((seconds-6.f)*.19634954084936207f);
    return x*(.58f+2.08f*x*x);
}
