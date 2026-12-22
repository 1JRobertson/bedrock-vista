// A flat water surface alone cannot locate the camera. Recover the
// shoreline from generated seabed faces and reject ambiguous matches.
#define BL_TEST 0
#define BL_CAPTURE 1
#define BL_VISTA 1
#include "../renderer/light/Light.m"
#define TEST(x) do { if (!(x)) { fprintf(stderr, "Seabed check failed at %d\n", __LINE__); exit(1); } } while (0)

enum { OceanWidth=48, OceanSlots=OceanWidth*OceanWidth, OceanPages=3 };
typedef struct {
    uint32_t profiles[OceanPages][VStrataWords],keys[OceanSlots*2];
    unsigned directory[OceanSlots];
} SyntheticOcean;

static int syntheticRead(void* handle,unsigned address,uint32_t* page){
    SyntheticOcean* ocean=handle;
    TEST(address<OceanSlots);
    unsigned id=ocean->directory[address];
    if(!id)return 0;
    TEST(id<=OceanPages);
    memcpy(page,ocean->profiles[id-1],VStrataWords*4);
    page[0]=address+1;
    return vistaCheckPage(page,page[1]*4,address);
}
static void oceanFace(VistaVertex* v,float x,float y,float z,unsigned kind){
    v[0]=(VistaVertex){{x,y,z},kind<<24};
    v[1]=(VistaVertex){{x,y,z+1},kind<<24};
    v[2]=(VistaVertex){{x+1,y,z},kind<<24};
}
static void oceanControls(void){
    const float origin[3]={0,0,0};
    const VistaWide w={.region={-24,-24,OceanWidth,OceanWidth}};
    enum {N=OceanPages*256*6};
    VistaVertex* mesh=calloc(N,sizeof(VistaVertex));
    SyntheticOcean* ocean=calloc(1,sizeof(SyntheticOcean));
    TEST(mesh&&ocean);
    for(int pass=0;pass<11;pass++){
        memset(ocean,0,sizeof(*ocean));
        for(unsigned i=0;i<OceanPages;i++){
            uint32_t* page=ocean->profiles[i];
            page[1]=VStrataFirst+256*3;page[2]=127;page[3]=3;
            for(unsigned c=0;c<256;c++){
                unsigned h=pass==4?109:101+vistaMix(256*i+c)%18;
                unsigned at=VStrataFirst+c*3;
                page[VStrataHead+c]=127|(6u<<9);
                page[VStrataOffsets+c]=at|(3u<<12);
                page[at]=127u|(h<<9)|(6u<<18);
                page[at+1]=h|((h-2u)<<9)|(13u<<18);
                page[at+2]=(h-2u)|(1u<<18);
                float x=(float)(16*i+(c&15)),z=(float)(c>>4);
                VistaVertex* f=mesh+6*(i*256+c);
                oceanFace(f,x,pass==5?-49.125f:-33.125f,z,pass==3?0:4);
                float y=(float)h-160.f;
                if(pass==6)y-=2;
                if(pass==7&&(c&51)!=34)y-=16;
                oceanFace(f+3,x,y,z,pass==2?0:1);
            }
            uint64_t key=vistaSounding(page);
            if(pass==9)page[VStrataFirst]=0; // corrupt the page after indexing
            if(pass==10)for(unsigned c=0;c<256;c++)page[VStrataFirst+c*3]+=1u<<9;
            for(unsigned copy=0;copy<=(unsigned)(pass==8);copy++){
                unsigned addr=(9+copy*20)*OceanWidth+4+i;
                if(pass==1&&i)continue;
                ocean->directory[addr]=i+1;
                ocean->keys[addr*2]=(uint32_t)key;
                ocean->keys[addr*2+1]=(uint32_t)(key>>32);
            }
        }
        VistaMatch match=vistaLocateBed(mesh,N,origin,&w,ocean->keys,ocean,syntheticRead);
        TEST(!!match.valid==(pass==0));
        if(!pass){
            TEST(match.valid==4&&match.shift[0]==-320&&match.shift[1]==96&&match.shift[2]==-240);
            TEST(match.hits==768&&match.tiles==3);
            TEST(!vistaLocateBed(mesh,N-1,origin,&w,ocean->keys,ocean,syntheticRead).valid);
            TEST(!vistaLocateBed(mesh,N,origin,&w,NULL,ocean,syntheticRead).valid);
        }
        if(pass==8)TEST(match.runnerUp);
    }
    free(mesh);free(ocean);
    puts("Unique seabed recovered. Single, dry, flat, hidden, shifted, buried, partial, duplicate, corrupt and disconnected controls rejected.");
}

int main(void) {
    @autoreleasepool {
        oceanControls();
    }
    return 0;
}
