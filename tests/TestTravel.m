// Exercise disconnected views and two independent overlap witnesses
// through the exact Objective-C code used by the client. No game data.
#define BL_TEST 0
#define BL_CAPTURE 1
#define BL_VISTA 1
#include "../renderer/light/Light.m"
#define VERIFY(c) do{if(!(c)){fprintf(stderr,"Travel check failed at %d\n",__LINE__);return 1;}}while(0)

static VistaState* place(void) {
    VistaState* a=[VistaState new];
    a->map.grid[0]=a->map.grid[1]=-40;
    a->map.grid[2]=a->map.grid[3]=80;
    memcpy(a->map.detail,a->map.grid,sizeof(a->map.grid));
    a->saved=[NSMutableDictionary new];
    a->faces=[NSMutableDictionary new];
    a->changes=[NSMutableSet new];
    return a;
}
// Each half of the view is independently distinctive. Each has only
// half the total evidence, insufficient for a dense-map majority.
static void terrain(VistaState* a,VistaState* b,VistaVertex* world,int flat){
    for(int page=0;page<16;page++){
        int x=page%4-2,z=page/4-2;
        BOOL left=page<8;
        VistaState* map=left?a:b;
        unsigned address=(unsigned)((z+40+(left?0:-5))*80+x+40+(left?0:3));
        ObservedPage observed={.address=address};
        for(int i=0;i<16;i++){
            int cx=(i*5+page)%16,cz=(i+3*page)%16;
            int y=flat?72:69+(int)(vistaMix(16*page+i+1)%18);
            observed.values[cz*16+cx]=(unsigned)(y+64+(left?0:16))|(1u<<9);
            float ax=16*x+cx-8.25f,ay=y-100.5f,az=16*z+cz-7.25f;
            VistaVertex* p=world+3*(16*page+i);
            p[0]=(VistaVertex){{ax,ay,az},0x01808080};
            p[1]=(VistaVertex){{ax,ay,az+1},0x01808080};
            p[2]=(VistaVertex){{ax+1,ay,az},0x01808080};
        }
        map->saved[@(address)]=[NSMutableData dataWithBytes:&observed length:sizeof(observed)];
        VistaFace face={(uint32_t)((100+(left?0:16))<<8)|(2u<<17),0x01808080};
        map->faces[@(address)]=[NSData dataWithBytes:&face length:sizeof(face)];
        map->storedFaces++;
    }
}
// Reopen the two real maps in a new process without modifying either.
// Reconstruct section-relative positions with the integral part removed.
// The same search as the live client must choose the correct table and
// recover the missing translation, including on the trip back.
static int reopen(const char* path){
    VERIFY(path[0]=='/'&&!setenv("BEDROCK_VISTA",path,1));
    id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    VistaState* v=vistaInit(gpu,480,270);
    VERIFY(v&&v->active&&v->explore&&v->automatic&&v->areas.count==4&&v->restored&&v->restoredFaces);
    VERIFY(v->areas[1]->restored&&v->areas[1]->restoredFaces);
    for(NSString* id_ in @[@"001",@"011",@"001"]){
        int fd=vistaOpen([v->folder stringByAppendingPathComponent:id_],"terrain.mesh",
                 sizeof(VistaSnapshot),sizeof(VistaSnapshot)+VMaxSections*sizeof(VistaSection)+VMaxRecords*sizeof(VistaVertex));
        VistaSnapshot shot;
        VERIFY(fd>=0&&vistaRead(fd,&shot,sizeof(shot))&&shot.magic==VShotMagic&&shot.anchored);
        VERIFY(shot.count&&shot.count<=VMaxRecords&&shot.sections<=VMaxSections);
        VERIFY(lseek(fd,shot.sections*sizeof(VistaSection),SEEK_CUR)>=0);
        NSMutableData* buf=[NSMutableData dataWithLength:shot.count*sizeof(VistaVertex)];
        VERIFY(buf&&vistaRead(fd,buf.mutableBytes,buf.length));
        close(fd);
        float eye[3];
        for(unsigned j=0;j<3;j++)eye[j]=shot.eye[j]-16.f*roundf(shot.eye[j]/16.f);
        unsigned slot=v->area;
        VistaMatch fix=vistaFindArea(v,buf.bytes,shot.count,eye,NO,&slot);
        printf("Proof %s area %u, %u hits, %u runner-up, %u pages, %u faces\n",
               id_.UTF8String,slot,fix.hits,fix.runnerUp,v->areas[slot]->restored,v->areas[slot]->restoredFaces);
        VERIFY(fix.valid&&slot==(unsigned)[id_ isEqualToString:@"011"]);
        for(int j=0;j<3;j++)VERIFY(fabsf(eye[j]+fix.shift[j]-shot.eye[j])<.001f);
        vistaSelectArea(v,slot);
        VERIFY(v->area==slot&&v->restored==v->saved.count&&v->restoredFaces==v->storedFaces);
    }
    VERIFY(v->switches==2);
    puts("Cold start recovered both locations from geometry");
    return 0;
}
// Cold replay of a vertical teleport. The destination was previously
// seen from above, so block tops can be completely different.
static int sides(const char* path){
    VERIFY(path[0]=='/'&&!setenv("BEDROCK_VISTA",path,1));
    VistaState* v=vistaInit(MTLCreateSystemDefaultDevice(),480,270);
    VERIFY(v&&v->active&&v->explore&&v->automatic&&v->areas.count==4);
    VistaState* target=v->areas[1];
    VERIFY(target->restored&&target->restoredFaces);
    for(NSString* key in @[@"001",@"002",@"006"]){
        int fd=vistaOpen([v->folder stringByAppendingPathComponent:key],"terrain.mesh",
                     sizeof(VistaSnapshot),sizeof(VistaSnapshot)+VMaxSections*sizeof(VistaSection)+VMaxRecords*sizeof(VistaVertex));
        VistaSnapshot shot;
        VERIFY(fd>=0&&vistaRead(fd,&shot,sizeof(shot))&&shot.magic==VShotMagic&&shot.anchored);
        VERIFY(shot.count&&shot.count<=VMaxRecords&&shot.sections<=VMaxSections);
        VERIFY(lseek(fd,shot.sections*sizeof(VistaSection),SEEK_CUR)>=0);
        NSMutableData* buf=[NSMutableData dataWithLength:shot.count*sizeof(VistaVertex)];
        VERIFY(buf&&vistaRead(fd,buf.mutableBytes,buf.length));
        close(fd);
        float eye[3];
        for(int j=0;j<3;j++)eye[j]=shot.eye[j]-16.f*roundf(shot.eye[j]/16.f);
        VistaMatch match=vistaSides(target,buf.bytes,shot.count,eye);
        printf("Side test %s %u/%u, runner %u, %u pages, shift (%d %d %d), valid %d\n",
               key.UTF8String,match.hits,match.total,match.runnerUp,match.tiles,
               match.shift[0],match.shift[1],match.shift[2],match.valid);
        if([key isEqualToString:@"001"]){VERIFY(!match.valid);continue;}
        VERIFY(match.valid==2);
        for(int j=0;j<3;j++)VERIFY(fabsf(eye[j]+match.shift[j]-shot.eye[j])<.001f);
        VistaMatch final=vistaReview(target,buf.bytes,shot.count,eye);
        VERIFY(final.valid&&memcmp(match.shift,final.shift,sizeof(match.shift))==0);
        eye[1]+=3.f;
        VERIFY(!vistaSides(target,buf.bytes,shot.count,eye).valid);
    }
    return 0;
}
// Observe a lower ledge from underneath a previously measured roof in
// the same section, then from above after the roof has been removed.
static int roof(void){
    VistaState* v=place();
    v->explore=YES;v->saveAt=UINT64_MAX;
    ObservedPage a={.address=3240};
    a.values[0]=143u|(1u<<9);
    v->saved[@3240]=[NSMutableData dataWithBytes:&a length:sizeof(a)];
    VistaFace top={(142u<<8)|(2u<<17),0x01808080};
    v->faces[@3240]=[NSData dataWithBytes:&top length:sizeof(top)];v->storedFaces=1;
    VistaSection s={.x=0,.y=4,.z=0,.count=3,.type=1};
    NSData* meta=[NSData dataWithBytes:&s length:sizeof(s)];
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    for(int i=0;i<2;i++){
        float y=i?101.f:76.f;
        VistaVertex ledge[]={{{0,73-y,0},0x01776655},{{0,73-y,1},0x01776655},{{1,73-y,0},0x01776655}};
        id<MTLBuffer> stream=[dev newBufferWithBytes:ledge length:sizeof(ledge) options:MTLResourceStorageModeShared];
        VERIFY(stream);
        uint8_t level=i?0:13;
        vistaObserved(v,stream,meta,(V3){0,y,0},(simd_int4){-40,-40,80,80},NO,&level);
        const ObservedPage* p=v->saved[@3240].bytes;
        VERIFY((p->values[0]&511u)==(unsigned)(i?137:143));
        VERIFY(v->storedFaces==(unsigned)(i?1:2));
        const VistaFace* saved=v->faces[@3240].bytes;
        VERIFY(saved&&vistaY(saved[0].cell)==136u);
        VERIFY(vistaFaceKind(saved[0])==1&&vistaFaceLight(saved[0])==level&&vistaFaceValid(saved[0]));
        VERIFY(v->pendingMemory&&v->pendingMemory->info.faces==v->storedFaces);
        uint8_t* memory=v->pendingMemory->data.contents;
        const ReliefFace* gpu=(const ReliefFace*)(memory+v->pendingMemory->faces);
        VERIFY((gpu->color>>24)==(unsigned)(i?1:29));
        if(!i)VERIFY(saved[1].cell==top.cell);
    }
    VistaFace test[]={{0,0xe1808080},{0,0xc1808080}};
    VERIFY(vistaMergeFaces(test,2)==1&&vistaFaceLight(test[0])==13);
    VERIFY(vistaFaceKind(test[0])==1&&(test[0].color&0xffffffu)==0x808080);
    test[0].color=0xd5607080;
    VERIFY(!vistaFaceValid(test[0]));
    puts("Underpass preserved the roof, upper view removed it, block light updated independently");
    return 0;
}
static int retention(void){
    VistaState* v=[VistaState new];
    LightPass* p=[LightPass new];
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    v->shell=[device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    p->atlas=image(device,MTLPixelFormatRGBA8Unorm,16,16,MTLTextureUsageShaderRead);
    v->materialAtlas=p->atlas;
    VERIFY(v->shell&&p->atlas);
    VistaFrame f={0};
    f.now.eye=(V4){9,10,11,0};
    f.now.ahead=(V4){1,0,0,.75f};
    f.now.right=(V4){0,0,1,1.3f};
    f.now.up=(V4){0,1,0,1};
    v->map.columns=20;v->automatic=YES;v->sequence=8;v->lastFrame=1000;
    VERIFY(!vistaSameField(v,p,f));
    vistaRememberField(v,p,f);v->sequence++;
    v->lastFrame+=49999999ull;
    f.now.eye.w+=.0499f;f.now.up.w+=.2f;f.sun.x=.3f;f.climate.y+=.005f;
    VERIFY(vistaSameField(v,p,f));
    v->lastFrame++;VERIFY(!vistaSameField(v,p,f));v->lastFrame--;
    VistaFrame other=f;other.now.eye.y=nextafterf(10.f,11.f);
    VERIFY(!vistaSameField(v,p,other));
    other=f;other.now.ahead.z=.00001f;VERIFY(!vistaSameField(v,p,other));
    other=f;other.now.right.w=1.31f;VERIFY(!vistaSameField(v,p,other));
    other=f;other.sample.x=.2f;VERIFY(!vistaSameField(v,p,other));
    other=f;other.detail.z=8;VERIFY(!vistaSameField(v,p,other));
    v->generation++;VERIFY(!vistaSameField(v,p,f));v->generation--;
    v->updated++;VERIFY(!vistaSameField(v,p,f));v->updated--;
    v->explore=YES;VERIFY(!vistaSameField(v,p,f));v->explore=NO;
    p->gliding=YES;VERIFY(!vistaSameField(v,p,f));
    id<MTLTexture> atlas=p->atlas;
    v->zero=image(device,MTLPixelFormatRGBA8Unorm,1,1,MTLTextureUsageShaderRead);
    v->airColors=[device newBufferWithLength:256 options:MTLResourceStorageModePrivate];
    p->atlas=v->zero;vistaRememberField(v,p,f);v->sequence++;
    VERIFY(vistaSameField(v,p,f));
    other=f;other.now.eye.x=nextafterf(9.f,10.f);VERIFY(!vistaSameField(v,p,other));
    other=f;other.now.ahead.z=.01f;VERIFY(!vistaSameField(v,p,other));
    p->draws=1;VERIFY(!vistaSameField(v,p,f));p->draws=0;
    p->gliding=NO;p->atlas=atlas;VERIFY(!vistaSameField(v,p,f));
    v->sequence-=2;vistaRememberField(v,p,f);v->sequence++;
    v->perDraw=YES;VERIFY(!vistaSameField(v,p,f));v->perDraw=NO;
    v->sequence++;VERIFY(!vistaSameField(v,p,f));v->sequence=66;
    vistaRememberField(v,p,f);v->sequence++;VERIFY(!vistaSameField(v,p,f));
    vistaRememberField(v,p,f);v->sequence++;VERIFY(vistaSameField(v,p,f));
    v->materialAtlas=nil;VERIFY(!vistaSameField(v,p,f));
    puts("Surveyed geometry retained through lighting changes only, all invalidations passed");
    return 0;
}
static int lakeCrossing(void){
    VistaState *v=[VistaState new];
    LightPass *p=[LightPass new];
    p->batches=calloc(1,sizeof(Batch));
    VERIFY(p->batches);
    p->draws=1;
    p->view=p->projection=matrix_identity_float4x4;
    v->cueTime=UINT64_MAX;
    v->automatic=v->tracking=v->anchored=v->relocalized=YES;
    v->map.columns=6400;
    v->camera=(V3){136,105,88};
    for(int i=0;i<5;i++){
        // Three consecutive views of the bed, followed by two views
        // with the same vote counts but dry land above the mapped lake.
        v->pending=(VistaMatch){.hits=64,.total=250,.land=186,.overlap=250,.agreed=64,
                               .waterAgreement=64,.submerged=i<3?186u:0u};
        p->batches[0].offset=(V4){-8.f-.25f*i,-9,-8,0};
        v->lastFrame=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        VERIFY(vistaCamera(v,p,(Params){0}));
        VERIFY(v->anchored==(i<4)&&v->relocalized==(i<4));
        VERIFY(v->camera.x==136.f+.25f*i);
    }
    puts("Lakebed kept the tracked horizon, two real contradictions suspended it");
    return 0;
}
static int seafloor(void){
    uint32_t page[VStrataWords]={0};
    VistaTop* cells=calloc(VProbeEdge*16,sizeof(VistaTop));
    VERIFY(cells);
    for(unsigned i=0;i<256;i++){
        unsigned h=108+vistaMix(i)%9,at=VStrataFirst+3*i;
        page[VStrataOffsets+i]=at|(3u<<12);
        page[at]=127u|(h<<9)|(6u<<18);
        page[at+1]=h|((h-2u)<<9)|(13u<<18);
        page[at+2]=(h-2u)|(1u<<18);
    }
    // Two independent patches of mixed open sea and exposed bed.
    // A flat water plane, an offset, a single patch and the buried
    // boundary under the sand can never corroborate the track.
    for(unsigned pass=0;pass<6;pass++){
        for(unsigned i=0;i<256;i++){
            unsigned at=page[VStrataOffsets+i]&4095u;
            int h=page[at+1]&511u;
            BOOL wet=i<64u||pass==2;
            int y=wet?(pass==3?111:127):h-(pass==4?16:pass==5?2:0);
            cells[512*(i>>4)+(i&15)]=(VistaTop){y-128,wet?4:1};
        }
        VistaUnderlay count={0};
        vistaCheckLayer(page,cells,NULL,64,&count);
        VERIFY(!vistaLayerSupport(count));
        if(pass!=1)vistaCheckLayer(page,cells,NULL,64,&count);
        VERIFY(vistaLayerSupport(count)==(pass==0?384:0));
    }
    free(cells);
    puts("Underwater relief kept the track. Flat sea, buried contact, single patch and offset controls rejected.");
    return 0;
}

static int islandFlight(void){
    VistaState* v=place();
    LightPass* p=[LightPass new];
    p->draws=36;p->batches=calloc(p->draws,sizeof(Batch));
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    id<MTLBuffer> a=[dev newBufferWithLength:8192 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b=[dev newBufferWithLength:8192 options:MTLResourceStorageModeShared];
    VERIFY(p->batches&&a&&b);
    p->held=[NSMutableArray arrayWithObjects:a,b,nil];
    p->view=p->projection=matrix_identity_float4x4;
    v->cueTime=UINT64_MAX;
    v->automatic=v->tracking=v->anchored=v->relocalized=YES;
    v->map.columns=6400;
    V3 eye={509.5f,104.25f,45.375f};
    v->camera=eye;
    for(int step=0;step<9;step++){
        if(step)eye.x+=step==2?5.f:step==3?1.25f:step==4?17.25f:.25f;
        if(step==4)eye.y-=9.5f;
        for(int i=0;i<p->draws;i++){
            V3 origin={(float)(16*(30+i%6)),80.f,(float)(16*(i/6))};
            int sorted=(step==2||step==4)?p->draws-1-i:i;
            p->batches[sorted]=(Batch){a,b,(NSUInteger)i*128,4,0,6,MTLIndexTypeUInt16,
                                 simd_make_float4(origin-eye,1),1,MTLCullModeBack,MTLWindingClockwise};
        }
        if(step)v->pending=(VistaMatch){.hits=64,.total=320,.land=256,.overlap=320,.agreed=64,
                                       .waterAgreement=step<5?55u:0u,.underlay=step==5||step==6?151u:0u};
        v->lastFrame=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-((step==2||step==4)?460000000ull:0ull);
        VERIFY(vistaCamera(v,p,(Params){0}));
        VERIFY(simd_length(v->camera-eye)<.001f&&v->anchored==(step<8));
        if(step==2||step==4)VERIFY(!v->frame.options.w);
        if(!step){
            unsigned held=v->heldPose;
            v->lastFrame=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-9000000000ull;
            VERIFY(vistaCamera(v,p,(Params){0}));
            VERIFY(v->anchored&&v->relocalized&&v->heldPose==held+1&&!v->frame.options.w);
            VERIFY(simd_length(v->camera-eye)<.001f);
        }
    }
    V3 movement={.25f,0,0};
    for(int i=0;i<p->draws;i++)p->batches[i].offset.x-=movement.x;
    VERIFY(vistaReordered(v,p,movement));
    VERIFY(!vistaReordered(v,p,-movement));
    for(int i=0;i<p->draws;i++)p->batches[i].vertexOffset+=1;
    VERIFY(!vistaReordered(v,p,movement));
    for(int i=0;i<p->draws;i++){
        p->batches[i].vertexOffset-=1;p->batches[i].vertices=b;
    }
    VERIFY(!vistaReordered(v,p,movement));
    v->anchored=v->relocalized=v->tracking=YES;
    v->conflicts=0;
    v->lastFrame=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-9000000000ull;
    for(int i=0;i<p->draws;i++){
        p->batches[i].vertices=a;
        p->batches[i].offset.x+=movement.x;
    }
    p->batches[0].vertexOffset++;
    VERIFY(vistaCamera(v,p,(Params){0})&&!v->anchored&&!v->relocalized);
    puts("Retained island horizon across a pause, moving stall and reordered draws. Rejected false continuity.");
    return 0;
}
int main(int argc,const char** argv){
    @autoreleasepool {
        if(argc==3&&!strcmp(argv[1],"--sides"))return sides(argv[2]);
        if(argc==2)return reopen(argv[1]);
        VERIFY(argc==1);
        VERIFY(!roof());VERIFY(!retention());VERIFY(!lakeCrossing());VERIFY(!seafloor());VERIFY(!islandFlight());
        VistaState* timing=[VistaState new];
        LightPass *pass=[LightPass new];
        timing->allowRays=YES;
        timing->frame.options.w=1.f;
        timing->rayRecords=[MTLCreateSystemDefaultDevice() newBufferWithLength:256 options:MTLResourceStorageModeShared];
        timing->rayView.ahead=timing->frame.now.ahead=(V4){0,0,1,.7f};
        timing->rayView.eye=(V4){21.25f,68.375f,100.f,0};
        timing->camera=timing->rayView.eye.xyz+(V3){-.474f,.42f,.5f};
        timing->rayTime=100;
        timing->lastFrame=timing->rayTime+49999999ull;
        VERIFY(vistaCanReuse(timing,pass));
        timing->lastFrame++;VERIFY(!vistaCanReuse(timing,pass));
        timing->lastFrame--;timing->generation++;VERIFY(!vistaCanReuse(timing,pass));
        timing->generation--;timing->frame.options.w=0;VERIFY(!vistaCanReuse(timing,pass));
        timing->frame.options.w=1;timing->camera.x+=2.f;VERIFY(!vistaCanReuse(timing,pass));
        timing->camera.x-=2.f;timing->frame.now.ahead.z=.99f;VERIFY(!vistaCanReuse(timing,pass));
        timing->frame.now.ahead.z=1.f;timing->frame.now.ahead.w=.74f;VERIFY(!vistaCanReuse(timing,pass));
        timing->frame.now.ahead.w=.7f;timing->perDraw=YES;VERIFY(!vistaCanReuse(timing,pass));
        timing->perDraw=NO;VERIFY(vistaCanReuse(timing,pass));
        puts("Secondary geometry age, shift, lens, turn, cut and exact-update controls passed");
        VistaFrame lens=timing->frame;
        timing->anchored=YES;timing->historyLength=4;
        lens.previous=lens.now;
        lens.now.eye.w=.008f;
        VERIFY(vistaPeriod(timing,lens,YES)==4);
        VERIFY(vistaPeriod(timing,lens,NO)==1);
        timing->perDraw=YES;VERIFY(vistaPeriod(timing,lens,YES)==1);
        timing->perDraw=NO;timing->everyRay=YES;VERIFY(vistaPeriod(timing,lens,YES)==1);
        timing->everyRay=NO;timing->historyLength=3;VERIFY(vistaPeriod(timing,lens,YES)==1);
        timing->historyLength=5;lens.now.eye.w=.019f;VERIFY(vistaPeriod(timing,lens,YES)==2);
        lens.now.eye.w=.031f;VERIFY(vistaPeriod(timing,lens,YES)==1);
        lens.now.eye.w=.006f;lens.now.eye.x=.33f;VERIFY(vistaPeriod(timing,lens,YES)==2);
        lens.now.eye.x=.4f;VERIFY(vistaPeriod(timing,lens,YES)==1);
        lens.now.eye.x=0;lens.now.ahead.w+=.004f;VERIFY(vistaPeriod(timing,lens,YES)==1);
        lens.now.ahead=lens.previous.ahead;lens.now.ahead.z=.98f;VERIFY(vistaPeriod(timing,lens,YES)==1);
        lens.now.ahead=lens.previous.ahead;lens.options.w=0;VERIFY(vistaPeriod(timing,lens,YES)==1);
        puts("Receiver history speed, age, turn, zoom and refresh checks passed");
        VistaState *budget=place();
        for(unsigned x=40;x<=76;x+=18){
            unsigned addr=40*80+x;
            ObservedPage a={.address=addr};
            for(int j=0;j<256;j++)a.values[j]=128|(1u<<9);
            if(x==76)a.values[15]=312|(1u<<9);
            budget->saved[@(addr)]=[NSMutableData dataWithBytes:&a length:sizeof(a)];
            VistaFace side={(145u<<8)|(1u<<17),0x01995544};
            budget->faces[@(addr)]=[NSData dataWithBytes:&side length:sizeof(side)];
            budget->storedFaces++;
        }
        vistaTrimFaces(budget,(V3){8.f,94.f,8.f},2);
        VERIFY(budget->faces[@3240]&&budget->faces[@3276]&&!budget->faces[@3258]);
        VERIFY(budget->storedFaces==2&&budget->saved.count==3&&budget->dirtyFaces);
        puts("Cold surface budget retained near and tall pages and all heights");
        VistaState *v=place(),*old=place(),*origin=place();
        VistaVertex mesh[768];
        float eye[3]={8.25f,100.5f,7.25f};
        terrain(v,old,mesh,0);
        vistaRememberArea(origin,v);
        v->areas=[@[origin,old,place(),place()] mutableCopy];
        unsigned slot=0;
        VistaMatch one=vistaFindArea(v,mesh,384,eye,NO,&slot);
        VERIFY(one.valid&&slot==0&&one.hits==128);
        VistaMatch two=vistaFindArea(v,mesh+384,384,eye,NO,&slot);
        VERIFY(two.valid&&slot==1&&two.shift[0]==48&&two.shift[1]==16&&two.shift[2]==-80);
        v->recording=YES;vistaSelectArea(v,1);VERIFY(v->area==0);
        v->recording=NO;vistaSelectArea(v,1);
        VERIFY(v->area==1&&v->clearMap&&!v->anchored&&v->changes.count==8&&!v->updated);
        vistaSelectArea(v,0);VERIFY(v->saved.count==8&&v->switches==2);
        slot=0;
        for(int i=0;i<3;i++){
            VistaMatch both=vistaFindArea(v,mesh,768,eye,YES,&slot);
            VERIFY(both.valid&&both.tiles==8&&v->saved.count==8&&!v->linked);
        }
        eye[0]+=2.f;
        for(unsigned i=0;i<768;i++)mesh[i].xyz[0]-=2.f;
        VistaMatch moved=vistaFindArea(v,mesh,768,eye,YES,&slot);
        VERIFY(moved.valid&&v->linked==1&&v->linkedPages==8&&v->saved.count==16&&old->saved.count==8);
        VERIFY(v->storedFaces==16&&v->faces.count==16);
        for(NSData* data in v->faces.allValues)VERIFY(vistaY(((const VistaFace*)data.bytes)->cell)==100);
        VERIFY(vistaReview(v,mesh,768,eye).hits==256);
        for(unsigned i=0;i<768;i++)mesh[i].xyz[1]+=3.f;
        VERIFY(!vistaReview(v,mesh,768,eye).valid);
        VistaState *a=place(),*b=place();
        terrain(a,b,mesh,1);
        eye[0]-=2.f;
        VERIFY(!vistaReview(a,mesh,768,eye).valid);
        int bad[3]={47,16,-80};
        VERIFY(!vistaLinkArea(a,b,bad)&&a->saved.count==8);
        puts("Disjoint registration, pending-write exclusion, signed translation, two-view union and negative controls passed");
        return 0;
    }
}
