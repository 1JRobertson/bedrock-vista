// The origin of an isolated group of observations is arbitrary. A
// teleport can leave two views with *no* shared sections. Never use
// elapsed time, camera angles or the nominal server spawn as a transform.
// Only the active area has GPU resources. The inactive records hold
// bounded CPU tables and the independently authenticated cache paths.
static void vistaRememberArea(VistaState* area,VistaState* live){
    area->map=live->map;
    area->storage=live->storage;
    area->saved=live->saved;
    area->faces=live->faces;
    area->restored=live->restored;
    area->restoredFaces=live->restoredFaces;
    area->storedFaces=live->storedFaces;
    memcpy(area->receipt,live->receipt,32);
}
static void vistaAreas(VistaState* v){
    int fd=vistaOpen(v->folder,"travel",32,32);
    if(fd<0)return;
    uint8_t key[32];
    BOOL approved=vistaRead(fd,key,sizeof(key))&&!memcmp(key,v->map.checksum,32);
    close(fd);
    if(!approved)return;
    NSMutableArray<VistaState*>* areas=[NSMutableArray new];
    VistaState* origin=[VistaState new];
    vistaRememberArea(origin,v);
    [areas addObject:origin];
    for(int i=1;i<4;i++){
        VistaState* a=[VistaState new];
        a->map=v->map;
        a->storage=[v->folder stringByAppendingPathComponent:[NSString stringWithFormat:@"area-%d",i]];
        struct stat st;
        if(lstat(a->storage.fileSystemRepresentation,&st)||!S_ISDIR(st.st_mode)||
           st.st_uid!=getuid()||(st.st_mode&077))return;
        BOOL prior=!lstat([a->storage stringByAppendingPathComponent:@"observations.dat"].fileSystemRepresentation,&st);
        vistaRestore(a);
        if(prior&&!a->restored)return;
        vistaRestoreFaces(a);
        // Do not retain the cold-start upload queue of a parked area.
        a->changes=nil;
        [areas addObject:a];
    }
    v->areas=areas;
}
static void vistaSelectArea(VistaState* v,unsigned next){
    // Called under the same lock that publishes completed observations.
    // In particular, two areas may have *identical* indices in their
    // unrelated reference frames. Zero the prior GPU directory in order.
    if(next>=v->areas.count||next==v->area||v->recording)return;
    vistaRememberArea(v->areas[v->area],v);
    vistaRememberArea(v,v->areas[next]);
    v->area=next;v->switches++;
    v->generation++;v->conflicts=0;v->missed=0;v->linking=0;
    v->changes=[NSMutableSet setWithArray:v->saved.allKeys];
    v->clearMap=YES;v->rebase=NO;v->mapped=0;v->updated=0;
    v->shell=nil;v->pendingMemory=nil;v->reliefInfo=(ReliefHeader){0};
    v->remotePages=v->remoteFaces=0;
    v->receivedHeight=NO;v->fogHeight=v->fogTarget=v->fogTime=0;
    v->dirtyFaces=YES;v->builtAt=(simd_int4){0};
    v->saveAt=v->observeAt=0;
    v->lastFix=(VistaMatch){0};
    v->relocalized=NO;v->anchored=NO;
}

// A bridge is witnessed by two distinct camera positions. Copy only
// complete, previously absent pages in the active frame. An edit already
// observed in the current frame always wins. Retain the source for
// re-registration and independent replay. Never manufacture missing data.
static unsigned vistaLinkArea(VistaState* v,VistaState* source,const int shift[3]){
    for(int d=0;d<3;d++)if(shift[d]%16)return 0;
    int width=v->map.grid[2],height=v->map.grid[3];
    unsigned added=0;
    for(NSNumber* oldKey in source->saved){
        if(v->saved.count>=ObservedLimit)break;
        unsigned addr=oldKey.unsignedIntValue;
        int x=(int)(addr%(unsigned)width)-shift[0]/16;
        int z=(int)(addr/(unsigned)width)-shift[2]/16;
        if(x<0||z<0||x>=width||z>=height)continue;
        NSNumber* key=@(z*width+x);
        if(v->saved[key])continue;
        NSMutableData* data=[source->saved[oldKey] mutableCopy];
        ObservedPage* page=data.mutableBytes;
        page->address=key.unsignedIntValue;
        BOOL fits=YES;
        for(unsigned i=0;i<256;i++){
            uint32_t word=page->values[i];
            if(!word)continue;
            int y=(int)(word&511)-shift[1];
            if(y<1||y>384){fits=NO;break;}
            page->values[i]=(word&~511u)|(unsigned)y;
        }
        if(!fits)continue;
        NSMutableData* copy=[source->faces[oldKey] mutableCopy];
        unsigned n=(unsigned)(copy.length/sizeof(VistaFace));
        if(n>VPageLimit||n>VStoredFaces-v->storedFaces)continue;
        VistaFace* items=copy.mutableBytes;
        for(unsigned i=0;i<n;i++){
            int y=(int)vistaY(items[i].cell)-shift[1];
            if(y<0||y>=384){fits=NO;break;}
            items[i].cell=(items[i].cell&~(511u<<8))|((unsigned)y<<8);
        }
        if(!fits)continue;
        if(n){
            v->faces[key]=copy;
            v->storedFaces+=n;
            v->dirtyFaces=YES;
        }
        @synchronized(v){v->saved[key]=data;[v->changes addObject:key];}
        added++;
    }
    return added;
}

static VistaMatch vistaFindArea(VistaState* v,const VistaVertex* mesh,NSUInteger count,
                                const float* pos,BOOL working,unsigned* location){
    VistaMatch match=vistaReview(v,mesh,count,pos);
    if(!v->areas)return match;
    if(!working){
        v->linking=0;
        // Use the most recent frame on a tie. No transfer is implied.
        for(unsigned i=0;i<v->areas.count;i++){
            if(i==v->area||!v->areas[i]->saved.count)continue;
            VistaMatch other=vistaReview(v->areas[i],mesh,count,pos);
            // Top and wall probes use different reservoir sizes.
            if(other.valid&&(!match.valid||other.hits*match.total>match.hits*other.total)){
                match=other;*location=i;
            }
        }
        return match;
    }
    if(!match.valid||match.shift[0]||match.shift[1]||match.shift[2]){v->linking=0;return match;}
    for(unsigned i=0;i<v->areas.count;i++){
        if(i==v->area||!v->areas[i]->saved.count)continue;
        VistaMatch other=vistaReview(v->areas[i],mesh,count,pos);
        if(!other.valid||other.tiles<5||match.tiles<5)continue;
        V3 at={pos[0],pos[1],pos[2]};
        if(!v->linking||v->linkSource!=i||memcmp(v->linkShift,other.shift,sizeof(other.shift))){
            v->linkSource=i;v->linkEye=at;v->linking=1;
            memcpy(v->linkShift,other.shift,sizeof(other.shift));
        }else if(v->linking==1&&simd_distance(at,v->linkEye)>1.f){
            unsigned n=vistaLinkArea(v,v->areas[i],other.shift);
            if(n){
                @synchronized(v){v->linked++;v->linkedPages+=n;}
                v->saveAt=0;
            }
            v->linking=2;
        }
        return match;
    }
    v->linking=0;
    return match;
}
