// Executed only in the explicitly empty client map. The serial worker
// owns the face dictionary. Commit a fully prepared immutable packet to
// the drawing thread without blocking it on storage or geometry work.
static void vistaRestoreFaces(VistaState* v) {
    v->faces=[NSMutableDictionary new];
    if(!v->restored)return;
    const size_t cap=sizeof(VistaFaceHeader)+VStoredFaces*sizeof(VistaFace)+ObservedLimit*sizeof(VistaPageFaces);
    int fd=vistaOpen(v->storage,"surfaces.dat",sizeof(VistaFaceHeader),cap);
    if(fd<0)return;
    VistaFaceHeader h;
    struct stat st;
    if(!vistaRead(fd,&h,sizeof(h))||h.magic!=VFaceMagic||(h.version!=1&&h.version!=2)||!h.pages||h.pages>v->restored||
       !h.faces||h.faces>VStoredFaces||memcmp(h.world,v->map.world,32)||memcmp(h.observations,v->receipt,32)||
       fstat(fd,&st)){
        close(fd);return;
    }
    size_t bytes=h.pages*sizeof(VistaPageFaces)+h.faces*sizeof(VistaFace);
    if((size_t)st.st_size!=sizeof(h)+bytes){close(fd);return;}
    NSMutableData* source=[NSMutableData dataWithLength:bytes];
    BOOL ok=vistaRead(fd,source.mutableBytes,bytes);
    close(fd);
    uint8_t hash[32];
    if(!ok||memcmp(CC_SHA256(source.bytes,(CC_LONG)bytes,hash),h.digest,32))return;
    NSMutableDictionary* result=[NSMutableDictionary new];
    const uint8_t* data=source.bytes;
    size_t offset=0;
    for(unsigned j=0;j<h.pages;j++){
        if(offset+sizeof(VistaPageFaces)>bytes)return;
        VistaPageFaces row;
        memcpy(&row,data+offset,sizeof(row));offset+=sizeof(row);
        if(!row.count||row.count>VPageLimit||!v->saved[@(row.address)]||result[@(row.address)])return;
        size_t length=row.count*sizeof(VistaFace);
        if(offset+length>bytes)return;
        const VistaFace* faces=(const VistaFace*)(data+offset);
        for(unsigned k=0;k<row.count;k++){
            if(!vistaFaceValid(faces[k])||(h.version==1&&vistaFaceLight(faces[k]))||
               (k&&faces[k-1].cell>=faces[k].cell))return;
        }
        result[@(row.address)]=[NSData dataWithBytes:faces length:length];offset+=length;
    }
    if(offset!=bytes)return;
    v->faces=result;
    v->restoredFaces=v->storedFaces=h.faces;
    v->dirtyFaces=YES;
}
static void vistaSaveFaces(VistaState* v) {
    if(!v->storedFaces)return;
    NSString* path=[v->storage stringByAppendingPathComponent:@"surfaces.dat"];
    struct stat st;
    if(!lstat(path.fileSystemRepresentation,&st)&&(!S_ISREG(st.st_mode)||st.st_uid!=getuid()||
       st.st_nlink!=1||(st.st_mode&077)))return;
    VistaFaceHeader h={.magic=VFaceMagic,.version=2,.pages=(unsigned)v->faces.count,.faces=v->storedFaces};
    size_t bytes=h.pages*sizeof(VistaPageFaces)+h.faces*sizeof(VistaFace);
    NSMutableData* output=[NSMutableData dataWithCapacity:sizeof(h)+bytes];
    memcpy(h.world,v->map.world,32);memcpy(h.observations,v->receipt,32);
    [output appendBytes:&h length:sizeof(h)];
    for(NSNumber* key in v->faces){
        NSData* page=v->faces[key];
        VistaPageFaces row={key.unsignedIntValue,(uint32_t)(page.length/sizeof(VistaFace))};
        [output appendBytes:&row length:sizeof(row)];
        [output appendData:page];
    }
    if(output.length!=sizeof(h)+bytes)return;
    CC_SHA256((const uint8_t*)output.bytes+sizeof(h),(CC_LONG)bytes,h.digest);
    memcpy(output.mutableBytes,&h,sizeof(h));
    if([output writeToFile:path options:NSDataWritingAtomic error:nil])chmod(path.fileSystemRepresentation,0600);
}

// Height samples live longer than individual faces. A long trip must
// not spend the entire detail budget on the first forest. Reserve a
// fraction of it for genuinely tall measured silhouettes anywhere on
// the route. The criterion is local prominence, independent of the
// arbitrary vertical translation of the player's map.
enum {VRemoteBit=0x80000000u,VRemoteBudget=300000,VColdReserve=360000};
static unsigned vistaProminence(VistaState* v,unsigned address){
    int w=v->map.grid[2],h=v->map.grid[3];
    unsigned high=0,ground=384;
    int x=(int)address%w,z=(int)address/w;
    for(int d=0;d<5;d++){
        int cx=x+(int[]){0,-1,1,0,0}[d],cz=z+(int[]){0,0,0,-1,1}[d];
        if(cx<0||cx>=w||cz<0||cz>=h)continue;
        const ObservedPage* page=v->saved[@(cz*w+cx)].bytes;
        if(!page)continue;
        unsigned sum=0,n=0;
        for(int j=0;j<256;j++){
            unsigned y=page->values[j]&511u;
            if(!y)continue;
            sum+=y;n++;
            if(!d)high=MAX(high,y);
        }
        if(!d&&n<20)return 0;
        if(n>=96)ground=MIN(ground,sum/n);
    }
    return high>ground?high-ground:0;
}
typedef struct {uint32_t page,address,count,distance;} VistaSelection;
static int vistaNearest(const void* lhs,const void* rhs){
    const VistaSelection* a=lhs;
    const VistaSelection* b=rhs;
    if(a->distance!=b->distance)return a->distance>b->distance?1:-1;
    return a->address>b->address?1:a->address==b->address?0:-1;
}
static void vistaTrimFaces(VistaState* v,V3 eye,unsigned target){
    if(v->storedFaces<=target)return;
    unsigned pages=0,w=(unsigned)v->map.grid[2];
    int x=(int)floorf(eye.x/16.f)-v->map.grid[0],z=(int)floorf(eye.z/16.f)-v->map.grid[1];
    VistaSelection* list=calloc(v->faces.count,sizeof(*list));
    if(!list)return;
    for(NSNumber* key in v->faces){
        unsigned addr=key.unsignedIntValue;
        int dx=(int)(addr%w)-x,dz=(int)(addr/w)-z;
        unsigned distance=(unsigned)(dx*dx+dz*dz);
        unsigned rise=vistaProminence(v,addr);
        // Keep a neighborhood at the new eye first. Then reserve peaks
        // and the nearest remaining pages. Never discard the height map.
        unsigned rank=distance<=196?distance:rise>=48?1024u-rise:2048u+distance;
        list[pages++]=(VistaSelection){0,addr,(unsigned)(v->faces[key].length/sizeof(VistaFace)),rank};
    }
    qsort(list,pages,sizeof(*list),vistaNearest);
    while(pages&&v->storedFaces>target){
        VistaSelection drop=list[--pages];
        [v->faces removeObjectForKey:@(drop.address)];
        v->storedFaces-=drop.count;
        v->dirtyFaces=YES;
    }
    free(list);
}

// A page may contain several draws for one material. Gather all of them
// before comparing with the old surface set. Preserve sections the game
// did not submit. Evict a higher marker when we observe the ground again.
typedef struct {uint32_t masks[3];} VistaDrawMask;
static void vistaFaces(VistaState* v,const VistaVertex* vertices,NSData* sections,V3 eye,
                       const uint8_t* levels) {
    NSMutableDictionary<NSNumber*,NSMutableData*>* fresh=[NSMutableDictionary new];
    const VistaSection* meta=sections.bytes;
    int width=v->map.grid[2],height=v->map.grid[3];
    float pos[3]={eye.x,eye.y,eye.z};
    for(NSUInteger part=0;part<sections.length/sizeof(VistaSection);part++){
        const VistaSection* s=&meta[part];
        int x=s->x-v->map.grid[0],z=s->z-v->map.grid[1];
        if(x<0||z<0||x>=width||z>=height||s->y< -4||s->y>19||s->type<1||s->type>3)continue;
        NSNumber* key=@(z*width+x);
        if(!v->saved[key])continue;
        NSMutableData* page=fresh[key];
        if(!page)fresh[key]=page=[NSMutableData dataWithLength:sizeof(VistaDrawMask)];
        VistaDrawMask* selected=page.mutableBytes;
        selected->masks[s->type-1]|=1u<<(s->y+4);
        size_t offset=page.length;
        if(offset>sizeof(VistaDrawMask)+VPageLimit*4*sizeof(VistaFace))continue;
        size_t capacity=MIN((size_t)(s->count/3),4*VPageLimit);
        [page increaseLengthBy:capacity*sizeof(VistaFace)];
        VistaFace* out=(VistaFace*)((uint8_t*)page.mutableBytes+offset);
        size_t n=0;
        for(size_t j=0;j<capacity;j++){
            if(!vistaPlane(vertices+s->first+j*3,pos,s,out+n))continue;
            if(levels&&vistaFaceKind(out[n])==1)out[n].color|=(uint32_t)(levels[s->first/3+j]&15)<<28;
            n++;
        }
        page.length=offset+n*sizeof(VistaFace);
    }
    if(v->storedFaces>VStoredFaces-VColdReserve/3)
        vistaTrimFaces(v,eye,VStoredFaces-VColdReserve);
    for(NSNumber* key in fresh){
        NSMutableData* incoming=fresh[key];
        VistaDrawMask selected;
        memcpy(&selected,incoming.bytes,sizeof(selected));
        NSData* old=v->faces[key];
        const ObservedPage* column=v->saved[key].bytes;
        size_t before=old.length/sizeof(VistaFace);
        const VistaFace* prior=old.bytes;
        size_t consumed=incoming.length,kept=0;
        int px=(key.intValue%width+v->map.grid[0])*16,pz=(key.intValue/width+v->map.grid[1])*16;
        [incoming increaseLengthBy:old.length];
        VistaFace* extra=(VistaFace*)((uint8_t*)incoming.mutableBytes+consumed);
        for(size_t j=0;j<before;j++){
            VistaFace face=prior[j];
            unsigned y=vistaY(face.cell),k=vistaFaceKind(face);
            uint32_t top=column->values[face.cell&255u]&511u;
            unsigned layer=k==6?2:k==5?1:0;
            // A visible section doesn't guarantee that Bedrock
            // submitted its back faces. In particular a glimpse of
            // the underside must not erase the roof seen from above.
            int d=vistaDirection(face.cell);
            int axis=d/2;
            float base=(float[]){px+(int)(face.cell&15),(int)y-64,pz+(int)((face.cell>>4)&15)}[axis];
            BOOL front=(d&1)?eye[axis]<=base+.01f:eye[axis]>=base+.99f;
            if((front&&(selected.masks[layer]&(1u<<(y/16))))||
               (top&&y>=top&&eye.y>=(int)y-64))continue;
            extra[kept++]=face;
        }
        VistaFace* items=(VistaFace*)((uint8_t*)incoming.mutableBytes+sizeof(selected));
        size_t count=vistaMergeFaces(items,(consumed-sizeof(selected))/sizeof(VistaFace)+kept);
        if(count>VPageLimit||v->storedFaces-before+count>VStoredFaces)continue;
        if(count==before&&(!count||!memcmp(prior,items,count*sizeof(VistaFace))))continue;
        v->storedFaces=(unsigned)(v->storedFaces-before+count);
        if(!count)[v->faces removeObjectForKey:key];
        else v->faces[key]=[NSData dataWithBytes:items length:count*sizeof(VistaFace)];
        v->dirtyFaces=YES;
    }
}

// Estimate a stable height for low mist in an arbitrary map frame.
// Prefer a common water surface. Inland use the lower fifth of known
// elevations. Sampling one cell per row costs 1/16 of a full rescan.
static float vistaGround(VistaState* v){
    unsigned bins[385]={0},water[385]={0},count=0;
    for(NSNumber* key in v->saved){
        const ObservedPage* p=v->saved[key].bytes;
        unsigned x=vistaMix(p->address)&15u;
        for(int i=0;i<16;i++){
            uint32_t word=p->values[(i<<4)+((x+5*i)&15)];
            unsigned y=word&511u;
            if(!y||y>384)continue;
            if(((word>>9)&31u)==6u)water[y]++;
            bins[y]++;count++;
        }
    }
    unsigned peak=0,low=0,cumulative=0;
    for(unsigned j=1;j<=384;j++){
        if(water[j]>water[peak])peak=j;
        cumulative+=bins[j];
        if(!low&&cumulative*5>=count)low=j;
    }
    return count?(float)(water[peak]>=32?peak:low)-64.f:0.f;
}
static void vistaPrepareMemory(VistaState* v,id<MTLDevice> dev,simd_int4 area) {
    if(!v->dirtyFaces&&v->builtAt.x==area.x&&v->builtAt.y==area.y&&v->builtAt.z==80)return;
    // A whole page enters the packet, or it keeps its lower-detail
    // representation. Group and face budgets cannot split an overhang.
    VistaSelection* list=calloc(MAX(1u,v->faces.count),sizeof(*list));
    if(!list)return;
    unsigned pages=0,width=(unsigned)v->map.grid[2];
    for(NSNumber* key in v->faces){
        uint32_t id=key.unsignedIntValue;
        int x=v->map.grid[0]+(int)(id%width)-area.x,z=v->map.grid[1]+(int)(id/width)-area.y;
        unsigned total=(unsigned)(v->faces[key].length/sizeof(VistaFace));
        if(!total)continue;
        if(x<0||z<0||x>=80||z>=80){
            unsigned rise=vistaProminence(v,id);
            if(rise>=48)list[pages++]=(VistaSelection){VRemoteBit|id,id,total,384u-rise};
        }else{
            unsigned distance=(unsigned)((x-40)*(x-40)+(z-40)*(z-40));
            list[pages++]=(VistaSelection){(unsigned)(z*80+x),id,total,512u+distance};
        }
    }
    qsort(list,pages,sizeof(*list),vistaNearest);
    unsigned groups=0,faces=0,used=0,remotePages=0,remoteFaces=0;
    for(unsigned i=0;i<pages;i++){
        unsigned packets=(list[i].count+ReliefBatch-1)/ReliefBatch;
        if(groups+packets>VResidentGroups||faces+list[i].count>VResidentFaces)continue;
        if(list[i].page&VRemoteBit){
            if(remoteFaces+list[i].count>VRemoteBudget||groups+packets>VResidentGroups/4)continue;
            remotePages++;remoteFaces+=list[i].count;
        }
        faces+=list[i].count;groups+=packets;list[used++]=list[i];
    }
    VistaMemory* result=[VistaMemory new];
    result->info.groups=groups;
    result->info.faces=faces;
    memcpy(result->info.region,&area,sizeof(area));
    result->faces=sizeof(ReliefHeader)+groups*sizeof(ReliefGroup);
    result->mask=result->faces+faces*sizeof(ReliefFace);
    result->remotePages=remotePages;result->remoteFaces=remoteFaces;
    result->ground=vistaGround(v);
    // One bit per directory entry, in the same immutable packet as the
    // faces. The coarse copy disappears on the exact draw that replaces it.
    size_t marks=remotePages?4*(((size_t)width*v->map.grid[3]+31)/32):0;
    result->data=[dev newBufferWithLength:result->mask+6400+marks options:MTLResourceStorageModeShared];
    if(!result->data){free(list);return;}
    uint8_t* ptr=result->data.contents;
    memcpy(ptr,&result->info,sizeof(result->info));
    ReliefGroup* lines=(ReliefGroup*)(ptr+sizeof(ReliefHeader));
    ReliefFace* items=(ReliefFace*)(ptr+result->faces);
    uint8_t* mask=ptr+result->mask;
    memset(mask,0,6400+marks);
    uint32_t* remote=(uint32_t*)(mask+6400);
    unsigned next=0,packet=0;
    for(unsigned j=0;j<used;j++){
        VistaSelection entry=list[j];
        const VistaFace* data=v->faces[@(entry.address)].bytes;
        unsigned x=0,z=0;
        if(entry.page&VRemoteBit)remote[entry.address/32]|=1u<<(entry.address&31);
        else{
            x=(entry.page%80)*16;z=(entry.page/80)*16;
            mask[entry.page]=1;
        }
        // A silhouette should not turn transparent when it moves
        // between the ordinary ring and long-range face storage.
        unsigned tall=(entry.page&VRemoteBit)||vistaProminence(v,entry.address)>=48;
        for(unsigned i=0;i<entry.count;i+=ReliefBatch){
            unsigned n=MIN((unsigned)ReliefBatch,entry.count-i),low=384,high=0;
            for(unsigned a=0;a<n;a++){
                VistaFace face=data[i+a];
                uint32_t cell=face.cell,y=vistaY(cell);
                low=MIN(low,y);high=MAX(high,y+1);
                unsigned k=vistaFaceKind(face),side=vistaDirection(cell);
                uint32_t position=(x+(cell&15))|((z+((cell>>4)&15))<<11)|(y<<22);
                uint32_t bits=side|(k==6?((1u<<25)|(7u<<11)):0);
                // In client-only fields only material codes 1, 5
                // and 6 exist. The opaque codes 17...31 carry light
                // in the GPU packet. Orientation and depth stay exact.
                unsigned level=vistaFaceLight(face);
                unsigned tag=level?16+level:k;
                items[next+a]=(ReliefFace){position,(tag<<24)|(face.color&0xffffffu),bits};
            }
            lines[packet++]=(ReliefGroup){entry.page,next,n,low|(high<<9)|(tall<<18)};
            next+=n;
        }
    }
    free(list);
    v->builtAt=area;v->dirtyFaces=NO;
    @synchronized(v){v->pendingMemory=result;}
}
static void vistaInstallMemory(VistaState* v){
    // The camera can cross a detail boundary while a previous packet is
    // being built. A packet from another coordinate frame is never drawn.
    if(v->shell&&memcmp(v->reliefInfo.region,v->map.detail,16)){
        v->shell=nil;v->reliefInfo=(ReliefHeader){0};
        v->remotePages=v->remoteFaces=0;
    }
    VistaMemory* snapshot=nil;
    @synchronized(v){
        snapshot=v->pendingMemory;
        v->pendingMemory=nil;
    }
    if(!snapshot||memcmp(snapshot->info.region,v->map.detail,16))return;
    v->shell=snapshot->info.groups?snapshot->data:nil;
    v->reliefInfo=snapshot->info;
    v->faceOffset=snapshot->faces;
    v->layerOffset=snapshot->mask;
    v->remotePages=snapshot->remotePages;v->remoteFaces=snapshot->remoteFaces;
    v->fogTarget=snapshot->ground;
    if(!v->receivedHeight){v->fogHeight=snapshot->ground;v->receivedHeight=YES;}
}
