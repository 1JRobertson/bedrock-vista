// A view of the base of a structure and a view of its roof can have
// zero block tops in common. A vertical surface still fixes the same
// three section offsets. Vote in one pass over the saved wall faces,
// then verify the winning translation against the sorted face pages.
typedef struct {VistaFace face;int x,z,next;} VistaSideProbe;
typedef struct {uint32_t key,hits;} VistaSideVote;
static unsigned vistaSideKey(VistaFace f){
    unsigned d=vistaDirection(f.cell);
    return (f.cell&4095u)|((d<2?d:d-2)<<12)|((vistaFaceKind(f)==5)<<14);
}
static BOOL vistaSideColor(VistaFace a,VistaFace b){
    if(vistaFaceKind(a)!=vistaFaceKind(b))return NO;
    for(int i=0;i<24;i+=8){
        if(abs((int)((a.color>>i)&255)-(int)((b.color>>i)&255))>60)return NO;
    }
    return YES;
}
static VistaMatch vistaSides(VistaState* v,const VistaVertex* mesh,size_t count,const float* pos){
    VistaMatch result={0};
    const int32_t* rect=v->map.grid;
    if(!v->faces.count||!mesh||!count||count%3||count>VMaxRecords||!pos||
       rect[2]<1||rect[2]>1217||rect[3]<1||rect[3]>1217)return result;
    float eye[3];
    int base[3];
    for(int j=0;j<3;j++){
        if(!isfinite(pos[j])||fabsf(pos[j])>30000000.f)return result;
        base[j]=(int)floorf(pos[j]/16.f);
        eye[j]=pos[j]-16.f*base[j];
    }
    eye[1]+=128.f;
    enum {Sample=768,Slots=131072,Bins=32768};
    VistaSideProbe probes[Sample];
    unsigned total=0;
    for(size_t i=0;i<count;i+=3){
        VistaSideProbe p={0};
        if(!vistaFaceAt(mesh+i,eye,&p.x,&p.z,&p.face)||p.x< -16||p.x>15||p.z< -16||p.z>15)continue;
        int axis=vistaDirection(p.face.cell)/2;
        if(axis==1)continue;
        ++total;
        unsigned slot=total<=Sample?total-1:vistaMix(total^(uint32_t)i^0x13c42aceu)%total;
        if(slot<Sample)probes[slot]=p;
    }
    if(total<48)return result;
    unsigned* heads=calloc(Bins,sizeof(*heads));
    VistaSideVote* votes=calloc(Slots,sizeof(*votes));
    if(!heads||!votes){free(heads);free(votes);return result;}
    unsigned size=0;
    for(unsigned i=0;i<MIN(total,Sample);i++){
        VistaSideProbe p=probes[i];
        unsigned hash=vistaSideKey(p.face),link=heads[hash];
        for(;link;link=probes[link-1].next){
            VistaSideProbe a=probes[link-1];
            if(a.face.cell==p.face.cell&&a.x==p.x&&a.z==p.z)break;
        }
        if(link)continue;
        p.next=heads[hash];probes[size++]=p;heads[hash]=size;
    }
    result.total=result.land=size;
    unsigned used=0,attempts=0;
    uint32_t winner=0;
    for(NSNumber* page in v->faces){
        int ix=page.intValue%rect[2],iz=page.intValue/rect[2];
        NSData* row=v->faces[page];
        const VistaFace* items=row.bytes;
        for(size_t i=0;i<row.length/sizeof(*items);i++){
            VistaFace face=items[i];
            if(vistaDirection(face.cell)/2==1)continue;
            for(unsigned link=heads[vistaSideKey(face)];link;link=probes[link-1].next){
                if(++attempts>2000000)goto cleanup;
                VistaSideProbe p=probes[link-1];
                if(!vistaSideColor(face,p.face))continue;
                int x=ix-p.x,z=iz-p.z,y=((int)vistaY(face.cell)-(int)vistaY(p.face.cell))/16;
                if(x<0||z<0||x>=rect[2]||z>=rect[3])continue;
                // The shared low four y bits guarantee integral section offsets.
                uint32_t key=(uint32_t)x|((uint32_t)z<<11)|((uint32_t)(y+24)<<22);
                unsigned slot=vistaMix(key)&(Slots-1);
                while(votes[slot].key&&votes[slot].key!=key)slot=(slot+1)&(Slots-1);
                if(!votes[slot].key){
                    if(++used>Slots*3/4)goto cleanup;
                    votes[slot].key=key;
                }
                votes[slot].hits++;
            }
        }
    }
    for(unsigned j=0;j<Slots;j++){
        unsigned n=votes[j].hits;
        if(n>result.hits){
            result.runnerUp=result.hits;result.hits=n;winner=votes[j].key;
        }else if(n>result.runnerUp)result.runnerUp=n;
    }
    if(result.hits<48||result.hits*4<size||result.hits<result.runnerUp+24||result.hits*4<result.runnerUp*5)goto cleanup;
    {
        int x=winner&2047,z=(winner>>11)&2047,y=(int)(winner>>22)-24;
        int lo=384,hi=0;
        unsigned verified=0,axes[3]={0},pages[32]={0};
        for(unsigned i=0;i<size;i++){
            VistaSideProbe p=probes[i];
            int u=x+p.x,w=z+p.z,alt=(int)vistaY(p.face.cell)+16*y;
            if(u<0||u>=rect[2]||w<0||w>=rect[3]||alt<0||alt>=384)continue;
            NSData* row=v->faces[@(u+rect[2]*w)];
            if(!row.length)continue;
            p.face.cell=(p.face.cell&~(511u<<8))|((uint32_t)alt<<8);
            const VistaFace* found=bsearch(&p.face,row.bytes,row.length/sizeof(VistaFace),sizeof(VistaFace),vistaOrderFaces);
            if(!found||!vistaSideColor(*found,p.face))continue;
            uint32_t bit=1u<<(p.x+16);
            if(!(pages[p.z+16]&bit)){pages[p.z+16]|=bit;result.tiles++;}
            axes[vistaDirection(p.face.cell)/2]++;
            lo=MIN(lo,alt);hi=MAX(hi,alt);
            verified++;
        }
        if(verified!=result.hits||result.tiles<3||hi-lo<6||axes[0]<8||axes[2]<8)goto cleanup;
        result.shift[0]=16*(x+rect[0]-base[0]);
        result.shift[1]=16*(y+8-base[1]);
        result.shift[2]=16*(z+rect[1]-base[2]);
        if(!result.shift[0]&&!result.shift[1]&&!result.shift[2])result.overlap=result.agreed=verified;
        result.valid=2;
    }
cleanup:
    free(heads);free(votes);
    return result;
}
