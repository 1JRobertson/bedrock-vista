// The horizontal survey stays resident. The moving vertical window reads
// compressed pages only after a verified geometric camera fix. The worker
// prepares immutable packets; only ordered GPU copies change the window.
#import "Wide.h"
#import "ProfileBook.h"
#import <zlib.h>
enum { VPageBatch=96, VPageBytes=4*VStrataWords, VPageSlots=VStrataEdge*VStrataEdge };
@interface VistaVolumes : NSObject {
@public
    int file;
    off_t start;
    NSData* index;
    NSMutableData* reference;
    VistaWide lookup;
    const uint32_t* soundings;
    dispatch_queue_t queue;
    id<MTLBuffer> volume,upload;
    uint32_t resident[VPageSlots],rejected[VPageSlots],destinations[VPageBatch];
    int x,z;
    unsigned count,pages,failed,version;
    BOOL started,loading,settled,profiled,catalog,sharedLayers;
}
@end
@implementation VistaVolumes
-(void)dealloc {if(file>=0)close(file);}
@end

static BOOL vistaCheckPage(const uint32_t* p,size_t bytes,unsigned addr){
    if(bytes<=VStrataFirst*4||bytes>VPageBytes||bytes%4||p[0]!=addr+1||
       p[1]!=bytes/4||p[2]>384||!p[3]||p[3]>384)return NO;
    for(unsigned c=0;c<256;c++){
        unsigned ref=p[VStrataOffsets+c],start=ref&4095,count=ref>>12;
        unsigned h=p[VStrataHead+c]&511;
        if(!h||h>p[2]||!count||count>p[3]||start<VStrataFirst||start+count>p[1])return NO;
        unsigned previous=384;
        for(unsigned i=0;i<count;i++){
            unsigned run=p[start+i],upper=run&511,lower=(run>>9)&511,k=(run>>18)&63;
            if(!k||k>63||upper>previous||lower>=upper)return NO;
            previous=lower;
        }
    }
    return YES;
}

// Validate every pointer used by the GPU, including a syntactically
// valid, rehashed file pointing outside its own dictionary. Tile words
// have already passed the independent directory check in Surface.inc.
static BOOL vistaCheckBook(const VistaStrataHeader* h,const uint32_t* data){
    unsigned width=h->grid[2],height=h->grid[3],slots=width*height;
    unsigned start=slots*2,groups=vistaBookPitch(width)*vistaBookPitch(height);
    BOOL encoded=h->version>=VBookVersion,shared=h->version>=VSharedBooks;
    unsigned firstData=start+VBookHeader+groups+(encoded?VCodeHeader:0u);
    if(h->version>=VSoundingVersion)firstData+=2u*slots;
    if(h->words<=firstData)return NO;
    const uint32_t* header=data+start;
    if(header[0]!=(encoded?VCodeMagic:VBookMagic)||header[1]!=vistaBookPitch(width)||header[2]!=groups)return NO;
    const uint32_t* directory=header+VBookHeader;
    unsigned limit=header[3];
    if(limit<firstData||limit>=h->words||directory[0]!=limit)return NO;
    unsigned pool=h->words,layers=0;
    if(encoded){
        pool=directory[groups];layers=directory[groups+1];
        unsigned unique=directory[groups+2];
        if(pool<=limit||pool>h->words||h->words-pool<VCodeTable||unique>VCodeTable||
           layers>=(1u<<27)||(layers+1u)/2u!=h->words-pool-VCodeTable)return NO;
        const uint32_t* stream=data+pool+VCodeTable;
        for(unsigned j=0;j<layers;j++)
            if(((stream[j>>1]>>((j&1u)*16u))&65535u)>=unique)return NO;
    }else if(shared){
        unsigned last=directory[groups-1];
        if(last>=h->words||data[last]>VBookLargest||1u+data[last]>h->words-last)return NO;
        pool=last+1u+data[last];
    }
    for(unsigned g=0;g<groups;g++){
        unsigned offset=directory[g],end=g+1<groups?directory[g+1]:pool;
        if(offset>=end||end>pool)return NO;
        const uint32_t* book=data+offset;
        unsigned records=encoded?end-offset-1u:*book;
        if(encoded&&*book!=pool+VCodeTable-offset)return NO;
        if(records>VBookLargest||1u+records>end-offset)return NO;
        unsigned pos=1u+records;
        if(shared&&pos!=end-offset)return NO;
        for(unsigned i=0;i<records;i++){
            unsigned ref=book[1+i],n=ref&31u;
            if(!n)return NO;
            if(encoded){
                pos=ref>>5;
                if(pos+n>layers)return NO;
            }else if(shared){
                pos=ref>>5;
                if(pos<pool-offset||pos+n>h->words-offset)return NO;
            }else if((ref>>5)!=pos||pos+n>end-offset)return NO;
            unsigned last=0;
            for(unsigned j=0;j<n;j++){
                unsigned r=vistaBookLayer(book,pos++,encoded),from=r&511u,to=(r>>9)&511u,id=(r>>18)&63u;
                if(!id||id==7||id==8||(!j&&from)||from<last||from>=to||from>384||
                   (j+1==n?to!=511:to>384))return NO;
                last=to;
            }
        }
        if(!shared&&pos!=end-offset)return NO;
    }
    for(unsigned a=0;a<slots;a++){
        unsigned at=data[2*a],spec=data[2*a+1];
        if(!at)continue;
        unsigned n=1+((spec>>8)&255u),first=at+8*(spec&15u);
        unsigned words=encoded?(n*vistaPaletteWidth(spec)+31u)/32u:n;
        if(at<firstData||first+words>limit)return NO;
        if(spec&64u)continue;
        if(encoded&&(spec>>16)&&(!(spec>>29)||n==1u))return NO;
        unsigned g=vistaBookCell(a,width);
        unsigned records=encoded?directory[g+1]-directory[g]-1u:data[directory[g]];
        for(unsigned j=0;j<n;j++){
            unsigned m=encoded?vistaPaletteRead(data+first,j,spec):data[first+j];
            unsigned k=(m>>9)&31u;
            if(!k||!(m&511u)||(m&511u)>384||(k!=6u&&(m>>14)>=records))return NO;
        }
    }
    return YES;
}

static id<MTLBuffer> vistaReadVolumes(VistaState* v,id<MTLDevice> dev,VistaSurface* surface){
    int fd=vistaOpen(v->folder,"vista.strata",sizeof(VistaStrataHeader),5ull<<30);
    if(fd<0)return nil;
    VistaVolumes* state=[VistaVolumes new];
    state->file=fd;
    VistaStrataHeader h;
    struct stat st;
    size_t slots=(size_t)v->map.grid[2]*v->map.grid[3];
    if(!vistaRead(fd,&h,sizeof(h))||h.magic!=VStrataMagic||h.version<VStrataVersion||h.version>VSoundingVersion||
       memcmp(h.world,v->map.world,32)||memcmp(h.field,v->map.checksum,32)||
       memcmp(h.grid,v->map.grid,16)||!h.columns||h.columns>slots||
       h.words<slots*2||h.words>(h.version>=VSharedBooks?(unsigned)VBookWords:(unsigned)VSurfaceWords)||fstat(fd,&st))return nil;
    size_t tableBytes=v->table.length,bytes=4ull*h.words,prefix=slots*sizeof(VistaOuter);
    size_t indexBytes=slots*sizeof(VistaStrataEntry);
    size_t capacity=prefix+bytes+ObservedLimit*ObservedWords*sizeof(uint32_t);
    state->start=sizeof(h)+tableBytes+bytes+indexBytes;
    if(st.st_size<=state->start||capacity>dev.maxBufferLength)return nil;
    id<MTLBuffer> table=[dev newBufferWithLength:tableBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> data=[dev newBufferWithLength:capacity options:MTLResourceStorageModeShared];
    NSMutableData* index=[NSMutableData dataWithLength:indexBytes];
    if(!table||!data||!index)return nil;
    uint32_t* words=(uint32_t*)((char*)data.contents+prefix);
    if(!vistaRead(fd,table.contents,tableBytes)||!vistaRead(fd,words,bytes)||
       !vistaRead(fd,index.mutableBytes,indexBytes))return nil;
    uint8_t stamp[32],digest[32];
    memcpy(stamp,h.checksum,32);
    memset(h.checksum,0,32);
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    CC_SHA256_Update(&ctx,&h,sizeof(h));
    CC_SHA256_Update(&ctx,table.contents,(CC_LONG)tableBytes);
    CC_SHA256_Update(&ctx,words,(CC_LONG)bytes);
    CC_SHA256_Update(&ctx,index.bytes,(CC_LONG)indexBytes);
    CC_SHA256_Final(digest,&ctx);
    VistaSurface bound=*surface;
    bound.words=h.words;
    if(memcmp(stamp,digest,32)||!vistaValidateSurface(&bound,words,table.contents,slots,h.version>=VBookVersion))return nil;
    if(h.version>=VLocalBooks&&!vistaCheckBook(&h,words))return nil;
    const VistaStrataEntry* entries=index.bytes;
    if(h.version>=VSoundingVersion)state->soundings=words+vistaSoundingOffset(h.grid[2],h.grid[3]);
    unsigned valid=0;
    for(size_t i=0;i<slots;i++){
        if(!entries[i].length){
            if(state->soundings&&(state->soundings[i*2]||state->soundings[i*2+1]))return nil;
            continue;
        }
        if(!words[2*i]||entries[i].length>VPageBytes+128||
           state->start+entries[i].offset+entries[i].length>st.st_size)return nil;
        valid++;
    }
    if(valid!=h.columns)return nil;
    state->volume=[dev newBufferWithLength:VPageSlots*VPageBytes options:MTLResourceStorageModeShared];
    if(!state->volume)return nil;
    // Zero address means empty. In particular neither negative world
    // coordinates nor a modulo collision can alias an unrelated page.
    uint32_t* ring=state->volume.contents;
    for(unsigned i=0;i<VPageSlots;i++)ring[i*VStrataWords]=0;
    // Keep a read-only copy of the original directory. The graphics
    // queue can replace its live entries with observed surfaces, never
    // the verified dictionary words used by the recognition worker.
    state->reference=[NSMutableData dataWithLength:slots*16];
    if(!state->reference)return nil;
    uint32_t* saved=state->reference.mutableBytes;
    uint64_t* keys=(uint64_t*)(saved+slots*2);
    VistaWide w={.index=saved,.data=words,.signatures=keys,.words=h.words,.encoded=h.version>=VBookVersion};
    memcpy(w.region,h.grid,sizeof(w.region));
    for(size_t addr=0;addr<slots;addr++)if(entries[addr].length){
        saved[2*addr]=words[2*addr];saved[2*addr+1]=words[2*addr+1];
        keys[addr]=vistaSignature(&w,(unsigned)addr);
    }
    state->catalog=h.version>=VLocalBooks;
    state->sharedLayers=h.version>=VSharedBooks;
    state->profiled=state->catalog||h.version==VProfileVersion;
    state->lookup=w;
    state->index=index;
    state->queue=dispatch_queue_create("local.bedrock.vista.columns",DISPATCH_QUEUE_SERIAL);
    uint32_t* incoming=(uint32_t*)((char*)table.contents+v->nearOffset);
    const uint32_t* current=(const uint32_t*)((const char*)v->table.contents+v->nearOffset);
    for(int i=0;i<6400;i++)
        if((current[i*321+320]&3u)>=2u)memcpy(incoming+i*321,current+i*321,1284);
    memcpy(data.contents,table.contents,prefix);
    v->table=table;
    v->volumes=state;
    surface->words=h.words;
    return data;
}

// This directory is immutable even after an in-game edit has
// replaced the corresponding live record on the graphics queue.
static BOOL vistaGetProfile(VistaState* v,unsigned address,uint32_t* values,uint32_t* directory){
    VistaVolumes* s=v->volumes;
    if(!s||!s->profiled)return NO;
    const VistaWide* w=&s->lookup;
    const uint32_t* original=w->index+2*address;
    if(!original[0]||(original[1]&64u))return NO;
    memcpy(directory,original,8);
    for(unsigned i=0;i<256;i++)values[i]=vistaReadTop(w,address,i);
    return YES;
}

// The submitted top of an opaque leaf can be classified as solid. Use
// both the high face and a neighboring species before inferring an open
// crown. Preserve the measured ceiling and the ground underneath it.
static uint32_t vistaChangedCrown(const uint32_t* source,unsigned c,uint32_t observed){
    uint32_t original=source[c];
    unsigned height=observed&511u,base=original&511u;
    unsigned k=(original>>9)&31u;
    unsigned paint=observed>>14,r=paint>>11,g=(paint>>5)&63u,b=paint&31u;
    unsigned crown=k==5?original:0;
    if(k==5){
        unsigned span=1+((original>>19)&7u)+((original>>22)&31u);
        base=base>span?base-span:0;
    }
    if(height<=base||height>base+39||(((observed>>9)&31u)!=5&&
       (g<=2*r+1||g<=2*b+1||height<base+2)))return 0;
    if(!crown){
        int x=c&15,z=c>>4,shortest=200;
        for(int j=MAX(z-5,0);j<=MIN(z+5,15);j++)
            for(int i=MAX(x-5,0);i<=MIN(x+5,15);i++){
                unsigned other=source[j*16+i];
                if(((other>>9)&31u)!=5)continue;
                int d=abs(i-x)+abs(j-z)+abs((int)(other&511u)-(int)height);
                if(d<shortest){shortest=d;crown=other;}
            }
    }
    if(!crown)return 0;
    unsigned lower=k==5?original>>27:vistaShortSlot(k==6?6:(original>>14)&63u);
    unsigned depth=MIN(height-base,1u+((crown>>19)&7u));
    unsigned gap=MIN(height-base-depth,31u);
    return height|(5u<<9)|(crown&(31u<<14))|((depth-1)<<19)|(gap<<22)|(lower<<27);
}
static BOOL vistaAdjustProfile(VistaState* v,unsigned address,uint32_t* values,
                               const uint32_t* observed,uint32_t* plain){
    uint32_t source[256];
    memset(plain,0,16*sizeof(uint32_t));
    BOOL changed=NO,ready=NO;
    for(unsigned i=0;i<256;i++){
        unsigned a=values[i],b=observed[i];
        unsigned ka=(a>>9)&31u,kb=(b>>9)&31u;
        if((a&511u)==(b&511u)&&((ka==6)==(kb==6)))continue;
        // The horizontal-face observer sees the sand beneath crossed
        // sugar cane. That measurement confirms its base and does not
        // establish removal of the plant. Never treat cacti as cards.
        if(ka==15u&&kb!=6u&&v->volumes->catalog&&(a&511u)>(b&511u)){
            const VistaWide* w=&v->volumes->lookup;
            uint32_t decoded[VBookLimit];
            unsigned n;
            const uint32_t* row=vistaBookAt(w->data,w->region[2],w->region[3],address,a,&n,decoded);
            if(n>=2u&&(row[0]>>18)==(15u|(3u<<6))&&
               (row[0]>>9&511u)==(a&511u)-(b&511u)&&(row[1]&511u)==(row[0]>>9&511u))continue;
        }
        if(!ready){
            if(v->volumes->catalog){
                const VistaWide* w=&v->volumes->lookup;
                for(unsigned j=0;j<256;j++)
                    source[j]=vistaBookSummary(w->data,w->region[2],w->region[3],address,values[j]);
            }else memcpy(source,values,sizeof(source));
            ready=YES;
        }
        a=source[i];
        // A partial snow layer rounds down on a horizontal triangle.
        if(ka==12u&&((a>>14)&63u)==37u&&(a&511u)==1+(b&511u)&&
           ((a>>20)&255u)<=4u&&kb!=6)continue;
        changed=YES;
        uint32_t crown=kb==6?0:vistaChangedCrown(source,i,b);
        if(crown){
            values[i]=crown;
            plain[8+(i>>5)]|=1u<<(i&31u); // short, independently corrected crown
        }else{
            values[i]=b;
            plain[i>>5]|=1u<<(i&31u);
        }
    }
    return changed;
}

// A geometry worker may need the same page while the GPU ring is
// being refilled. Use a private decode with the original receipt, not
// the moving ring, and leave the file pointer and upload state alone.
static BOOL vistaReadLayer(VistaVolumes* state,unsigned address,uint32_t* target){
    if(address>=state->index.length/sizeof(VistaStrataEntry))return NO;
    const VistaStrataEntry* entries=state->index.bytes;
    VistaStrataEntry d=entries[address];
    uint8_t compressed[VPageBytes+128];
    uLongf bytes=VPageBytes;
    return d.length&&d.length<=sizeof(compressed)&&
           pread(state->file,compressed,d.length,state->start+d.offset)==d.length&&
           uncompress((Bytef*)target,&bytes,compressed,d.length)==Z_OK&&
           crc32(0,(const Bytef*)target,(uInt)bytes)==d.crc&&vistaCheckPage(target,bytes,address);
}

static int vistaReadSeabed(void* context,unsigned address,uint32_t* target){
    return vistaReadLayer((__bridge VistaVolumes*)context,address,target);
}

typedef struct {
    unsigned land,hits,submerged,water,displaced,levels,patches,matched;
} VistaUnderlay;
static void vistaCheckLayer(const uint32_t* page,const VistaTop* cells,const VistaTop* bed,
                            int y,VistaUnderlay* totals){
    unsigned count=0,hits=0,below=0,levels=0;
    for(unsigned c=0;c<256;c++){
        VistaTop seen=vistaProbeCell(cells,c);
        if(!seen.type)continue;
        int top=seen.y+y+64;
        if(top<1||top>384)continue;
        unsigned ref=page[VStrataOffsets+c];
        const uint32_t* p=page+(ref&4095u);
        unsigned first=p[0]&511u;
        if(seen.type==4){
            // A different coastline is possible. Only compare water
            // with water, and reject a displaced water level.
            if(((p[0]>>18)&63u)==6u){
                if((int)first==top)totals->water++;
                else totals->displaced++;
            }
            if(!bed)continue;
            VistaTop other=vistaProbeCell(bed,c);
            if(other.type!=1||other.y>=seen.y)continue;
            seen=other;
            top=seen.y+y+64;
            if(top<1||top>384)continue;
        }
        count++;
        unsigned ceiling=385;
        for(unsigned i=0;i<(ref>>12);i++){
            unsigned run=p[i],id=(run>>18)&63u,high=run&511u;
            if((int)high<top)break;
            if((int)high==top){
                if(ceiling>high&&id!=6&&id!=7&&id!=8&&id!=37&&
                   (seen.type!=2||vistaLeafSlot(id))){
                    hits++;
                    levels|=1u<<(high&31u);
                    if(first>high)below++;
                }
                break;
            }
            // Never accept a buried mineral boundary as visible ground.
            if(id!=6&&id!=7&&id!=8&&!vistaLeafSlot(id))ceiling=(run>>9)&511u;
        }
    }
    totals->land+=count;totals->hits+=hits;
    if(hits>=32&&hits*5>=count*4){
        totals->patches++;totals->matched+=hits;
        totals->levels|=levels;totals->submerged+=below;
    }
}
static unsigned vistaLayerSupport(VistaUnderlay t){
    // Independently agreeing profiles, never a uniform liquid plane.
    if(t.patches<2||t.matched<96||__builtin_popcount(t.levels)<4)return 0;
    if(t.displaced&&t.displaced*20>t.water)return 0;
    return t.submerged>=48||t.water>=48||t.patches>=3?t.matched:0;
}
static unsigned vistaBelowSurface(VistaVolumes* state,const VistaVertex* mesh,size_t count,
                                  const float* eye,VistaUnderlay* result){
    int base[3];
    VistaTop* bed=calloc(VProbeEdge*VProbeEdge,sizeof(VistaTop));
    VistaTop* grid=vistaProbeLayers(mesh,count,eye,base,bed);
    if(!grid){free(bed);return 0;}
    uint32_t page[VStrataWords];
    const int32_t* region=state->lookup.region;
    unsigned reads=0;
    for(int r=0;r<=9&&reads<32;r++)for(int z=-r;z<=r&&reads<32;z++)for(int x=-r;x<=r&&reads<32;x++){
        if(abs(x)!=r&&abs(z)!=r)continue;
        int a=base[0]+x-region[0],b=base[2]+z-region[1];
        if((unsigned)a>=(unsigned)region[2]||(unsigned)b>=(unsigned)region[3])continue;
        const VistaTop* cells=vistaPatchBase(grid,x,z);
        unsigned n=0;
        for(unsigned c=0;c<256&&n<32;c++)n+=vistaProbeCell(cells,c).type!=0;
        if(n<32)continue;
        reads++;
        if(vistaReadLayer(state,(unsigned)(b*region[2]+a),page))
            vistaCheckLayer(page,cells,bed?vistaPatchBase(bed,x,z):NULL,16*base[1],result);
    }
    free(grid);free(bed);
    return vistaLayerSupport(*result);
}

static void vistaPageRead(VistaVolumes* state,simd_int4 grid,int x,int z){
    const VistaStrataEntry* entries=state->index.bytes;
    id<MTLBuffer> packet=nil;
    unsigned count=0,failed=0;
    BOOL done=YES;
    // Only perimeter cells can be new on ring r. Avoid revisiting
    // the interior of every smaller square when crossing a chunk.
    // Walk in complete rings to prioritize the first visible distances.
    for(int r=0;r<=30&&done;r++)for(int j=-r;j<=r&&done;j++)for(int i=-r;i<=r;i+=(abs(j)==r?1:2*r)){
        if(i*i+j*j>30*30)continue;
        int px=x+i,pz=z+j;
        int a=px-grid.x,b=pz-grid.y;
        if(a<0||b<0||a>=grid.z||b>=grid.w)continue;
        unsigned address=(unsigned)(b*grid.z+a);
        VistaStrataEntry d=entries[address];
        unsigned slot=(px&63)+64*(pz&63);
        if(!d.length||state->resident[slot]==address+1||state->rejected[slot]==address+1)continue;
        if(count>=VPageBatch){done=NO;break;}
        if(!packet){
            packet=[state->volume.device newBufferWithLength:VPageBatch*VPageBytes options:MTLResourceStorageModeShared];
            if(!packet){done=NO;break;}
        }
        uint32_t* target=(uint32_t*)packet.contents+count*VStrataWords;
        if(!vistaReadLayer(state,address,target)){
            // Keep the immutable surface for this address. Do not
            // retry a damaged page for every batch and every step.
            state->rejected[slot]=address+1;
            failed++;continue;
        }
        state->destinations[count++]=slot;
    }
    @synchronized(state){
        state->upload=count?packet:nil;
        state->count=count;state->failed+=failed;
        state->settled=done;state->loading=NO;
    }
}

static void vistaStream(VistaState* v,id<MTLCommandBuffer> cmd,VistaFrame frame){
    VistaVolumes* state=v->volumes;
    if(!state||!(frame.counts.z&256u))return;
    int x=(int)floorf(frame.now.eye.x/16.f),z=(int)floorf(frame.now.eye.z/16.f);
    @synchronized(state){
        if(state->loading)return;
        if(state->upload){
            id<MTLBlitCommandEncoder> blit=[cmd blitCommandEncoder];
            if(!blit)return;
            const uint32_t* packet=state->upload.contents;
            for(unsigned i=0;i<state->count;i++){
                unsigned slot=state->destinations[i];
                state->resident[slot]=packet[i*VStrataWords];
                [blit copyFromBuffer:state->upload sourceOffset:i*VPageBytes toBuffer:state->volume
                     destinationOffset:slot*VPageBytes size:packet[i*VStrataWords+1]*4];
            }
            [blit endEncoding];
            state->pages+=state->count;state->version++;
            state->upload=nil;state->count=0;
            v->fieldReady=NO;
        }
        if(state->started&&state->settled&&state->x==x&&state->z==z)return;
        state->x=x;state->z=z;state->started=YES;state->loading=YES;
        simd_int4 grid=frame.grid;
        dispatch_async(state->queue,^{@autoreleasepool{vistaPageRead(state,grid,x,z);}});
    }
}
