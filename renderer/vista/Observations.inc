// Provenance stays separate. These are observed horizontal faces, not a
// claim to know blocks behind them or a complete authoritative column.
// A field with no imported columns can grow from gameplay alone.
typedef struct {uint32_t address,values[256];} ObservedPage;
typedef struct {uint32_t magic,count;char world[32];uint8_t checksum[32];} ObservationHeader;
enum {ObservedLimit=16384,ObservedMagic=0x324f4c56,ObservedWords=256+8+8};
static BOOL vistaGetProfile(VistaState* v,unsigned address,uint32_t* values,uint32_t* directory);
static BOOL vistaAdjustProfile(VistaState* v,unsigned address,uint32_t* values,const uint32_t* observed,uint32_t* plain);
static void vistaPage(const uint32_t* src,uint32_t* dst){
    memcpy(dst,src,256*sizeof(uint32_t));
    int last=0,offset=256;
    for(int w=8;w;w/=2){
        for(int z=0;z<w;z++)for(int x=0;x<w;x++){
            int j=last+4*w*z+2*x;
            uint32_t m=0;
            for(int k=0;k<4;k++){
                uint32_t val=dst[j+(k&1)+(k>>1)*w*2];
                if((val&511)>(m&511))m=val;
            }
            dst[offset+z*w+x]=m;
        }
        last=offset;offset+=w*w;
    }
}
static void vistaRestore(VistaState* v){
    v->saved=[NSMutableDictionary new];v->changes=[NSMutableSet new];
    v->worker=dispatch_queue_create("local.bedrock.vista.observations",DISPATCH_QUEUE_SERIAL);
    int fd=vistaOpen(v->storage,"observations.dat",sizeof(ObservationHeader),
                     sizeof(ObservationHeader)+sizeof(ObservedPage)*ObservedLimit);
    if(fd<0)return;
    ObservationHeader info;
    if(!vistaRead(fd,&info,sizeof(info)) || info.magic!=ObservedMagic || !info.count ||
        info.count>ObservedLimit || memcmp(info.world,v->map.world,32)){close(fd);return;}
    NSMutableData* source=[NSMutableData dataWithLength:(NSUInteger)info.count*sizeof(ObservedPage)];
    struct stat st;
    BOOL ok=!fstat(fd,&st)&&(uint64_t)st.st_size==sizeof(info)+source.length&&
            vistaRead(fd,source.mutableBytes,source.length);
    close(fd);
    uint8_t hash[32];
    if(!ok||memcmp(CC_SHA256(source.bytes,(CC_LONG)source.length,hash),info.checksum,32))return;
    const ObservedPage* records=source.bytes;
    NSMutableSet<NSNumber*>* keys=[NSMutableSet new];
    for(unsigned i=0;i<info.count;i++){
        if(records[i].address>=(uint32_t)(v->map.grid[2]*v->map.grid[3]))return;
        NSNumber *key=@(records[i].address);
        if([keys containsObject:key])return;
        [keys addObject:key];
        BOOL occupied=NO;
        for(unsigned j=0;j<256;j++){
            uint32_t word=records[i].values[j];
            if(!word)continue;
            unsigned material=(word>>9)&31;
            if(!(word&511)||(word&511)>384||(material!=1&&material!=5&&material!=6))return;
            occupied=YES;
        }
        if(!occupied)return;
    }
    for(unsigned i=0;i<info.count;i++){
        NSNumber *key=@(records[i].address);
        v->saved[key]=[NSMutableData dataWithBytes:&records[i] length:sizeof(ObservedPage)];
        if(!v->map.columns)[v->changes addObject:key];
    }
    v->restored=(uint32_t)v->saved.count;
    memcpy(v->receipt,info.checksum,32);
}
#include "Memory.inc"
#include "Sides.inc"
static VistaMatch vistaReview(VistaState* v,const VistaVertex* vertices,NSUInteger count,const float* pos) {
    // This worker is the only writer to the CPU observation table.
    // Build a sparse index into it, never read back a buffer that the
    // GPU is updating. Empty rows need no translation search.
    VistaMatch empty={0};
    if(!v->saved.count)return empty;
    const int32_t* rect=v->map.grid;
    unsigned width=(unsigned)rect[2],height=(unsigned)rect[3];
    const uint32_t** references=calloc((size_t)width*height,sizeof(*references));
    VistaInterval* ranges=calloc(height,sizeof(*ranges));
    if(!references||!ranges){free(references);free(ranges);return empty;}
    for(NSData* data in v->saved.allValues){
        const ObservedPage* page=data.bytes;
        references[page->address]=page->values;
        vistaInterval(ranges,page->address%width,page->address/width,width,height);
    }
    VistaMatch match=vistaLocate(vertices,count,pos,NULL,rect,references,ranges);
    free(references);free(ranges);
    if(!match.valid&&v->faces.count){
        VistaMatch sides=vistaSides(v,vertices,count,pos);
        if(sides.valid)return sides;
    }
    return match;
}
static void vistaSave(VistaState* v) {
    if(!v->saved.count)return;
    ObservationHeader info={.magic=ObservedMagic,.count=(uint32_t)v->saved.count};
    memcpy(info.world,v->map.world,32);
    NSMutableData* data=[NSMutableData dataWithLength:sizeof(info)];
    for(NSData* row in v->saved.allValues)[data appendData:row];
    CC_SHA256((const char*)data.bytes+sizeof(info),(CC_LONG)(data.length-sizeof(info)),info.checksum);
    memcpy(data.mutableBytes,&info,sizeof(info));
    NSString* name=[v->storage stringByAppendingPathComponent:@"observations.dat"];
    struct stat st;
    if(!lstat(name.fileSystemRepresentation,&st) && (!S_ISREG(st.st_mode)||st.st_uid!=getuid()||
       st.st_nlink!=1 || (st.st_mode&077)))return;
    if([data writeToFile:name options:NSDataWritingAtomic error:nil]){
        chmod(name.fileSystemRepresentation,0600);
        memcpy(v->receipt,info.checksum,32);
        if(v->explore)vistaSaveFaces(v);
    }
}
static void vistaObserved(VistaState *v,id<MTLBuffer> records,NSData* sections,V3 eye,simd_int4 detail,BOOL save,
                          const uint8_t* levels) {
    const VistaVertex* vertices=records.contents;
    const VistaSection* meta=sections.bytes;
    NSMutableDictionary<NSNumber*,NSMutableData*>* measured=[NSMutableDictionary new];
    int width=v->map.grid[2];
    for(NSUInteger part=0;part<sections.length/sizeof(VistaSection);part++) {
        const VistaSection* s=&meta[part];
        int x=s->x-v->map.grid[0],z=s->z-v->map.grid[1];
        if(x<0||z<0||x>=width||z>=v->map.grid[3])continue;
        uint32_t addr=(uint32_t)(z*width+x);
        NSNumber *key=@(addr);
        NSMutableData *row=measured[key];
        if(!row)measured[key]=row=[NSMutableData dataWithLength:sizeof(ObservedPage)];
        ObservedPage* page=row.mutableBytes;
        page->address=addr;
        const VistaVertex* p=vertices+s->first;
        for(unsigned i=0;i<s->count;i+=3,p+=3){
            if(!p->color||(p->color>>24)==3||fabsf(p[0].xyz[1]-p[1].xyz[1])>.015f||fabsf(p[0].xyz[1]-p[2].xyz[1])>.015f)continue;
            float a=p[1].xyz[0]-p[0].xyz[0],b=p[1].xyz[2]-p[0].xyz[2];
            float c=p[2].xyz[0]-p[0].xyz[0],d=p[2].xyz[2]-p[0].xyz[2];
            if(b*c-a*d<.32f)continue;
            int u=(int)floorf(p[0].xyz[0]+eye.x+(a+c)/3.f)-s->x*16;
            int w=(int)floorf(p[0].xyz[2]+eye.z+(b+d)/3.f)-s->z*16;
            int height=(int)roundf(p[0].xyz[1]+eye.y)+64;
            if(height<1||height>384||u<0||w<0||u>=16||w>=16)continue;
            uint32_t* value=&page->values[u+16*w];
            if((int)(*value&511)>=height)continue;
            uint32_t rgb=p->color;
            uint32_t k=rgb>>24;
            uint32_t material=k==4?6:k==2?5:1;
            if(k==4)rgb=0x348d94;
            *value=(uint32_t)height|(material<<9)|((rgb&0xf80000)<<6)|((rgb&0xfc00)<<9)|((rgb&0xf8)<<11)|
                   (material==6?0x80000000u:0);
        }
    }
    @synchronized(v){
        for(NSNumber* key in measured){
            const ObservedPage* newPage=measured[key].bytes;
            NSMutableData* previous=v->saved[key];
            if(!previous&&v->saved.count>=ObservedLimit)continue;
            ObservedPage* old=previous.mutableBytes;
            BOOL changed=NO;
            for(int i=0;i<256;i++){
                if(!newPage->values[i])continue;
                if(!old){
                    v->saved[key]=previous=[NSMutableData dataWithLength:sizeof(ObservedPage)];
                    old=previous.mutableBytes;old->address=newPage->address;
                }
                // A lower ledge observed from below a known roof
                // cannot disprove the roof. Looking down from above
                // still observes a removed marker on the next pass.
                int top=(int)(old->values[i]&511u);
                if(top>(int)(newPage->values[i]&511u)&&top-64>eye.y+.2f)continue;
                if(old->values[i]!=newPage->values[i]){
                    old->values[i]=newPage->values[i];changed=YES;
                }
            }
            if(changed&&(!v->map.columns||v->surface))[v->changes addObject:key];
        }
    }
    // Only this worker mutates the dictionary. Do not keep the render
    // thread's short queue lock across file I/O or packet construction.
    if(v->explore){
        vistaFaces(v,vertices,sections,eye,levels);
        vistaPrepareMemory(v,records.device,detail);
    }
    uint64_t timestamp=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if(save||timestamp>=v->saveAt){
        v->saveAt=timestamp+6000000000ull;
        vistaSave(v);
    }
    @synchronized(v){v->recording=NO;}
}
// Fixed surveys retain their original registration reference, relief
// and on-disk hashes. Only the exact display buffer gets a replacement.
// Require a complete roof. A partial draw of the lakebed, the inside
// of a cave or the back of a hillside is not a new coastline.
static void vistaCorrectPage(VistaState* v,id<MTLBlitCommandEncoder> enc,id<MTLBuffer> upload,
                             size_t offset,const ObservedPage* page,size_t total){
    unsigned addr=page->address,width=(unsigned)v->map.grid[2];
    int x=v->map.grid[0]+(int)(addr%width),z=v->map.grid[1]+(int)(addr/width);
    const int32_t* region=v->reliefInfo.region;
    if(x>=region[0]&&x<region[0]+region[2]&&z>=region[1]&&z<region[1]+region[3])return;
    const VistaOuter* original=v->table.contents;
    if(!original[addr].bounds)return;
    uint32_t peak=0,low=384,wet=0;
    for(int i=0;i<256;i++){
        uint32_t word=page->values[i],h=word&511u,k=(word>>9)&31u;
        if(h<127||h>384||(k!=1&&k!=5&&k!=6))return;
        if(h>(peak&511u))peak=word;
        low=MIN(low,h);
        wet+=k==6;
    }
    NSNumber* key=@(addr);
    NSNumber* slot=v->surfaceSlots[key];
    uint32_t* p=(uint32_t*)upload.contents+offset;
    uint32_t* record=p+ObservedWords;
    BOOL profiles=vistaGetProfile(v,addr,p,record+2);
    BOOL changed=!profiles||vistaAdjustProfile(v,addr,p,page->values,p+256);
    size_t prefix=total*sizeof(VistaOuter);
    if(!changed){
        if(!slot||(slot.unsignedIntValue&0x80000000u))return;
        v->surfaceSlots[key]=@(slot.unsignedIntValue|0x80000000u);
        // A removed edit reinstates the original packed directory.
        memcpy(record,original+addr,sizeof(VistaOuter));
    }else{
        if(!slot){
            if(v->surfaceSlots.count>=ObservedLimit)return;
            v->surfaceSlots[key]=slot=@(v->surfaceWords+ObservedWords*(uint32_t)v->surfaceSlots.count);
        }
        if(!profiles)memcpy(p,page->values,sizeof(page->values));
        else{
            // Rounded snow tops and the ground below crossed reeds
            // deliberately retain the measured profile. Cull against
            // the final heights, including those retained neighbors.
            for(unsigned i=0;i<256;i++){
                uint32_t height=p[i]&511u;
                if(height>(peak&511u))peak=(page->values[i]&~511u)|height;
                low=MIN(low,height);
            }
        }
        record[0]=peak;
        record[1]=low|((peak&511u)<<9)|(256u<<18)|(((wet*31u+128u)/256u)<<27);
        record[2]=slot.unsignedIntValue&0x7fffffffu;
        if(record[2]!=slot.unsignedIntValue)v->surfaceSlots[key]=@(record[2]);
        record[3]=128u|(profiles?64u:0u)|((wet==256&&low==127&&(peak&511u)==127)?32u:0u);
        [enc copyFromBuffer:upload sourceOffset:offset*4 toBuffer:v->surface
             destinationOffset:prefix+(size_t)record[2]*4 size:(profiles?ObservedWords:256)*4];
    }
    [enc copyFromBuffer:upload sourceOffset:(offset+ObservedWords)*4 toBuffer:v->surface
         destinationOffset:addr*sizeof(VistaOuter) size:sizeof(VistaOuter)];
    [enc copyFromBuffer:upload sourceOffset:(offset+ObservedWords+2)*4 toBuffer:v->surface
         destinationOffset:prefix+(size_t)addr*8 size:8];
    v->updated++;
}
static void vistaUpload(VistaState* v,id<MTLCommandBuffer> cmd) {
    // Never write CPU-side into a table while a prior GPU frame can use
    // it. Encode observed changes in order on the game's graphics queue.
    if(!v->saved||(v->map.columns&&!v->surface))return;
    NSMutableData *copy=[NSMutableData data];
    size_t width=(size_t)v->map.grid[2],total=width*v->map.grid[3];
    enum {Step=352};
    id<MTLBuffer> upload=nil;
    id<MTLBlitCommandEncoder> enc=nil;
    @synchronized(v){
        if(!v->changes.count&&!v->rebase&&!v->clearMap)return;
        upload=[cmd.device newBufferWithLength:128*Step*4 options:MTLResourceStorageModeShared];
        if(!upload)return;
        enc=[cmd blitCommandEncoder];
        if(!enc)return;
        if(v->clearMap){
            [enc fillBuffer:v->table range:NSMakeRange(0,v->table.length) value:0];
            v->clearMap=NO;
        }
        if(v->rebase){
            // The outer record keeps its absolute address. All finer
            // records use the new center, including the medium ring.
            size_t outer=total*sizeof(VistaOuter);
            [enc fillBuffer:v->table range:NSMakeRange(outer,v->table.length-outer) value:0];
            for(NSNumber* key in v->saved){
                unsigned addr=key.unsignedIntValue;
                int x=v->map.grid[0]+(int)(addr%width)-v->map.detail[0]-40;
                int z=v->map.grid[1]+(int)(addr/width)-v->map.detail[1]-40;
                if(x>=-VMidSpan/2&&x<VMidSpan/2&&z>=-VMidSpan/2&&z<VMidSpan/2)[v->changes addObject:key];
            }
            v->rebase=NO;
        }
        for(NSNumber *key in v->changes.allObjects){
            [copy appendData:v->saved[key]];
            [v->changes removeObject:key];
            if(copy.length>=128*sizeof(ObservedPage))break;
        }
    }
    const ObservedPage* list=copy.bytes;
    size_t count=copy.length/sizeof(ObservedPage);
    for(size_t j=0;j<count;j++){
        uint32_t* p=(uint32_t*)upload.contents+j*Step;
        unsigned addr=list[j].address;
        if(addr>=total)continue;
        if(v->map.columns){
            vistaCorrectPage(v,enc,upload,j*Step,&list[j],total);
            continue;
        }
        int x=v->map.grid[0]+(int)(addr%width),z=v->map.grid[1]+(int)(addr/width);
        x-=v->map.detail[0];z-=v->map.detail[1];
        BOOL detailed=x>=0&&z>=0&&x<80&&z<80;
        int mx=x+(VMidSpan-80)/2,mz=z+(VMidSpan-80)/2;
        uint32_t source[256]={0};
        // An unobserved cell is zero. No underlying copy of the game
        // world or of its resources is needed by this path.
        for(unsigned i=0;i<256;i++)if(list[j].values[i])source[i]=list[j].values[i];
        vistaPage(source,p);
        int low=384,high=0,known=0;
        unsigned water=0;
        for(int i=0;i<256;i++)if(p[i]){
            int y=(int)(p[i]&511);low=MIN(low,y);high=MAX(high,y);known++;
            if(((p[i]>>9)&31u)==6)water++;
        }
        // The five high bits are an area fraction, not a material
        // or an extra height. Only the atmospheric boundary reads it.
        p[341]=high?((uint32_t)(low|(high<<9)|(known<<18))|(((water*31+128)/256)<<27)):0;
        [enc copyFromBuffer:upload sourceOffset:(j*Step+340)*4 toBuffer:v->table
             destinationOffset:addr*sizeof(VistaOuter) size:sizeof(VistaOuter)];
        if(mx>=0&&mz>=0&&mx<VMidSpan&&mz<VMidSpan) {
            size_t mid=total*sizeof(VistaOuter)+(mz*VMidSpan+mx)*sizeof(VistaMiddle);
            [enc copyFromBuffer:upload sourceOffset:(j*Step+320)*4 toBuffer:v->table
                 destinationOffset:mid size:sizeof(VistaMiddle)];
        }
        if(detailed){
            size_t nearOffset=v->nearOffset+(size_t)(z*80+x)*1284;
            p[342]=1;
            [enc copyFromBuffer:upload sourceOffset:j*Step*4 toBuffer:v->table destinationOffset:nearOffset size:1280];
            [enc copyFromBuffer:upload sourceOffset:(j*Step+342)*4 toBuffer:v->table
                 destinationOffset:nearOffset+1280 size:4];
        }
        v->updated++;
    }
    [enc endEncoding];
}
