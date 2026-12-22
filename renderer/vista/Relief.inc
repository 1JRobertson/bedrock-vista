static BOOL vistaMemoryPipeline(VistaState* v,id<MTLDevice> dev,id<MTLLibrary> lib,MTLRenderPipelineDescriptor* desc){
    desc.vertexFunction=[lib newFunctionWithName:@"reliefFace"];
    desc.fragmentFunction=[lib newFunctionWithName:@"recordMemory"];
    if(!desc.vertexFunction||!desc.fragmentFunction)return NO;
    NSError* error=nil;
    v->relief=[dev newRenderPipelineStateWithDescriptor:desc error:&error];
    v->groups=vistaKernel(dev,lib,@"visibleRelief");
    v->markFaces=vistaKernel(dev,lib,@"vistaMarkFaces");
    v->groupOrder=[dev newBufferWithLength:VResidentGroups*8 options:MTLResourceStorageModePrivate];
    v->groupDraw=[dev newBufferWithLength:sizeof(VistaDraw) options:MTLResourceStorageModeShared];
    if(!v->relief||!v->groups||!v->markFaces||!v->groupOrder||!v->groupDraw)return NO;
    *(VistaDraw*)v->groupDraw.contents=(VistaDraw){6*ReliefBatch,0,0,0,0};
    return YES;
}
static void vistaRelief(VistaState *v,id<MTLDevice> dev,id<MTLLibrary> lib,MTLRenderPipelineDescriptor* desc){
    int fd=vistaOpen(v->folder,"vista.relief",sizeof(ReliefHeader),72u<<20);
    if(fd<0)return;
    ReliefHeader h={0};
    if(!vistaRead(fd,&h,sizeof(h))||h.magic!=ReliefMagic||h.version!=1||!h.groups||!h.faces||
       h.groups>ReliefMaxGroups||h.faces>ReliefMaxFaces||h.region[2]<1||h.region[2]>53||h.region[3]<1||
       h.region[3]>53||memcmp(h.world,v->map.world,32)||memcmp(h.field,v->map.checksum,32)){
        close(fd);return;
    }
    for(int a=0;a<2;a++){
        if(h.region[a]<v->map.detail[a] || h.region[a]>v->map.detail[a]+80-h.region[a+2]){
            close(fd);return;
        }
    }
    NSUInteger pages=(NSUInteger)h.region[2]*h.region[3];
    NSUInteger start=sizeof(h)+h.groups*sizeof(ReliefGroup);
    NSUInteger layers=start+h.faces*sizeof(ReliefFace);
    NSUInteger size=layers+pages*256*8;
    struct stat st;
    if(fstat(fd,&st)||(size_t)st.st_size!=size){close(fd);return;}
    id<MTLBuffer> b=[dev newBufferWithLength:size options:MTLResourceStorageModeShared];
    BOOL ok=b&&vistaRead(fd,(char*)b.contents+sizeof(h),size-sizeof(h));
    close(fd);
    if(!ok)return;
    ReliefHeader copy=h;memset(copy.checksum,0,32);
    memcpy(b.contents,&copy,sizeof(copy));
    uint8_t digest[32];
    if(memcmp(CC_SHA256(b.contents,(CC_LONG)size,digest),h.checksum,32))return;
    const ReliefGroup* lines=(const ReliefGroup*)((const char*)b.contents+sizeof(h));
    unsigned index=0;
    for(unsigned i=0;i<h.groups;i++){
        ReliefGroup line=lines[i];
        if(line.page>=pages||line.first!=index||line.count==0||line.count>ReliefBatch||
           line.count>h.faces-index||line.bounds>>9>384||(line.bounds&511)>line.bounds>>9)return;
        index+=line.count;
    }
    if(index!=h.faces)return;
    desc.vertexFunction=[lib newFunctionWithName:@"reliefFace"];
    desc.fragmentFunction=[lib newFunctionWithName:@"recordRelief"];
    if(!desc.vertexFunction||!desc.fragmentFunction)return;
    NSError* error=nil;
    v->relief=[dev newRenderPipelineStateWithDescriptor:desc error:&error];
    v->groups=vistaKernel(dev,lib,@"visibleRelief");
    v->sampleBlocks=vistaKernel(dev,lib,@"vistaSamples");
    v->resolve=vistaKernel(dev,lib,@"vistaResolve");
    v->groupOrder=[dev newBufferWithLength:h.groups*8 options:MTLResourceStorageModePrivate];
    v->groupDraw=[dev newBufferWithLength:sizeof(VistaDraw) options:MTLResourceStorageModeShared];
    v->ballots=[dev newBufferWithLength:VBrushCount*257*16 options:MTLResourceStorageModePrivate];
    v->brushes=[dev newBufferWithLength:VBrushCount*16 options:MTLResourceStorageModeShared];
    v->airColors=[dev newBufferWithLength:VBrushCount*16 options:MTLResourceStorageModePrivate];
    if(!v->airColors||!v->relief||!v->groups||!v->sampleBlocks||!v->resolve||!v->groupOrder||
       !v->groupDraw||!v->ballots||!v->brushes)return;
    *(VistaDraw*)v->groupDraw.contents=(VistaDraw){6*ReliefBatch,0,0,0,0};
    memset(v->brushes.contents,0,v->brushes.length);
    Basin water=buildBasin(16*h.region[2],16*h.region[3],(const char*)b.contents+start,h.faces);
    if(water.data){
        v->basin=[dev newBufferWithBytes:water.data length:water.count*sizeof(uint32_t)
                               options:MTLResourceStorageModeShared];
        free(water.data);
    }
    v->shell=b;v->reliefInfo=h;v->faceOffset=start;v->layerOffset=layers;
    // Replacing an entire page with faces happens only after validation.
    uint32_t* near=(uint32_t*)((char*)v->table.contents+v->nearOffset);
    for(unsigned i=0;i<h.groups;i++){
        int x=h.region[0]-v->map.detail[0]+(int)(lines[i].page%(unsigned)h.region[2]);
        int z=h.region[1]-v->map.detail[1]+(int)(lines[i].page/(unsigned)h.region[2]);
        near[(x+z*80)*321+320]=3;
    }
}
static BOOL vistaMaterials(VistaState* v,LightPass* p){
    BOOL reset=!p->gliding&&v->materialAtlas!=p->atlas;
    unsigned window=v->volumes?v->volumes->version:0;
    BOOL entered=window&&(!v->calibratedWindow||window-v->calibratedWindow>=8);
    BOOL calibrate=!p->gliding&&!v->explore&&(reset||entered||v->sequence%67==0);
    id<MTLBlitCommandEncoder> init=[p->command blitCommandEncoder];
    if(!init)return NO;
    [init fillBuffer:v->groupDraw range:NSMakeRange(4,4) value:0];
    if(!v->explore&&reset){
        [init fillBuffer:v->brushes range:NSMakeRange(0,v->brushes.length) value:0];
        [init fillBuffer:v->airColors range:NSMakeRange(0,v->airColors.length) value:0];
        if(v->plantCells)[init fillBuffer:v->plantCells range:NSMakeRange(0,v->plantCells.length) value:0];
    }
    if(calibrate)[init fillBuffer:v->ballots range:NSMakeRange(0,v->ballots.length) value:0];
    [init endEncoding];
    if(!calibrate)return YES;
    id<MTLComputeCommandEncoder> e=[p->command computeCommandEncoder];
    if(!e)return NO;
    [e waitForFence:p->finished];
    [e setComputePipelineState:v->sampleBlocks];
    [e setBuffer:v->ballots offset:0 atIndex:2];
    VistaFrame current=v->frame;
    if(v->volumes)current.counts.z|=1024u;
    if(v->plants)current.counts.z|=8192u;
    [e setBytes:&current length:sizeof(current) atIndex:4];
    [e setBuffer:v->table offset:v->nearOffset atIndex:5];
    [e setBytes:v->reliefInfo.region length:16 atIndex:6];
    [e setBuffer:v->shell offset:v->layerOffset atIndex:7];
    [e setBuffer:v->volumes?v->volumes->volume:v->table offset:0 atIndex:8];
    [e setBuffer:v->plantCells?:v->ballots offset:0 atIndex:9];
    for(int i=0;i<p->draws;i++){
        Batch b=p->batches[i];
        if(b.surface==3 || !b.vertexCount || b.count<3 || b.vertexCount>UINT32_MAX/20 || b.count>UINT32_MAX)continue;
        uint32_t width=b.type==MTLIndexTypeUInt16?2:4;
        VistaSubmission job={b.offset,{(uint32_t)b.vertexCount,(uint32_t)b.count,0,b.surface},
                              {(uint32_t)(b.vertexOffset&255),(uint32_t)(b.indexOffset&255),width,0}};
        [e setBuffer:b.vertices offset:b.vertexOffset&~(NSUInteger)255 atIndex:0];
        [e setBuffer:b.indices offset:b.indexOffset&~(NSUInteger)255 atIndex:1];
        [e setBytes:&job length:sizeof(job) atIndex:3];
        [e dispatchThreads:MTLSizeMake(b.count/3,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    }
    [e setComputePipelineState:v->resolve];
    [e setBuffer:v->ballots offset:0 atIndex:0];
    [e setBuffer:v->brushes offset:0 atIndex:1];
    [e setBuffer:v->airColors offset:0 atIndex:2];
    [e setTexture:p->atlas atIndex:0];
    [e dispatchThreads:MTLSizeMake(VBrushCount,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e endEncoding];
    v->materialAtlas=p->atlas;
    v->calibratedWindow=window;
    return YES;
}
