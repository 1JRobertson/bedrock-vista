// Exercise the same argument-buffer path as the in-game renderer.
// Include mixed index widths, unaligned starts within bindings, incomplete
// groups, all three surfaces and a shuffled optical/geometry destination.
#define BL_TEST 0
#define BL_CAPTURE 1
#define BL_VISTA 1
#include "../renderer/light/Light.m"
#define CHECK(x) do{if(!(x)){fprintf(stderr,"Grouped test failed at %d\n",__LINE__);exit(1);}}while(0)
typedef struct {_Float16 x,y,z,w;uint32_t tint;uint16_t u,v;uint8_t pad[2],light,tag;} Vertex;
static_assert(sizeof(Vertex)==20,"fixture stride");
enum {Draws=193,Stride=4096};

static void run(id<MTLCommandQueue> queue,VistaState* v,LightPass* p,const unsigned* offsets,
                unsigned total,BOOL preserve){
    id<MTLDevice> dev=queue.device;
    NSUInteger n=((total*16+767)/768)*768,lamps=(total/3+255)&~(NSUInteger)255;
    id<MTLBuffer> pair[2];
    for(int i=0;i<2;i++){
        pair[i]=[dev newBufferWithLength:n*2+lamps+n/3 options:MTLResourceStorageModeShared];
        CHECK(pair[i]);memset(pair[i].contents,0,pair[i].length);
    }
    p->command=queue.commandBuffer;
    id<MTLComputeCommandEncoder> e=p->command.computeCommandEncoder;
    for(int i=0;i<2;i++){
        [e setBuffer:pair[i] offset:0 atIndex:2];
        [e setBuffer:pair[i] offset:2*n atIndex:4];
        [e setBuffer:pair[i] offset:n atIndex:5];
        [e setBuffer:pair[i] offset:2*n+lamps atIndex:6];
        [e setTexture:p->atlas atIndex:0];
        if(i==1){
            CHECK(!vistaBatches(v,p,e,offsets,total-3,preserve,YES,YES,NO));
            CHECK(vistaBatches(v,p,e,offsets,total,preserve,YES,YES,NO));
            continue;
        }
        [e setComputePipelineState:v->gather];
        unsigned start=0;
        for(unsigned d=0;d<Draws;d++){
            Batch b=p->batches[d];
            VistaSubmission job=vistaPacket(b,start,offsets,d,preserve,YES,YES);
            [e setBytes:&job length:sizeof(job) atIndex:3];
            [e setBuffer:b.vertices offset:b.vertexOffset&~(NSUInteger)255 atIndex:0];
            [e setBuffer:b.indices offset:b.indexOffset&~(NSUInteger)255 atIndex:1];
            [e dispatchThreads:MTLSizeMake(b.count/3,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            start+=(unsigned)b.count;
        }
        CHECK(vistaBatches(v,p,e,offsets,total,preserve,YES,YES,YES));
    }
    [e endEncoding];[p->command commit];[p->command waitUntilCompleted];
    CHECK(p->command.status==MTLCommandBufferStatusCompleted);
    CHECK(!memcmp(pair[0].contents,pair[1].contents,pair[0].length));
    const uint32_t* bins=v->batchAudit.contents;
    CHECK(bins[0]==total/3&&bins[1]==0);
    // One bit in a single synthetic UV, one bit in another triangle's
    // pigment. The negative control must detect exactly those two.
    uint8_t* data=pair[1].contents;
    data[2*n+lamps]^=1u;
    data[(preserve?n:0)+3*16+12]^=1u;
    p->command=queue.commandBuffer;
    e=p->command.computeCommandEncoder;
    [e setBuffer:pair[1] offset:0 atIndex:2];
    [e setBuffer:pair[1] offset:2*n atIndex:4];
    [e setBuffer:pair[1] offset:n atIndex:5];
    [e setBuffer:pair[1] offset:2*n+lamps atIndex:6];
    [e setTexture:p->atlas atIndex:0];
    CHECK(vistaBatches(v,p,e,offsets,total,preserve,YES,YES,YES));
    [e endEncoding];[p->command commit];[p->command waitUntilCompleted];
    CHECK(p->command.status==MTLCommandBufferStatusCompleted);
    bins=v->batchAudit.contents;
    CHECK(bins[0]==total/3&&bins[1]==2);
    printf("Grouped %s %d draws, %u triangles, %lu bytes exact, detected two single-bit errors\n",
        preserve?"dual":"direct",Draws,total/3,(unsigned long)pair[0].length);
}
int main(void){
    @autoreleasepool{
        id<MTLDevice> idDevice=MTLCreateSystemDefaultDevice();
        CHECK(idDevice);
        if(idDevice.argumentBuffersSupport!=MTLArgumentBuffersTier2){puts("Serial device");return 0;}
        MTLCompileOptions* opt=[MTLCompileOptions new];
        opt.preprocessorMacros=@{@"HZ_RAYS":@0,@"HZ_CLIENT":@1,@"HZ_MID_SPAN":@(VMidSpan)};
        NSError* error=nil;
        id<MTLLibrary> lib=[idDevice newLibraryWithSource:[NSString stringWithUTF8String:VistaShader] options:opt error:&error];
        if(!lib)fprintf(stderr,"%.850s\n",error.localizedDescription.UTF8String);
        CHECK(lib);
        VistaState* v=[VistaState new];
        v->batches=vistaKernel(idDevice,lib,@"vistaBatches");v->gather=vistaKernel(idDevice,lib,@"vistaTriangles");
        CHECK(v->batches&&v->gather);
        LightPass* p=[LightPass new];
        p->draws=Draws;p->batches=calloc(Draws,sizeof(Batch));
        CHECK(p->batches);
        MTLTextureDescriptor* d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                  width:16 height:16 mipmapped:NO];
        d.storageMode=MTLStorageModeShared;d.usage=MTLTextureUsageShaderRead;
        p->color=p->atlas=[idDevice newTextureWithDescriptor:d];
        uint32_t colors[256];
        for(int i=0;i<256;i++)colors[i]=0xff000000u|((i*775533u)&0xffffffu);
        [p->atlas replaceRegion:MTLRegionMake2D(0,0,16,16) mipmapLevel:0 withBytes:colors bytesPerRow:64];
        id<MTLBuffer> vb=[idDevice newBufferWithLength:Stride*Draws options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib=[idDevice newBufferWithLength:Stride*Draws options:MTLResourceStorageModeShared];
        CHECK(vb&&ib&&p->atlas);
        p->held=[NSMutableArray arrayWithObjects:vb,ib,nil];
        unsigned total=0,offsets[Draws];
        const unsigned tris[]={1,63,64,65,23,129,173};
        for(unsigned i=0;i<Draws;i++){
            unsigned w=i%2?4:2,k=3*tris[i%7],base=i*Stride;
            Batch b={.vertices=vb,.indices=ib,.vertexOffset=base+4*(i%64),.vertexCount=47,
                     .indexOffset=base+w*(i%61),.count=k,.type=w==4?MTLIndexTypeUInt32:MTLIndexTypeUInt16,
                     .offset={(float)i,-13.f,21.f,0},.surface=i%3+1};
            p->batches[i]=b;total+=k;
            Vertex* vertices=(Vertex*)((uint8_t*)vb.contents+b.vertexOffset);
            uint8_t* indices=(uint8_t*)ib.contents+b.indexOffset;
            for(unsigned j=0;j<b.vertexCount;j++)vertices[j]=(Vertex){.x=j%13,.y=j%4,.z=j%11,.tint=0xfffea236u,
                                         .u=(i*123+j*111)%32768,.v=j*538,.light=(i+j)%256};
            for(unsigned j=0;j<k;j++){
                uint32_t idx=(i+j)%47;memcpy(indices+w*j,&idx,w);
            }
        }
        unsigned base=total;
        for(int i=0;i<Draws;i++)offsets[i]=(base-=(unsigned)p->batches[i].count);
        id<MTLCommandQueue> queue=[idDevice newCommandQueue];
        run(queue,v,p,offsets,total,YES);run(queue,v,p,offsets,total,NO);
    }
    return 0;
}
