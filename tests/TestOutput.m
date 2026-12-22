#import "Output.m"
#define VERIFY(x) do{ if(!(x)){fprintf(stderr,"Output failed at %d\n",__LINE__);return 1;} }while(0)

// No window or swap chain is required for this test. Exercise odd input
// dimensions, both supported formats, content all the way into every
// corner, repeated use and a disabled control under Metal validation.
static int trial(id<MTLDevice> dev,MTLPixelFormat format,NSUInteger w,NSUInteger h){
    BLPresentation *p=makePresentation(dev,format,w,h);
    VERIFY(p&&p->input.width==w&&p->input.height==h);
    MTLTextureDescriptor *d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                       width:OutputWidth height:OutputHeight mipmapped:NO];
    d.storageMode=MTLStorageModePrivate;d.usage=MTLTextureUsageRenderTarget;
    id<MTLTexture> dst=[dev newTextureWithDescriptor:d];
    id<MTLCommandQueue> queue=[dev newCommandQueue];
    id<MTLBuffer> data=[dev newBufferWithLength:4*OutputWidth*OutputHeight options:MTLResourceStorageModeShared];
    VERIFY(dst&&data&&queue);
    for(unsigned pass=0;pass<=1;pass++){
        id<MTLCommandBuffer> command=queue.commandBuffer;
        MTLRenderPassDescriptor *rp=[MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture=p->input;
        rp.colorAttachments[0].loadAction=MTLLoadActionClear;
        rp.colorAttachments[0].storeAction=MTLStoreActionStore;
        rp.colorAttachments[0].clearColor=MTLClearColorMake(.125,.25+pass*.5,.875,1.);
        id<MTLRenderCommandEncoder> enc=[command renderCommandEncoderWithDescriptor:rp];
        VERIFY(enc);[enc endEncoding];
        BOOL material=YES;
        VERIFY(!encodeOutput(command,p,p->input,NULL)&&encodeOutput(command,p,dst,&material)&&!material);
        id<MTLBlitCommandEncoder> b=[command blitCommandEncoder];
        [b copyFromTexture:dst sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
               sourceSize:MTLSizeMake(OutputWidth,OutputHeight,1) toBuffer:data destinationOffset:0
               destinationBytesPerRow:4*OutputWidth destinationBytesPerImage:data.length];
        [b endEncoding];[command commit];[command waitUntilCompleted];
        VERIFY(command.status==MTLCommandBufferStatusCompleted);
        uint8_t *pixels=data.contents;
        int red=format==MTLPixelFormatRGBA8Unorm?0:2;
        for(unsigned i=0;i<OutputWidth*OutputHeight;i++){
            VERIFY(abs((int)pixels[4*i+red]-32)<=4&&abs((int)pixels[4*i+1]-(pass?191:64))<=4&&
                   abs((int)pixels[4*i+2-red]-223)<=4);
        }
    }
    printf("%lu x %lu to 2560 x 1440, %lu format, both complete frames passed\n",
           (unsigned long)w,(unsigned long)h,(unsigned long)format);
    return 0;
}

int main(void){
    @autoreleasepool{
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        VERIFY(dev);
        VERIFY(!makePresentation(dev,MTLPixelFormatBGRA8Unorm,2560,1440));
        VERIFY(!makePresentation(dev,MTLPixelFormatRGBA8Unorm,1024,1024));
        VERIFY(!makePresentation(dev,MTLPixelFormatDepth32Float,1686,951));
        VERIFY(!trial(dev,MTLPixelFormatBGRA8Unorm,1686,951));
        VERIFY(!trial(dev,MTLPixelFormatRGBA8Unorm,1280,720));
        setenv("BEDROCK_VISTA_OUTPUT","1440",1);
        for(int test=0;test<4;test++){
            CAMetalLayer* canvas=[CAMetalLayer layer];
            canvas.device=dev;canvas.displaySyncEnabled=test!=2;
            canvas.drawableSize=test==3?CGSizeMake(400,900):CGSizeMake(1280,720);
            if(test==1||test==3)setenv("BEDROCK_VISTA_UNCAPPED","1",1);
            else unsetenv("BEDROCK_VISTA_UNCAPPED");
            BLConfigureOutput(canvas);
            VERIFY(canvas.displaySyncEnabled==(test==0||test==3));
            VERIFY(canvas.drawableSize.width==(test==3?400:OutputWidth));
        }
        puts("Layer preserved capped, disabled and incompatible controls, explicit uncapped request honored");
        return 0;
    }
}
