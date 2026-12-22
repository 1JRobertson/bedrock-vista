// Render the same obstruction with and without a submitted chunk.
// Test the actual depth map, including the native and fallback pipelines.
#define BL_TEST 0
#define BL_CAPTURE 1
#define BL_VISTA 1
#include "../renderer/light/Light.m"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "Shadow check failed at %d\n", __LINE__); exit(1); } } while (0)
enum { ShadowEdge = 256, Column = 8 * 16 + 10 };
typedef struct { _Float16 x, y, z, w; uint32_t attributes[3]; } TestVertex;
static_assert(sizeof(TestVertex) == 20, "terrain vertex stride");

static NSData* depthMap(id<MTLCommandQueue> queue, LightResources* r, LightPass* p, Params s) {
    p->command = [queue commandBuffer];
    p->finished = [queue.device newFence];
    id<MTLBlitCommandEncoder> begin = [p->command blitCommandEncoder];
    [begin updateFence:p->finished];
    [begin endEncoding];
    CHECK(geometryPass(p, r, s, SunPass));
    size_t bytes = ShadowEdge * ShadowEdge * sizeof(float);
    id<MTLBuffer> pixels = [queue.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> copy = [p->command blitCommandEncoder];
    [copy copyFromTexture:r->shadow sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
               sourceSize:MTLSizeMake(ShadowEdge,ShadowEdge,1) toBuffer:pixels destinationOffset:0
   destinationBytesPerRow:ShadowEdge*sizeof(float) destinationBytesPerImage:bytes];
    [copy endEncoding];
    [p->command commit];
    [p->command waitUntilCompleted];
    CHECK(p->command.status == MTLCommandBufferStatusCompleted);
    return [NSData dataWithBytes:pixels.contents length:bytes];
}

static unsigned hits(NSData* map) {
    const float* values = map.bytes;
    unsigned n = 0;
    for (unsigned i = 0; i < ShadowEdge * ShadowEdge; ++i) n += values[i] < 1.f;
    return n;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        LightPass* p = [LightPass new];
        LightResources* r = [LightResources new];
        VistaState* v = r->vista = [VistaState new];
        v->volumes = [VistaVolumes new];
        v->volumes->file = -1;
        v->volumes->volume = [dev newBufferWithLength:VPageBytes options:MTLResourceStorageModeShared];
        CHECK(v->volumes->volume);
        uint32_t* page = v->volumes->volume.contents;
        page[0] = 1;
        page[4 + Column] = 133 | (1 << 9);
        page[260 + Column] = VStrataFirst | (1 << 12);
        page[VStrataFirst] = 133 | (132 << 9) | (1 << 18);
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.preprocessorMacros = @{@"HZ_RAYS":@0, @"HZ_CLIENT":@1, @"HZ_MID_SPAN":@(VMidSpan)};
        NSError* error = nil;
        id<MTLLibrary> field = [dev newLibraryWithSource:@(VistaShader) options:options error:&error];
        CHECK(field);
        vistaMakeSunPipeline(v, dev, field);
        CHECK(v->sunBlocks && v->sunIndices);
        options.preprocessorMacros = @{@"BL_SAMPLES":@1, @"BL_DIAGNOSTIC":@1};
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(BLShader) options:options error:&error];
        CHECK(lib);
        r->shadowPSO = newPSO(dev, lib, @"blShadow", @"blLeaf", 0, MTLPixelFormatDepth32Float, 1);
        r->shadow = image(dev, MTLPixelFormatDepth32Float, ShadowEdge, ShadowEdge, MTLTextureUsageRenderTarget);
        MTLDepthStencilDescriptor* depth = [MTLDepthStencilDescriptor new];
        depth.depthWriteEnabled = YES;
        depth.depthCompareFunction = MTLCompareFunctionLess;
        r->depthState = [dev newDepthStencilStateWithDescriptor:depth];
        p->atlas = image(dev, MTLPixelFormatRGBA8Unorm, 1, 1, MTLTextureUsageShaderRead);
        CHECK(r->shadowPSO && r->shadow && p->atlas);
        p->cameraReady = v->anchored = v->relocalized = YES;
        v->frame.grid = (simd_int4){0,0,1,1};
        v->frame.now.eye = (V4){4,65,8,0};
        v->frame.now.ahead = (V4){1,0,0,1};
        Params s = {0};
        V3 sun = simd_normalize((V3){2,1,1});
        V3 right = simd_normalize(simd_cross((V3){0,1,0},sun));
        s.right = simd_make_float4(right / 12.f, 0.f);
        s.up = simd_make_float4(simd_cross(sun,right) / 12.f, 0.f);
        s.sun = v->frame.sun = simd_make_float4(sun, 1.f);
        // Reject whole sections only. Verify all padded corners of
        // every rejected box against the actual light projection.
        unsigned rejected = 0, retained = 0;
        for (int x = -6; x <= 6; ++x) for (int z = -6; z <= 6; ++z) {
            V3 origin = {16*x - 4, -1, 16*z - 8};
            if (!outsideSun(origin, s)) { ++retained; continue; }
            ++rejected;
            bool left = true, rightSide = true, above = true, below = true;
            for (int i = 0; i < 8; ++i) {
                V3 corner = origin + (V3){(i&1)?18:-2, (i&2)?18:-2, (i&4)?18:-2};
                float u = simd_dot(corner,s.right.xyz) + s.right.w;
                float w = simd_dot(corner,s.up.xyz) + s.up.w;
                left &= u < -1.f; rightSide &= u > 1.f;
                below &= w < -1.f; above &= w > 1.f;
            }
            CHECK(left || rightSide || above || below);
        }
        CHECK(retained && rejected);
        TestVertex vertices[8] = {0};
        for (int i = 0; i < 8; ++i) {
            vertices[i].x = 10 + (i & 1);
            vertices[i].y = 4 + ((i >> 1) & 1);
            vertices[i].z = 8 + (i >> 2);
        }
        id<MTLBuffer> vb = [dev newBufferWithBytes:vertices length:sizeof(vertices) options:MTLResourceStorageModeShared];
        p->draws = 1;
        p->batches = calloc(1, sizeof(Batch));
        p->batches[0] = (Batch){vb, v->sunIndices, 0, 8, 0, 18, MTLIndexTypeUInt16,
                                 {-4,-1,-8,1}, BLOpaque, MTLCullModeNone, MTLWindingClockwise};
        // With a live surface the local geometry takes precedence.
        page[0] = 0;
        NSData* front = depthMap(queue,r,p,s);
        CHECK(hits(front) > 100);
        page[0] = 1;
        page[VStrataFirst] += 1;
        CHECK([front isEqualToData:depthMap(queue,r,p,s)]);
        page[VStrataFirst] -= 1;
        p->draws = 0;
        v->frame.now.ahead.x = -1;
        NSData* back = depthMap(queue,r,p,s);
        CHECK([front isEqualToData:back]);
        page[0] = 2;
        CHECK(!hits(depthMap(queue,r,p,s)));
        page[0] = 1;
        page[VStrataFirst] = 133 | (132 << 9) | (6 << 18);
        CHECK(!hits(depthMap(queue,r,p,s)));
        page[VStrataFirst] = 133 | (132 << 9) | (5 << 18);
        CHECK([front isEqualToData:depthMap(queue,r,p,s)]);
        v->relocalized = NO;
        CHECK(!hits(depthMap(queue,r,p,s)));
        printf("Matched all %u shadow texels across the turn. Live edits, leaves, water, stale pages and lost tracking passed.\n", hits(front));
    }
    return 0;
}
