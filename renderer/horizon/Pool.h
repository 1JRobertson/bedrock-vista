#pragma once
#import <Metal/Metal.h>
#import <simd/simd.h>

// Each renderer owns its volume and submits producers and consumers
// on one ordered queue. No scene or readback data live in this object.
@interface BLWaterLight : NSObject {
@public
    id<MTLTexture> volume,slopes;
    id<MTLBuffer> counts;
    id<MTLComputePipelineState> light,resolve;
}
+ (instancetype)make:(id<MTLLibrary>)library;
- (BOOL)update:(id<MTLCommandBuffer>)cmd sun:(simd_float4)sun weather:(simd_float4)weather;
@end

@implementation BLWaterLight
+ (instancetype)make:(id<MTLLibrary>)library {
    id<MTLDevice> d=library.device;
    BLWaterLight* o=[BLWaterLight new];
    id<MTLFunction> a=[library newFunctionWithName:@"poolLight"];
    id<MTLFunction> b=[library newFunctionWithName:@"poolResolve"];
    if(!a||!b)return nil;
    NSError* e=nil;
    o->light=[d newComputePipelineStateWithFunction:a error:&e];
    o->resolve=[d newComputePipelineStateWithFunction:b error:&e];
    if(!o->light||!o->resolve)return nil;
    MTLTextureDescriptor* desc=[MTLTextureDescriptor new];
    desc.textureType=MTLTextureType3D;
    desc.pixelFormat=MTLPixelFormatR16Float;
    desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
    desc.storageMode=MTLStorageModePrivate;
    desc.width=128;desc.height=128;desc.depth=8;
    o->volume=[d newTextureWithDescriptor:desc];
    desc.textureType=MTLTextureType2D;
    desc.pixelFormat=MTLPixelFormatRG16Float;
    desc.width=256;desc.height=256;desc.depth=1;
    o->slopes=[d newTextureWithDescriptor:desc];
    o->counts=[d newBufferWithLength:128*128*8*4 options:MTLResourceStorageModePrivate];
    return o->volume&&o->counts&&o->slopes?o:nil;
}
- (BOOL)update:(id<MTLCommandBuffer>)cmd sun:(simd_float4)sun weather:(simd_float4)weather {
    simd_float4 state[]={sun,weather};
    id<MTLBlitCommandEncoder> start=[cmd blitCommandEncoder];
    if(!start)return NO;
    [start fillBuffer:counts range:NSMakeRange(0,counts.length) value:0];
    [start endEncoding];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    if(!enc)return NO;
    enc.label=@"Light through the waves";
    [enc setComputePipelineState:light];
    [enc setTexture:slopes atIndex:0];
    [enc setBuffer:counts offset:0 atIndex:0];
    [enc setBytes:state length:sizeof(state) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(256,256,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
    if(sun.y<=.015f||sun.w<=0.f){[enc endEncoding];return YES;}
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:resolve];
    [enc setTexture:volume atIndex:0];
    [enc dispatchThreads:MTLSizeMake(128,128,8) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
    [enc endEncoding];
    return YES;
}
@end
