#pragma once
#ifndef BL_CAPTURE
#define BL_CAPTURE 0
#endif
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
void BLRegister(id<MTLRenderPipelineState>, MTLRenderPipelineDescriptor *);
void BLBegin(id<MTLCommandBuffer>, MTLRenderPassDescriptor *,id<MTLRenderCommandEncoder>);
void BLResident(id<MTLRenderCommandEncoder>,id<MTLResource>);
void BLBinding(id<MTLRenderCommandEncoder>,unsigned,id<MTLBuffer>,NSUInteger);
void BLRaster(id<MTLRenderCommandEncoder>,MTLCullMode,MTLWinding);
void BLState(id<MTLRenderCommandEncoder>,id<MTLRenderPipelineState>);
void BLIndexed(id<MTLRenderCommandEncoder>,MTLPrimitiveType,NSUInteger,MTLIndexType,id<MTLBuffer>,NSUInteger,NSUInteger,NSInteger,NSUInteger);
void BLEnd(id<MTLCommandEncoder>);
void BLTextureUsage(MTLTextureDescriptor *);
BOOL BLSignal(id<MTLRenderCommandEncoder>,id<MTLFence>,MTLRenderStages);
