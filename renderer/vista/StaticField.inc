// The surveyed layer depends on the observer and the calibrated palette.
// It is one unlit pair of integer materials and D32 depths, private to
// this command queue and resolution. Live geometry, indirect transport,
// water and weather still execute on every frame, even on an exact hit.
static BOOL vistaSameField(VistaState* v,LightPass* p,VistaFrame frame){
    // Above the last terrain draw the projection uses only the saved
    // material means. Never share it with an atlas-backed frame, even
    // if the eye has not moved. Page uploads invalidate both paths.
    if(!v->fieldReady||!v->map.columns||v->explore||!v->automatic||v->perDraw||
       !v->shell||v->fieldShell!=v->shell||!p->atlas||v->fieldAirborne!=p->gliding||
       (p->gliding?(p->draws||p->atlas!=v->zero||!v->airColors):v->materialAtlas!=p->atlas)||
       v->sequence%67==0||v->fieldGeneration!=v->generation||v->fieldRevision!=v->updated||
       v->lastFrame-v->fieldTime>=(p->gliding?200000000ull:50000000ull)||v->fieldSequence+1!=v->sequence)return NO;
    VistaFrame old=v->fieldFrame;
    frame.now.eye.w=old.now.eye.w;
    frame.now.up.w=old.now.up.w;
    return !memcmp(&old.now,&frame.now,sizeof(frame.now))&&
           !memcmp(&old.sample,&frame.sample,sizeof(frame.sample))&&
           !memcmp(&old.grid,&frame.grid,sizeof(frame.grid))&&
           !memcmp(&old.detail,&frame.detail,sizeof(frame.detail))&&
           old.options.x==frame.options.x&&old.options.y==frame.options.y&&
           old.counts.z==frame.counts.z&&old.counts.w==frame.counts.w;
}
static void vistaRememberField(VistaState* v,LightPass* p,VistaFrame frame){
    v->fieldReady=v->map.columns&&!v->explore&&v->automatic&&v->shell;
    if(!v->fieldReady)return;
    v->fieldAirborne=p->gliding;
    v->fieldTime=v->lastFrame;
    v->fieldFrame=frame;
    v->fieldGeneration=v->generation;v->fieldRevision=v->updated;
    v->fieldSequence=v->sequence;
    v->fieldShell=v->shell;
}
static id<MTLTexture> vistaFieldCopy(id<MTLTexture> source,id<MTLBlitCommandEncoder> blit){
    id<MTLTexture> copy=image(source.device,source.pixelFormat,source.width,source.height,MTLTextureUsageShaderRead);
    if(copy)[blit copyFromTexture:source toTexture:copy];
    return copy;
}
static void vistaFieldAudit(VistaState* v,LightPass* p,id<MTLTexture> code,id<MTLTexture> z){
    id<MTLBuffer> bins=[p->color.device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    if(!bins)return;
    memset(bins.contents,0,bins.length);
    id<MTLComputeCommandEncoder> audit=[p->command computeCommandEncoder];
    if(!audit)return;
    [audit setComputePipelineState:v->checkField];
    [audit setTexture:code atIndex:0];[audit setTexture:z atIndex:1];
    [audit setTexture:v->code atIndex:2];[audit setTexture:v->depth atIndex:3];
    [audit setBuffer:bins offset:0 atIndex:0];
    [audit dispatchThreads:MTLSizeMake(code.width,code.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [audit endEncoding];
    v->fieldAudit=bins;
}
