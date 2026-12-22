static void saveImage(id<MTLBuffer> data,NSUInteger w,NSUInteger h,NSUInteger row,NSString *filename,BOOL movie) {
    CGColorSpaceRef space=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef bytes=CGDataProviderCreateWithData(NULL,data.contents,row*h,NULL);
    CGImageRef img=CGImageCreate(w,h,8,32,row,space,(CGBitmapInfo)kCGImageAlphaNoneSkipLast,bytes,NULL,false,kCGRenderingIntentDefault);
    NSMutableData *dest=[NSMutableData data];
    CFStringRef type=movie?CFSTR("public.jpeg"):CFSTR("public.png");
    CGImageDestinationRef dst=CGImageDestinationCreateWithData((__bridge CFMutableDataRef)dest,type,1,NULL);
    NSDictionary *quality=movie?@{(__bridge NSString*)kCGImageDestinationLossyCompressionQuality:@(.95)}:nil;
    if(img && dst)CGImageDestinationAddImage(dst,img,(__bridge CFDictionaryRef)quality);
    BOOL ok=img && dst && CGImageDestinationFinalize(dst);
    if(dst)CFRelease(dst);
    CGImageRelease(img);CGColorSpaceRelease(space);CGDataProviderRelease(bytes);
    if(!ok||![dest writeToFile:filename options:NSDataWritingWithoutOverwriting error:nil]){
#if BL_TEST
        abort();
#else
        fprintf(stderr,"[Light] Proof write failed\n");
#endif
    }
}
#if BL_TEST
static void savePNG(id<MTLBuffer> data,NSUInteger w,NSUInteger h,NSUInteger row,NSString *filename) {
    saveImage(data,w,h,row,filename,NO);
}
#endif
