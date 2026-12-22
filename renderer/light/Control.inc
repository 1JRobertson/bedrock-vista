// No input monitoring or network service. Only this opt-in process can
// observe its private, numeric switch. A missing switch restores stock.
#import <sys/stat.h>
#import <fcntl.h>
#import <unistd.h>
#import <time.h>
enum { BLStock, BLDay, BLEvening, BLCompare, BLSide, BLAurora, BLStorm, BLEclipse };
#if BL_VISTA
enum {BLMaxMode=BLEclipse};
#else
enum {BLMaxMode=BLStorm};
#endif
static BOOL enabled(void) {
#if BL_TEST
    return YES;
#else
    static dispatch_once_t once;
    static BOOL active;
    dispatch_once(&once,^{
        const char *value=getenv("BEDROCK_LIGHT");
        active=value && !strcmp(value,"1");
    });
    return active;
#endif
}
static int readMode(void) {
    const char *path=getenv("BEDROCK_LIGHT_CONTROL");
    if(!path||!*path)return BLDay;
    if(*path!='/')return BLStock;
    int fd=open(path,O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC);
    if(fd<0)return BLStock;
    char value=0;
    struct stat st;
    if(fstat(fd,&st)==0 && S_ISREG(st.st_mode) && st.st_uid==getuid() && (st.st_mode&077)==0 &&
       st.st_size==1 && read(fd,&value,1)!=1)value=0;
    close(fd);
    return value>='0' && value<='0'+BLMaxMode?value-'0':BLStock;
}
static int currentMode(void) {
#if BL_TEST
    if(getenv("BL_MODE"))return atoi(getenv("BL_MODE"));
#endif
    static _Thread_local uint64_t next;
    static _Thread_local int mode;
    uint64_t now=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if(now>=next){mode=readMode();next=now+100000000;}
    return mode;
}
void BLTextureUsage(MTLTextureDescriptor *d) {
    if(enabled() && (d.usage&MTLTextureUsageRenderTarget) && d.storageMode!=MTLStorageModeMemoryless &&
       (d.pixelFormat==MTLPixelFormatRGBA8Unorm || d.pixelFormat==MTLPixelFormatDepth32Float_Stencil8) &&
       d.width>=480 && d.height>=270)d.usage|=MTLTextureUsageShaderRead;
}
