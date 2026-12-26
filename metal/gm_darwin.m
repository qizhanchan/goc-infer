#include "gm_darwin.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
#include <time.h>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLResidencySet> rset;
static id<MTLFence> fence; // command buffers run one after another: buffers are untracked

@interface GMCmd : NSObject {
@public
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
}
@end
@implementation GMCmd
@end

static size_t put(NSString* s, uint8_t* out, size_t cap) {
    const char* c = s.UTF8String ?: "unknown error";
    size_t n = strlen(c);
    if (n > cap) n = cap;
    memcpy(out, c, n);
    if (n < cap) out[n] = 0;
    return n;
}

int32_t gmInit(void) {
    if (dev) return 1;
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 0;
    queue = [dev newCommandQueueWithMaxCommandBufferCount:64];
    fence = [dev newFence];
    MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
    d.initialCapacity = 64;
    rset = [dev newResidencySetWithDescriptor:d error:nil];
    if (rset) [queue addResidencySet:rset];
    return 1;
}
int32_t  gmName(uint8_t* out, size_t cap) { return (int32_t)put(dev.name, out, cap); }
uint64_t gmWorkingSet(void) { return dev.recommendedMaxWorkingSetSize; }
uint64_t gmMaxBuffer(void) { return dev.maxBufferLength; }

uint64_t gmLibrary(const uint8_t* src, size_t len, uint8_t* err, size_t errCap) {
    @autoreleasepool {
        NSString* s = [[NSString alloc] initWithBytes:src length:len encoding:NSUTF8StringEncoding];
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion4_0;
        o.mathMode = MTLMathModeFast;
        NSError* e = nil;
        id<MTLLibrary> l = [dev newLibraryWithSource:s options:o error:&e];
        if (!l) { put(e.localizedDescription, err, errCap); return 0; }
        return (uint64_t)CFBridgingRetain(l);
    }
}

uint64_t gmPipeline(uint64_t lib, const uint8_t* name, size_t nameLen, const int32_t* consts, size_t n, uint8_t* err, size_t errCap) {
    @autoreleasepool {
        id<MTLLibrary> l = (__bridge id<MTLLibrary>)(void*)lib;
        NSString* s = [[NSString alloc] initWithBytes:name length:nameLen encoding:NSUTF8StringEncoding];
        MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
        for (size_t i = 0; i < n; i++) [v setConstantValue:&consts[i] type:MTLDataTypeInt atIndex:i];
        NSError* e = nil;
        id<MTLFunction> f = [l newFunctionWithName:s constantValues:v error:&e];
        if (!f) { put(e ? e.localizedDescription : @"no such kernel", err, errCap); return 0; }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
        if (!p) { put(e.localizedDescription, err, errCap); return 0; }
        return (uint64_t)CFBridgingRetain(p);
    }
}

static const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;

uint64_t gmBuffer(uint64_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:opts];
    if (!b) return 0;
    memset(b.contents, 0, bytes);
    return (uint64_t)CFBridgingRetain(b);
}
uint64_t gmBufferNoCopy(uint64_t addr, uint64_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void*)addr length:bytes options:opts deallocator:nil];
    return b ? (uint64_t)CFBridgingRetain(b) : 0;
}
uint64_t gmContents(uint64_t buf) { return (uint64_t)((__bridge id<MTLBuffer>)(void*)buf).contents; }
void gmRelease(uint64_t h) { if (h) CFRelease((void*)h); }
void gmResident(const uint64_t* bufs, size_t n) {
    if (!rset) return;
    for (size_t i = 0; i < n; i++) [rset addAllocation:(__bridge id<MTLBuffer>)(void*)bufs[i]];
    [rset commit];
    [rset requestResidency];
}

uint64_t gmBegin(void) {
    @autoreleasepool {
        GMCmd* c = [GMCmd new];
        c->cb = [queue commandBufferWithUnretainedReferences];
        c->enc = [c->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [c->enc waitForFence:fence];
        return (uint64_t)CFBridgingRetain(c);
    }
}
void gmDispatch(uint64_t cmd, uint64_t pipe, const uint64_t* bufs, size_t nbuf, const uint64_t* offs,
                const uint8_t* args, size_t argLen, int32_t tgmem,
                int32_t gx, int32_t gy, int32_t gz, int32_t tx) {
    __unsafe_unretained GMCmd* c = (__bridge GMCmd*)(void*)cmd;
    __unsafe_unretained id<MTLComputeCommandEncoder> e = c->enc;
    [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)(void*)pipe];
    for (size_t i = 0; i < nbuf; i++)
        [e setBuffer:(__bridge id<MTLBuffer>)(void*)bufs[i] offset:offs[i] atIndex:i];
    if (argLen) [e setBytes:args length:argLen atIndex:nbuf];
    if (tgmem) [e setThreadgroupMemoryLength:(NSUInteger)tgmem atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
}
void gmBarrier(uint64_t cmd) {
    __unsafe_unretained GMCmd* c = (__bridge GMCmd*)(void*)cmd;
    [c->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
void gmCommit(uint64_t cmd) {
    @autoreleasepool {
        GMCmd* c = (__bridge GMCmd*)(void*)cmd;
        [c->enc updateFence:fence];
        [c->enc endEncoding];
        c->enc = nil;
        [c->cb commit];
    }
}
double gmWait(uint64_t cmd, uint8_t* err, size_t errCap) {
    @autoreleasepool {
        GMCmd* c = (GMCmd*)CFBridgingRelease((void*)cmd);
        [c->cb waitUntilCompleted];
        if (c->cb.status == MTLCommandBufferStatusError) { put(c->cb.error.localizedDescription, err, errCap); return -1; }
        return c->cb.GPUEndTime - c->cb.GPUStartTime;
    }
}
double gmNow(void) {
    struct timespec t;
    clock_gettime(CLOCK_UPTIME_RAW, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

#include <fcntl.h>
void gmNoCache(int32_t fd) { fcntl(fd, F_NOCACHE, 1); }
