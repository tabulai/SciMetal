#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;

extern "C" int voigt_init(const char *path) { @autoreleasepool {
    static std::mutex init_mutex;
    std::lock_guard<std::mutex> guard(init_mutex);
    if (queue && pipeline) return 0;
    device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    NSError *error = nil;
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
    id<MTLFunction> fn = [library newFunctionWithName:@"voigt"];
    if (fn) pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
    if (queue && pipeline) return 0;
    fprintf(stderr,"voigt initialization failed: %s\n",error ? error.localizedDescription.UTF8String : "Metal device/queue/kernel unavailable");
    return -1;
}}

// Return 1 when an element requires a SciPy fallback, -1 on runtime failure.
extern "C" int voigt_run(const float *x, const float *s, const float *g, float *out,
                         uint32_t count, uint32_t array_mask) { @autoreleasepool {
    if (!count) return 0;
    const NSUInteger bytes = size_t(count)*sizeof(float);
    if (bytes > device.maxBufferLength) return 1;
    const float *host_inputs[] = {x,s,g};
    id<MTLBuffer> inputs[3];
    for (unsigned i=0; i<3; ++i) {
        inputs[i] = [device newBufferWithBytes:host_inputs[i]
                           length:((array_mask & (1u<<i)) ? bytes : sizeof(float))
                          options:MTLResourceStorageModeShared];
        if (!inputs[i]) return -1;
    }
    id<MTLBuffer> result = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    uint32_t zero = 0;
    id<MTLBuffer> flag = [device newBufferWithBytes:&zero length:sizeof(zero) options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
    if (!result || !flag || !enc) return -1;
    [enc setComputePipelineState:pipeline];
    for (unsigned i=0; i<3; ++i) [enc setBuffer:inputs[i] offset:0 atIndex:i];
    [enc setBuffer:result offset:0 atIndex:3];
    [enc setBytes:&array_mask length:sizeof(array_mask) atIndex:4];
    [enc setBuffer:flag offset:0 atIndex:5];
    NSUInteger threads = std::min<NSUInteger>(256,pipeline.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    [enc endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr,"voigt dispatch failed: %s\n",command.error.localizedDescription.UTF8String);
        return -1;
    }
    if (*static_cast<const uint32_t *>(flag.contents)) return 1;
    std::memcpy(out,result.contents,bytes);
    return 0;
}}
