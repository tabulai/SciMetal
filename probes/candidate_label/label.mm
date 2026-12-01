#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>

using Pipeline = id<MTLComputePipelineState>;
using Buffer = id<MTLBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static Pipeline tiles, stitch, rank_roots, scan_counts, write_labels;
static thread_local std::string last_error;
static std::mutex initialization;
static bool ready = false;

static int error(NSString *message) {
    last_error = message.UTF8String ?: "unknown Metal error";
    return -1;
}

extern "C" const char *label_error() { return last_error.c_str(); }

extern "C" int label_init(const char *path) {
    std::lock_guard lock(initialization);
    if (ready) return 0;
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        if (!queue) return error(@"Metal device or command queue unavailable");
        NSError *err = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
        if (!lib) return error(err.localizedDescription);
        for (auto [name, target] : {
                 std::pair{@"label_tiles", &tiles}, std::pair{@"stitch_tiles", &stitch},
                 std::pair{@"rank_roots", &rank_roots}, std::pair{@"scan_counts", &scan_counts},
                 std::pair{@"write_labels", &write_labels}}) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) return error(name);
            *target = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!*target) return error(err.localizedDescription);
            if ((*target).maxTotalThreadsPerThreadgroup < 256)
                return error(@"probe requires 256 threads per group");
        }
        ready = true;
        return 0;
    }
}

static Buffer buffer(size_t bytes, bool shared = false) {
    return [device newBufferWithLength:bytes options:shared ? MTLResourceStorageModeShared
                                                            : MTLResourceStorageModePrivate];
}

static Encoder encode(id<MTLCommandBuffer> command, Pipeline pipeline, NSArray *buffers) {
    Encoder enc = [command computeCommandEncoder];
    if (!enc) return nil;
    [enc setComputePipelineState:pipeline];
    for (NSUInteger i = 0; i < buffers.count; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    return enc;
}

static bool scan(id<MTLCommandBuffer> command, Buffer counts, Buffer sums, uint32_t n,
                 uint32_t span, uint32_t chunks) {
    Encoder enc = encode(command, scan_counts, @[counts, sums]);
    if (!enc) return false;
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc setBytes:&span length:sizeof(span) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(chunks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min(chunks, 256u), 1, 1)];
    [enc endEncoding];
    return true;
}

extern "C" int label_run(const uint8_t *mask, uint32_t height, uint32_t width,
                         int32_t *output, uint32_t *num_features) {
    @autoreleasepool {
        uint64_t size = uint64_t(height)*width;
        if (!size) { *num_features = 0; return 0; }
        if (size > INT32_MAX) return error(@"image exceeds int32 probe limit");
        if (size*sizeof(int32_t) > device.maxBufferLength)
            return error(@"label array exceeds maximum Metal buffer length");
        uint32_t n = uint32_t(size);
        uint32_t blocks = (n+255)/256, chunks = (blocks+255)/256;
        uint32_t shape[] = {width, height};
        Buffer input = [device newBufferWithBytes:mask length:n options:MTLResourceStorageModeShared];
        Buffer parents = buffer(size*4), ranks = buffer(size*4), output_buf = buffer(size*4, true);
        Buffer counts = buffer(blocks*4), sums = buffer(chunks*4), total = buffer(4, true);
        if (!input || !parents || !ranks || !output_buf || !counts || !sums || !total)
            return error(@"Metal buffer allocation failed");
        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) return error(@"could not obtain a command buffer");
        for (Pipeline pipeline : @[tiles, stitch]) {
            Encoder enc = encode(command, pipeline, @[input, parents]);
            if (!enc) return error(@"could not encode tile labeling");
            [enc setBytes:shape length:sizeof(shape) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((width+15)/16, (height+15)/16, 1)
                 threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
        Encoder rank = encode(command, rank_roots, @[parents, ranks, counts]);
        if (!rank) return error(@"could not encode root ranking");
        [rank setBytes:&n length:sizeof(n) atIndex:3];
        [rank dispatchThreadgroups:MTLSizeMake(blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [rank endEncoding];
        if (!scan(command, counts, sums, blocks, 256, chunks) ||
            !scan(command, sums, total, chunks, chunks, 1))
            return error(@"could not encode count prefix sum");
        Encoder write = encode(command, write_labels, @[parents, ranks, counts, sums, output_buf]);
        if (!write) return error(@"could not encode label output");
        [write dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [write endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            return error(command.error.localizedDescription);
        std::memcpy(output, output_buf.contents, size*sizeof(int32_t));
        std::memcpy(num_features, total.contents, sizeof(*num_features));
        return 0;
    }
}
