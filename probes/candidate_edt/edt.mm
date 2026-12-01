#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>

static std::mutex init_mutex;
static bool initialized = false;
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> nearby, vertical, horizontal;
static thread_local std::string failure;

static const char* message(NSString* reason) {
    failure = reason ? reason.UTF8String : "Metal operation failed";
    return failure.c_str();
}

extern "C" const char* edt_init(const char* path) {
    std::lock_guard lock(init_mutex);
    if (initialized) return nullptr;
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        if (!queue) return "Metal device or command queue unavailable";
        NSError* error = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
        if (!library) return message(error.localizedDescription);
        auto pipeline = [&](NSString* name) {
            id<MTLFunction> fn = [library newFunctionWithName:name];
            return [device newComputePipelineStateWithFunction:fn error:&error];
        };
        nearby = pipeline(@"nearby");
        if (!nearby) return message(error.localizedDescription);
        vertical = pipeline(@"vertical");
        if (!vertical) return message(error.localizedDescription);
        horizontal = pipeline(@"horizontal");
        if (!horizontal) return message(error.localizedDescription);
        initialized = true;
        return nullptr;
    }
}

static const char* finish(id<MTLCommandBuffer> command) {
    [command commit];
    [command waitUntilCompleted];
    return command.status == MTLCommandBufferStatusCompleted
        ? nullptr : message(command.error.localizedDescription);
}

extern "C" const char* edt_distances(const uint8_t* mask, double* distances, int height, int width) {
    @autoreleasepool {
        // This bound keeps row indices and every finite squared cost within signed int32.
        if (height <= 0 || width <= 0 || height > 32767 || width > 32767)
            return "shape must have both dimensions in [1, 32767]";
        const size_t count = static_cast<size_t>(height) * width;
        const int shape[] = {width, height};
        uint32_t flag = 0;
        auto input = [device newBufferWithBytes:mask length:count options:MTLResourceStorageModeShared];
        auto squared = [device newBufferWithLength:count * sizeof(int32_t) options:MTLResourceStorageModeShared];
        auto fallback = [device newBufferWithBytes:&flag length:sizeof(flag) options:MTLResourceStorageModeShared];
        if (!input || !squared || !fallback) return "unable to allocate Metal buffers";
        auto command = [queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!encoder) return "unable to make Metal encoder";
        [encoder setComputePipelineState:nearby];
        [encoder setBuffer:input offset:0 atIndex:0];
        [encoder setBuffer:squared offset:0 atIndex:1];
        [encoder setBuffer:fallback offset:0 atIndex:2];
        [encoder setBytes:shape length:sizeof(shape) atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(width, height, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [encoder endEncoding];
        if (auto err = finish(command)) return err;

        if (*static_cast<const uint32_t*>(fallback.contents)) {
            auto costs = [device newBufferWithLength:count * sizeof(int32_t) options:MTLResourceStorageModePrivate];
            auto hull = [device newBufferWithLength:count * 2 * sizeof(int32_t) options:MTLResourceStorageModePrivate];
            if (!costs || !hull) return "unable to allocate distance envelope";
            command = [queue commandBuffer];
            encoder = [command computeCommandEncoder];
            if (!encoder) return "unable to make Metal encoder";
            [encoder setComputePipelineState:vertical];
            [encoder setBuffer:input offset:0 atIndex:0];
            [encoder setBuffer:costs offset:0 atIndex:1];
            [encoder setBytes:shape length:sizeof(shape) atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(width, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [encoder endEncoding];
            encoder = [command computeCommandEncoder];
            if (!encoder) return "unable to make Metal encoder";
            [encoder setComputePipelineState:horizontal];
            [encoder setBuffer:costs offset:0 atIndex:0];
            [encoder setBuffer:squared offset:0 atIndex:1];
            [encoder setBuffer:hull offset:0 atIndex:2];
            [encoder setBytes:shape length:sizeof(shape) atIndex:3];
            [encoder dispatchThreads:MTLSizeMake(height, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [encoder endEncoding];
            if (auto err = finish(command)) return err;
        }

        const auto* integers = static_cast<const int32_t*>(squared.contents);
        constexpr size_t block = 65536;
        dispatch_apply((count + block - 1) / block, DISPATCH_APPLY_AUTO, ^(size_t chunk) {
            for (size_t i = chunk * block; i < std::min(count, (chunk + 1) * block); ++i)
                distances[i] = std::sqrt(static_cast<double>(integers[i]));
        });
        return nullptr;
    }
}
