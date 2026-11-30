// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ggml-metal-exact-upper.h"
#include "exact-upper-source.h"

#include <cmath>
#include <cstring>
#include <new>

namespace {

constexpr unsigned rows = SSD_EXACT_UPPER_ROWS;
constexpr unsigned features = SSD_EXACT_UPPER_FEATURES;
constexpr unsigned capacity = SSD_EXACT_UPPER_MAX_COLUMNS;
constexpr unsigned planes = 5;
constexpr size_t weight_bytes = rows * features * sizeof(uint16_t);
constexpr size_t input_bytes = capacity * features * sizeof(uint16_t);
constexpr size_t result_bytes = rows * capacity * sizeof(uint32_t);
constexpr size_t page = 16384;
constexpr size_t padded(size_t bytes) {
    return (bytes + page - 1) & ~(page - 1);
}
static_assert(2 * padded(weight_bytes) + padded(input_bytes) + 2 * padded(result_bytes) +
              padded(planes * weight_bytes) + padded(planes * input_bytes) +
              padded(2 * sizeof(uint32_t) * rows) + padded(2 * sizeof(uint32_t) * capacity) <=
              GGML_METAL_EXACT_UPPER_WORKSPACE);

struct geometry {
    unsigned rows, columns;
};

struct upper_context {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> weight_spans, input_spans, weight_digits, input_digits;
    id<MTLComputePipelineState> integer_projection, matrix_projection;
    id<MTLBuffer> weight[2], results[2], input, w_span, x_span, w_digits, x_digits;
    id<MTLCommandBuffer> pending;
};

id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSString * name) {
    id<MTLFunction> function = [lib newFunctionWithName:name];
    if (!function) {
        return nil;
    }
    NSError * error = nil;
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function error:&error];
    if (!state) {
        NSLog(@"InferSSD exact upper: %@", error.localizedDescription);
    }
    return state;
}

void encode_spans(id<MTLCommandBuffer> command, id<MTLComputePipelineState> pipeline,
        id<MTLBuffer> words, id<MTLBuffer> spans, const geometry & shape, unsigned count) {
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:words offset:0 atIndex:0];
    [encoder setBuffer:spans offset:0 atIndex:1];
    [encoder setBytes:&shape length:sizeof(shape) atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
    [encoder endEncoding];
}

void encode_digits(id<MTLCommandBuffer> command, id<MTLComputePipelineState> pipeline,
        id<MTLBuffer> words, id<MTLBuffer> spans, id<MTLBuffer> digits, const geometry & shape,
        unsigned width, unsigned height) {
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:words offset:0 atIndex:0];
    [encoder setBuffer:spans offset:0 atIndex:1];
    [encoder setBuffer:digits offset:0 atIndex:2];
    [encoder setBytes:&shape length:sizeof(shape) atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(width, height, 1)
        threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
    [encoder endEncoding];
}

} // namespace

void * ggml_metal_exact_upper_create(ggml_metal_device_t native) {
    @autoreleasepool {
        if (!native || !ggml_metal_device_get_props(native)->has_unified_memory) {
            return nullptr;
        }
        id<MTLDevice> device = (__bridge id<MTLDevice>)ggml_metal_device_get_obj(native);
        if (![device supportsFamily:MTLGPUFamilyApple7]) {
            return nullptr;
        }
        MTLCompileOptions * options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion2_4;
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
        }
        NSError * error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(exact_upper_source) options:options error:&error];
        if (!lib) {
            NSLog(@"InferSSD exact upper: %@", error.localizedDescription);
            return nullptr;
        }
        auto * context = new (std::nothrow) upper_context{};
        if (!context) {
            return nullptr;
        }
        context->queue = (__bridge id<MTLCommandQueue>)ggml_metal_device_get_queue(native);
        context->weight_spans = pipeline(device, lib, @"exact_weight_spans");
        context->input_spans = pipeline(device, lib, @"exact_input_spans");
        context->weight_digits = pipeline(device, lib, @"exact_weight_digits");
        context->input_digits = pipeline(device, lib, @"exact_input_digits");
        context->integer_projection = pipeline(device, lib, @"exact_grid_upper");
        context->matrix_projection = pipeline(device, lib, @"exact_grid_upper_matrix");
        context->input = [device newBufferWithLength:input_bytes options:MTLResourceStorageModeShared];
        context->w_span = [device newBufferWithLength:2 * sizeof(uint32_t) * rows options:MTLResourceStorageModePrivate];
        context->x_span = [device newBufferWithLength:2 * sizeof(uint32_t) * capacity options:MTLResourceStorageModePrivate];
        context->w_digits = [device newBufferWithLength:planes * weight_bytes options:MTLResourceStorageModePrivate];
        context->x_digits = [device newBufferWithLength:planes * input_bytes options:MTLResourceStorageModePrivate];
        for (unsigned role = 0; role < 2; ++role) {
            context->weight[role] = [device newBufferWithLength:weight_bytes options:MTLResourceStorageModeShared];
            context->results[role] = [device newBufferWithLength:result_bytes options:MTLResourceStorageModeShared];
        }
        if (!context->queue || !context->weight_spans || !context->input_spans || !context->weight_digits ||
                !context->input_digits || !context->integer_projection ||
                context->matrix_projection.threadExecutionWidth != 32 ||
                !context->input || !context->w_span || !context->x_span || !context->w_digits || !context->x_digits ||
                !context->weight[0] || !context->weight[1] || !context->results[0] || !context->results[1]) {
            delete context;
            return nullptr;
        }
        return context;
    }
}

void ggml_metal_exact_upper_destroy(void * ptr) {
    auto * context = static_cast<upper_context *>(ptr);
    if (context) {
        [context->pending waitUntilCompleted];
        delete context;
    }
}

void * ggml_metal_exact_upper_input(void * ptr) {
    auto & context = *static_cast<upper_context *>(ptr);
    return context.pending ? nullptr : context.input.contents;
}

bool ggml_metal_exact_upper_submit(void * ptr, const void * up, const void * gate, unsigned columns,
                                  ssd_exact_upper_kernel kernel) {
    auto & context = *static_cast<upper_context *>(ptr);
    if (context.pending || !up || !gate || columns < 2 || columns > capacity ||
            (kernel != SSD_EXACT_UPPER_INTEGER && kernel != SSD_EXACT_UPPER_MATRIX)) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> command = [context.queue commandBuffer];
        if (!command) {
            return false;
        }
        std::memcpy(context.weight[0].contents, up, weight_bytes);
        std::memcpy(context.weight[1].contents, gate, weight_bytes);
        const geometry shape{rows, columns};
        const unsigned padded_columns = (columns + 7) & ~7u;
        const bool matrix = kernel == SSD_EXACT_UPPER_MATRIX;
        id<MTLComputePipelineState> projection = matrix ? context.matrix_projection : context.integer_projection;
        encode_spans(command, context.input_spans, context.input, context.x_span, shape, columns);
        if (matrix) {
            encode_digits(command, context.input_digits, context.input, context.x_span, context.x_digits, shape,
                features, padded_columns);
        }
        for (unsigned role = 0; role < 2; ++role) {
            encode_spans(command, context.weight_spans, context.weight[role], context.w_span, shape, rows);
            if (matrix) {
                encode_digits(command, context.weight_digits, context.weight[role], context.w_span, context.w_digits,
                    shape, rows, features);
            }
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            [encoder setComputePipelineState:projection];
            [encoder setBuffer:(matrix ? context.w_digits : context.weight[role]) offset:0 atIndex:0];
            [encoder setBuffer:(matrix ? context.x_digits : context.input) offset:0 atIndex:1];
            [encoder setBuffer:context.w_span offset:0 atIndex:2];
            [encoder setBuffer:context.x_span offset:0 atIndex:3];
            [encoder setBuffer:context.results[role] offset:0 atIndex:4];
            [encoder setBytes:&shape length:sizeof(shape) atIndex:5];
            if (matrix) {
                [encoder dispatchThreadgroups:MTLSizeMake(rows / 8, padded_columns / 8, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [encoder dispatchThreads:MTLSizeMake(rows, columns, 1)
                    threadsPerThreadgroup:MTLSizeMake(projection.threadExecutionWidth, 1, 1)];
            }
            [encoder endEncoding];
        }
        context.pending = command;
        [command commit];
        return true;
    }
}

bool ggml_metal_exact_upper_collect(void * ptr, ssd_exact_upper_result * result) {
    auto & context = *static_cast<upper_context *>(ptr);
    if (!context.pending || !result) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> command = context.pending;
        [command waitUntilCompleted];
        context.pending = nil;
        const double start = command.GPUStartTime;
        const double stop = command.GPUEndTime;
        if (command.status != MTLCommandBufferStatusCompleted || !std::isfinite(start) ||
                !std::isfinite(stop) || start <= 0 || stop <= start) {
            return false;
        }
        *result = {
            static_cast<const uint32_t *>(context.results[0].contents),
            static_cast<const uint32_t *>(context.results[1].contents),
            uint64_t(std::llround(start * 1e9)), uint64_t(std::llround(stop * 1e9)),
        };
        return true;
    }
}
