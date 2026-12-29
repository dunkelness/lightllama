//go:build darwin && cgo && lightllama_metal

// Objective-C Metal host. Compiled as .m, not as cgo-generated C.
#include "metal_host.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

typedef struct {
    id<MTLDevice> device;                 // +1, owned
    id<MTLCommandQueue> queue;            // +1, owned
    id<MTLLibrary> library;               // +1, owned
    NSMutableDictionary *pipelines;       // +1; name -> pipeline
    NSMutableDictionary *buffers;         // +1; NSNumber id -> MTLBuffer
    unsigned long long next_id;
    // Reusable per-launch scratch (x in, out): grow-only, released
    // in ll_metal_destroy. Launches are serialised by the Go
    // nativeBackend mutex, so one pair serves every launch; decode
    // previously allocated two MTLBuffers per matvec.
    id<MTLBuffer> scratch_b;              // +1, owned, may be nil
    id<MTLBuffer> scratch_out;            // +1, owned, may be nil
    size_t scratch_b_cap;                 // bytes
    size_t scratch_out_cap;               // bytes
    // Last-kernel pipeline cache: avoids an NSString alloc +
    // dictionary hash per launch (decode repeats a handful of
    // kernel names). Borrowed from the pipelines dictionary.
    char last_kernel[64];
    id<MTLComputePipelineState> last_pipe; // borrowed, may be nil
} ll_metal_handle;

// Grow-only scratch acquisition: returns a buffer of at least
// `bytes`, reusing the cached one when it fits. On allocation
// failure the old buffer is kept and nil is returned.
static id<MTLBuffer> ll_metal_scratch(ll_metal_handle *h,
                                      id<MTLBuffer> *slot, size_t *cap,
                                      size_t bytes) {
    if (*slot && *cap >= bytes) return *slot;
    size_t want = *cap ? *cap : 4096;
    while (want < bytes) want *= 2;
    id<MTLBuffer> buf = [h->device newBufferWithLength:want
        options:MTLResourceStorageModeShared]; // +1
    if (!buf) return nil;
    [*slot release];
    *slot = buf;
    *cap = want;
    return buf;
}

static void ll_metal_set_err(char *err, int cap, NSString *msg) {
    if (err && cap > 0)
        snprintf(err, cap, "%s", msg ? [msg UTF8String] : "unknown Metal error");
}

int ll_metal_probe(char *name, int name_cap, char *err, int cap) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice(); // +1
        if (!device) {
            ll_metal_set_err(err, cap, @"MTLCreateSystemDefaultDevice returned nil");
            return 0;
        }
        if (name && name_cap > 0)
            snprintf(name, name_cap, "%s (Metal device present; execution "
                     "untested until M1 hardware run)",
                     [[device name] UTF8String]);
        [device release];
        return 1;
    }
}

// names_csv: comma-separated kernel entry points to build pipelines for.
void *ll_metal_create(const char *source, const char *names_csv,
                             char *err, int cap) {
    @autoreleasepool {
        ll_metal_handle *h = calloc(1, sizeof *h);
        if (!h) { ll_metal_set_err(err, cap, @"out of memory"); return NULL; }
        h->next_id = 1;
        h->device = MTLCreateSystemDefaultDevice(); // +1, owned by handle
        if (!h->device) {
            ll_metal_set_err(err, cap, @"MTLCreateSystemDefaultDevice returned nil");
            goto fail;
        }
        NSError *nserr = nil;
        h->library = [h->device
            newLibraryWithSource:[NSString stringWithUTF8String:source]
                         options:nil
                           error:&nserr]; // +1, owned
        if (!h->library) {
            ll_metal_set_err(err, cap,
                [NSString stringWithFormat:@"MSL compile failed: %@",
                                           [nserr localizedDescription]]);
            goto fail;
        }
        h->queue = [h->device newCommandQueue]; // +1, owned
        h->pipelines = [[NSMutableDictionary alloc] init];
        h->buffers = [[NSMutableDictionary alloc] init];
        if (!h->queue || !h->pipelines || !h->buffers) {
            ll_metal_set_err(err, cap, @"Metal queue/dictionary allocation failed");
            goto fail;
        }
        NSString *names = [NSString stringWithUTF8String:names_csv];
        for (NSString *name in [names componentsSeparatedByString:@","]) {
            id<MTLFunction> fn = [h->library newFunctionWithName:name]; // +1
            if (!fn) {
                ll_metal_set_err(err, cap,
                    [NSString stringWithFormat:@"kernel %@ not in MSL library", name]);
                goto fail;
            }
            id<MTLComputePipelineState> pipe =
                [h->device newComputePipelineStateWithFunction:fn error:&nserr]; // +1
            [fn release];
            if (!pipe) {
                ll_metal_set_err(err, cap,
                    [NSString stringWithFormat:@"pipeline %@ failed: %@", name,
                                               [nserr localizedDescription]]);
                goto fail;
            }
            if ([pipe maxTotalThreadsPerThreadgroup] < 256) {
                ll_metal_set_err(err, cap,
                    [NSString stringWithFormat:
                        @"pipeline %@ maxTotalThreadsPerThreadgroup %lu < 256",
                        name, (unsigned long)[pipe maxTotalThreadsPerThreadgroup]]);
                [pipe release];
                goto fail;
            }
            [h->pipelines setObject:pipe forKey:name]; // dict retains
            [pipe release];
        }
        return h;
    fail:
        [h->buffers release];
        [h->pipelines release];
        [h->queue release];
        [h->library release];
        [h->device release];
        free(h);
        return NULL;
    }
}

// Common launch: buf_a is borrowed (resident) or owned by the caller
// (one-shot upload); buf_b/buf_out are the handle's reusable scratch
// (grow-only). The launch is synchronous (waitUntilCompleted), so
// reusing scratch across launches cannot race a running kernel, and
// the Go side serialises launches on one mutex.
static int ll_metal_run_common(ll_metal_handle *h, const char *kernel,
                               id<MTLBuffer> buf_a,
                               const float *b, size_t b_count,
                               float *out, size_t out_count,
                               const unsigned char *params, int params_bytes,
                               unsigned int grid_x, unsigned int grid_y,
                               char *err, int cap) {
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = nil;
        if (h->last_pipe && strcmp(h->last_kernel, kernel) == 0) {
            pipe = h->last_pipe;
        } else {
            pipe = [h->pipelines
                objectForKey:[NSString stringWithUTF8String:kernel]];
            if (pipe && strlen(kernel) < sizeof(h->last_kernel)) {
                strcpy(h->last_kernel, kernel);
                h->last_pipe = pipe; // borrowed; dict owns it
            }
        }
        if (!pipe) {
            ll_metal_set_err(err, cap, @"unknown kernel");
            return 0;
        }
        if (!buf_a) {
            ll_metal_set_err(err, cap, @"resident buffer id not found (already freed?)");
            return 0;
        }
        id<MTLBuffer> buf_b = ll_metal_scratch(h, &h->scratch_b,
            &h->scratch_b_cap, b_count * sizeof(float));
        id<MTLBuffer> buf_out = ll_metal_scratch(h, &h->scratch_out,
            &h->scratch_out_cap, out_count * sizeof(float));
        if (!buf_b || !buf_out) {
            ll_metal_set_err(err, cap, @"MTLBuffer allocation failed");
            return 0;
        }
        memcpy([buf_b contents], b, b_count * sizeof(float));
        id<MTLCommandBuffer> cmd = [h->queue commandBuffer]; // +0
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder]; // +0
        if (!cmd || !enc) {
            ll_metal_set_err(err, cap, @"command buffer/encoder allocation failed");
            return 0;
        }
        [enc setComputePipelineState:pipe];
        [enc setBuffer:buf_a offset:0 atIndex:0];
        [enc setBuffer:buf_b offset:0 atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBytes:params length:(NSUInteger)params_bytes atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = 1;
        if ([cmd error]) {
            ll_metal_set_err(err, cap,
                [NSString stringWithFormat:@"command buffer failed: %@",
                                           [[cmd error] localizedDescription]]);
            ok = 0;
        } else {
            memcpy(out, [buf_out contents], out_count * sizeof(float));
        }
        // buf_b/buf_out are handle scratch: kept for the next launch.
        return ok;
    }
}

int ll_metal_run(void *vh, const char *kernel,
                        const unsigned char *a, size_t a_bytes,
                        const float *b, size_t b_count,
                        float *out, size_t out_count,
                        const unsigned char *params, int params_bytes,
                        unsigned int grid_x, unsigned int grid_y,
                        char *err, int cap) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        id<MTLBuffer> buf_a = a_bytes
            ? [h->device newBufferWithBytes:a length:a_bytes
                                    options:MTLResourceStorageModeShared]
            : [h->device newBufferWithLength:4
                                     options:MTLResourceStorageModeShared]; // +1
        if (!buf_a) {
            ll_metal_set_err(err, cap, @"MTLBuffer allocation failed");
            return 0;
        }
        int ok = ll_metal_run_common(h, kernel, buf_a, b, b_count, out,
                                     out_count, params, params_bytes,
                                     grid_x, grid_y, err, cap);
        [buf_a release];
        return ok;
    }
}

// Resident upload: copies a into a shared MTLBuffer kept in the
// handle. Returns a nonzero id, or 0 on failure.
unsigned long long ll_metal_upload(void *vh,
                                          const unsigned char *a,
                                          size_t a_bytes,
                                          char *err, int cap) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        id<MTLBuffer> buf = [h->device
            newBufferWithBytes:a length:a_bytes
                       options:MTLResourceStorageModeShared]; // +1
        if (!buf) {
            ll_metal_set_err(err, cap, @"resident MTLBuffer allocation failed");
            return 0;
        }
        unsigned long long buf_id = h->next_id++;
        [h->buffers setObject:buf
                       forKey:[NSNumber numberWithUnsignedLongLong:buf_id]];
        [buf release]; // dictionary owns it now
        return buf_id;
    }
}

int ll_metal_run_resident(void *vh, unsigned long long buf_id,
                                 const char *kernel,
                                 const float *b, size_t b_count,
                                 float *out, size_t out_count,
                                 const unsigned char *params, int params_bytes,
                                 unsigned int grid_x, unsigned int grid_y,
                                 char *err, int cap) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        id<MTLBuffer> buf_a = [h->buffers
            objectForKey:[NSNumber numberWithUnsignedLongLong:buf_id]]; // borrowed
        return ll_metal_run_common(h, kernel, buf_a, b, b_count, out,
                                   out_count, params, params_bytes,
                                   grid_x, grid_y, err, cap);
    }
}

void ll_metal_free_buffer(void *vh, unsigned long long buf_id) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        [h->buffers removeObjectForKey:
            [NSNumber numberWithUnsignedLongLong:buf_id]];
    }
}

void ll_metal_destroy(void *vh) {
    ll_metal_handle *h = vh;
    if (!h) return;
    @autoreleasepool {
        [h->scratch_b release];
        [h->scratch_out release];
        [h->buffers release];
        [h->pipelines release];
        [h->queue release];
        [h->library release];
        [h->device release];
    }
    free(h);
}
