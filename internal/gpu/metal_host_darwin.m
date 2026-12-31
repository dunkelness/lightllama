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
    unsigned long long gpu_ns;
    int moe_concurrent_failed;
    int mixed_moe_concurrent_failed;
    int mixed_moe_inputs_concurrent_failed;
    int mixed_moe_single_failed, mixed_moe_inputs_single_failed;
    int mixed_moe_wide_concurrent_failed, mixed_moe_wide_single_failed;
    int batch_concurrent_failed;
    int ffn_concurrent_failed;
    int multi_concurrent_failed;
    int projection_multi_concurrent_failed;
    // Reusable per-launch scratch (x in, out): grow-only, released
    // in ll_metal_destroy. Launches are serialised by the Go
    // nativeBackend mutex, so one pair serves every launch; decode
    // previously allocated two MTLBuffers per matvec.
    id<MTLBuffer> scratch_b;              // +1, owned, may be nil
    id<MTLBuffer> scratch_out;            // +1, owned, may be nil
    size_t scratch_b_cap;                 // bytes
    size_t scratch_out_cap;               // bytes
    // FFN intermediates remain in unified GPU memory across the four
    // encoders of one command; no GPU->CPU->GPU activation copies.
    id<MTLBuffer> scratch_gate, scratch_up, scratch_mid;
    size_t scratch_gate_cap, scratch_up_cap, scratch_mid_cap;
    // Last-kernel pipeline cache: avoids an NSString alloc +
    // dictionary hash per launch (decode repeats a handful of
    // kernel names). Borrowed from the pipelines dictionary.
    char last_kernel[64];
    id<MTLComputePipelineState> last_pipe; // borrowed, may be nil
    int simd_rows_enabled;
    unsigned int simd_group_rows;
    // Borrowed entries; pipeline dictionary owns them for the handle lifetime.
    struct { char name[64]; id<MTLComputePipelineState> pipe; int simd; } pipe_cache[64];
    // Resident dictionary owns buffers; invalidate matching entries on free.
    struct { unsigned long long ident; id<MTLBuffer> buffer; } resident_cache[4096];
    int last_simd_rows;
    // Dispatch modes are parsed once at handle creation instead of
    // getenv on every command (several per layer per token). A/B
    // and kill switches therefore apply per process/backend, which
    // is how bench/selftest already set them.
    int proj_parallel, proj_parallel_strict;
    int moe_parallel, moe_parallel_force;
    int moe_activation_batch, mixed_single_encoder;
    int serial_single_encoder;
} ll_metal_handle;

// mode: unset or anything but "0" enables; "force" also makes a
// concurrent-dispatch failure fatal instead of falling back.
static void ll_metal_env_mode(const char *name, int *enabled, int *force) {
    const char *mode = getenv(name);
    *enabled = !mode || strcmp(mode, "0") != 0;
    if (force) *force = mode && strcmp(mode, "force") == 0;
}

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
        ll_metal_env_mode("LIGHTLLAMA_METAL_PROJECTIONS_PARALLEL", &h->proj_parallel, &h->proj_parallel_strict);
        ll_metal_env_mode("LIGHTLLAMA_METAL_MOE_PARALLEL", &h->moe_parallel, &h->moe_parallel_force);
        ll_metal_env_mode("LIGHTLLAMA_METAL_MOE_ACTIVATION_BATCH", &h->moe_activation_batch, NULL);
        ll_metal_env_mode("LIGHTLLAMA_METAL_MIXED_SINGLE_ENCODER", &h->mixed_single_encoder, NULL);
        ll_metal_env_mode("LIGHTLLAMA_METAL_SERIAL_SINGLE_ENCODER", &h->serial_single_encoder, NULL);
        h->simd_rows_enabled = strstr(source, "#define LL_METAL_SIMD_ROWS 1") != NULL;
        h->simd_group_rows=8;
        if(strstr(source,"#define LL_METAL_SIMD_GROUP_ROWS 2\n")) h->simd_group_rows=2;
        if(strstr(source,"#define LL_METAL_SIMD_GROUP_ROWS 4\n")) h->simd_group_rows=4;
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
            if (h->simd_rows_enabled && strstr([name UTF8String],"_simdrows") != NULL && [pipe threadExecutionWidth] != 32) {
                ll_metal_set_err(err, cap, @"SIMD-row pipeline requires 32-lane execution width");
                [pipe release];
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
// Metal command timestamps describe device execution, not occupancy of
// the whole GPU. Record only available, positive intervals.
static void ll_metal_record_time(ll_metal_handle *h, id<MTLCommandBuffer> cmd) {
    if (@available(macOS 10.15, *)) {
        double start = [cmd GPUStartTime], end = [cmd GPUEndTime];
        if (start > 0 && end > start) h->gpu_ns += (unsigned long long)((end - start) * 1e9);
    }
}
unsigned long long ll_metal_gpu_ns(void *vh) {
    ll_metal_handle *h = vh;
    return h ? h->gpu_ns : 0;
}

// Optional fast pipeline exists only when the experimental source and
// name list were successfully compiled. Other kernels retain their grid.
static id<MTLComputePipelineState> ll_metal_select_pipeline(ll_metal_handle *h,const char *kernel,int *simd_rows) {
    unsigned int hash=2166136261u;
    for(const unsigned char *p=(const unsigned char *)kernel;*p;++p) hash=(hash^*p)*16777619u;
    unsigned int slot=hash&63u;
    if(h->pipe_cache[slot].pipe && strcmp(h->pipe_cache[slot].name,kernel)==0) {
        *simd_rows=h->pipe_cache[slot].simd;
        return h->pipe_cache[slot].pipe;
    }
    *simd_rows=0;
    id<MTLComputePipelineState> pipe=nil;
    if(h->simd_rows_enabled && strncmp(kernel,"ll_matvec_",10)==0) {
        char fast[96];
        snprintf(fast,sizeof(fast),"%s_simdrows",kernel);
        pipe=[h->pipelines objectForKey:[NSString stringWithUTF8String:fast]];
        if(pipe) *simd_rows=1;
    }
    if(!pipe) pipe=[h->pipelines objectForKey:[NSString stringWithUTF8String:kernel]];
    if(pipe && strlen(kernel)<sizeof(h->pipe_cache[slot].name)) {
        strcpy(h->pipe_cache[slot].name,kernel);
        h->pipe_cache[slot].pipe=pipe;
        h->pipe_cache[slot].simd=*simd_rows;
    }
    return pipe;
}

static int ll_metal_run_common(ll_metal_handle *h, const char *kernel,
                               id<MTLBuffer> buf_a,
                               const float *b, size_t b_count,
                               float *out, size_t out_count,
                               const unsigned char *params, int params_bytes,
                               unsigned int grid_x, unsigned int grid_y,
                               char *err, int cap) {
    @autoreleasepool {
        int simd_rows=0;
        id<MTLComputePipelineState> pipe = nil;
        if (h->last_pipe && strcmp(h->last_kernel, kernel) == 0) {
            pipe = h->last_pipe;simd_rows=h->last_simd_rows;
        } else {
            pipe=ll_metal_select_pipeline(h,kernel,&simd_rows);
            if (pipe && strlen(kernel) < sizeof(h->last_kernel)) {
                strcpy(h->last_kernel, kernel);
                h->last_pipe = pipe; // borrowed; dict owns it
                h->last_simd_rows=simd_rows;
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
        [enc dispatchThreadgroups:MTLSizeMake(simd_rows ? (grid_x+h->simd_group_rows-1u)/h->simd_group_rows : grid_x, grid_y, 1)
            threadsPerThreadgroup:MTLSizeMake(simd_rows ? 32u*h->simd_group_rows : 256u, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        ll_metal_record_time(h, cmd);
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

unsigned long long ll_metal_upload_shared(void *vh, void *a, size_t padded_bytes) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        if (!h || !a || !padded_bytes) return 0;
        // The Go caller pins the immutable backing allocation and owns its
        // lifetime. No deallocator may free Go heap memory.
        id<MTLBuffer> buf = [h->device newBufferWithBytesNoCopy:a
            length:padded_bytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!buf) return 0;
        unsigned long long ident = h->next_id++;
        [h->buffers setObject:buf forKey:[NSNumber numberWithUnsignedLongLong:ident]];
        [buf release];
        return ident;
    }
}

static id<MTLBuffer> ll_metal_resident(ll_metal_handle *h, unsigned long long ident);

int ll_metal_run_resident(void *vh, unsigned long long buf_id,
                                 const char *kernel,
                                 const float *b, size_t b_count,
                                 float *out, size_t out_count,
                                 const unsigned char *params, int params_bytes,
                                 unsigned int grid_x, unsigned int grid_y,
                                 char *err, int cap) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        id<MTLBuffer> buf_a = ll_metal_resident(h,buf_id); // borrowed
        return ll_metal_run_common(h, kernel, buf_a, b, b_count, out,
                                   out_count, params, params_bytes,
                                   grid_x, grid_y, err, cap);
    }
}

// Encode one projection into an existing command. Separate compute
// encoders preserve Metal's normal tracked-resource ordering between
// gate/up, SiLU and down. All buffers use the default tracked hazard
// mode and remain retained until the synchronous command completes.
static int ll_metal_encode(ll_metal_handle *h, id<MTLCommandBuffer> cmd,
                           const char *kernel, id<MTLBuffer> a,
                           id<MTLBuffer> b, id<MTLBuffer> out,
                           size_t out_offset, const unsigned char *params,
                           unsigned int groups, char *err, int cap) {
    int simd_rows=0;
    id<MTLComputePipelineState> pipe=ll_metal_select_pipeline(h,kernel,&simd_rows);
    if (!pipe || !a || !b || !out || !cmd || groups == 0) {
        ll_metal_set_err(err, cap, @"grouped Metal command has invalid resources");
        return 0;
    }
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) {
        ll_metal_set_err(err, cap, @"grouped Metal encoder allocation failed");
        return 0;
    }
    [enc setComputePipelineState:pipe];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:out offset:out_offset atIndex:2];
    [enc setBytes:params length:48 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(simd_rows ? (groups+h->simd_group_rows-1u)/h->simd_group_rows : groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(simd_rows ? 32u*h->simd_group_rows : 256u, 1, 1)];
    [enc endEncoding];
    return 1;
}

static int ll_metal_group_finish(ll_metal_handle *h, id<MTLCommandBuffer> cmd, id<MTLBuffer> result,
                                float *out, size_t count, char *err, int cap) {
    [cmd commit];
    [cmd waitUntilCompleted];
    ll_metal_record_time(h, cmd);
    if ([cmd error]) {
        ll_metal_set_err(err, cap,
            [NSString stringWithFormat:@"grouped Metal command failed: %@",
                                      [[cmd error] localizedDescription]]);
        return 0;
    }
    memcpy(out, [result contents], count * sizeof(float));
    return 1;
}

static id<MTLBuffer> ll_metal_resident(ll_metal_handle *h, unsigned long long ident) {
    unsigned int slot=(unsigned int)(ident&4095u);
    if(h->resident_cache[slot].ident==ident && h->resident_cache[slot].buffer)
        return h->resident_cache[slot].buffer;
    id<MTLBuffer> buf=[h->buffers objectForKey:[NSNumber numberWithUnsignedLongLong:ident]];
    if(buf) {
        h->resident_cache[slot].ident=ident;
        h->resident_cache[slot].buffer=buf;
    }
    return buf;
}

// Independent projections write non-overlapping output ranges.
static int ll_metal_encode_parallel(ll_metal_handle *h, id<MTLComputeCommandEncoder> enc,
    const char *kernel, id<MTLBuffer> a, size_t ao, id<MTLBuffer> b, size_t bi,
    id<MTLBuffer> out, size_t oo, const unsigned char *p, unsigned int groups);
static int ll_metal_moe_concurrent(ll_metal_handle *h, const unsigned long long *ids, int count,
    const char *g, const char *u, const char *d, const unsigned char *params,
    unsigned int inter, const float *x, size_t hidden, int distinct_inputs, float *out, size_t out_count,
    char *err, int cap);
static int ll_metal_projection_parallel_strict(ll_metal_handle *h) {
    return h->proj_parallel_strict;
}
static int ll_metal_projection_parallel_enabled(ll_metal_handle *h) {
    return h->proj_parallel;
}

int ll_metal_run_batch(void *vh, const char *kernel, int kernel_stride,
                       const unsigned long long *ids, const unsigned int *rows,
                       const unsigned char *params, int count,
                       const float *x, size_t x_count, float *out, size_t out_count,
                       char *err, int cap) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        if (!h || !kernel || (kernel_stride!=0 && kernel_stride!=64) || count < 2 || count > 64 || !x_count || !out_count) {
            ll_metal_set_err(err, cap, @"invalid grouped matvec shape");
            return 0;
        }
        id<MTLBuffer> bx = ll_metal_scratch(h, &h->scratch_b,
            &h->scratch_b_cap, x_count * sizeof(float));
        id<MTLBuffer> bo = ll_metal_scratch(h, &h->scratch_out,
            &h->scratch_out_cap, out_count * sizeof(float));
        if (!bx || !bo) {
            ll_metal_set_err(err, cap, @"grouped matvec scratch allocation failed");
            return 0;
        }
        memcpy([bx contents], x, x_count * sizeof(float));
        // Validate every range before encoding or submitting any work.
        size_t checked = 0;
        for (int i=0;i<count;i++) {
            if (!rows[i] || checked > out_count || rows[i] > out_count-checked || checked%4) {
                ll_metal_set_err(err,cap,@"grouped matvec output bounds/alignment");
                return 0;
            }
            checked += rows[i];
        }
        if (checked != out_count) {
            ll_metal_set_err(err,cap,@"grouped matvec output size mismatch");
            return 0;
        }
        if (!h->batch_concurrent_failed && ll_metal_projection_parallel_enabled(h)) {
            if (@available(macOS 10.14, *)) {
                id<MTLCommandBuffer> parallel = [h->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [parallel computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (enc) {
                    int ok=1;
                    size_t off=0;
                    for (int i=0;i<count && ok;i++) {
                        ok=ll_metal_encode_parallel(h,enc,kernel+i*kernel_stride,ll_metal_resident(h,ids[i]),0,
                            bx,0,bo,off*sizeof(float),params+i*48,rows[i]);
                        off+=rows[i];
                    }
                    [enc endEncoding];
                    if (ok && ll_metal_group_finish(h,parallel,bo,out,out_count,err,cap)) return 1;
                }
                // Failed parallel paths are disabled independently; the
                // original ordered command recomputes the whole output.
                h->batch_concurrent_failed=1;
                if (ll_metal_projection_parallel_strict(h)) { ll_metal_set_err(err,cap,@"concurrent projections failed (strict test)"); return 0; }
            }
        }
        // Serial fallback (concurrent off/failed): ranges were
        // validated above, outputs are disjoint, so one serial
        // encoder replaces one encoder per projection. Same kernels,
        // offsets and order; LIGHTLLAMA_METAL_SERIAL_SINGLE_ENCODER=0
        // restores per-projection encoders.
        id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
        if (h->serial_single_encoder) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            int ok = enc != nil;
            size_t offset = 0;
            for (int i = 0; i < count && ok; ++i) {
                ok = ll_metal_encode_parallel(h, enc, kernel+i*kernel_stride,
                    ll_metal_resident(h, ids[i]), 0, bx, 0, bo,
                    offset * sizeof(float), params + i * 48, rows[i]);
                offset += rows[i];
            }
            if (enc) [enc endEncoding];
            if (!ok) { ll_metal_set_err(err, cap, @"grouped matvec serial encode failed"); return 0; }
            return ll_metal_group_finish(h, cmd, bo, out, out_count, err, cap);
        }
        size_t offset = 0;
        for (int i = 0; i < count; ++i) {
            if (offset > out_count || rows[i] > out_count - offset || offset % 4) {
                ll_metal_set_err(err, cap, @"grouped matvec output bounds/alignment");
                return 0;
            }
            if (!ll_metal_encode(h, cmd, kernel+i*kernel_stride, ll_metal_resident(h, ids[i]),
                    bx, bo, offset * sizeof(float), params + i * 48,
                    rows[i], err, cap))
                return 0; // command never submitted, no partial output
            offset += rows[i];
        }
        if (offset != out_count) {
            ll_metal_set_err(err, cap, @"grouped matvec output size mismatch");
            return 0;
        }
        return ll_metal_group_finish(h, cmd, bo, out, out_count, err, cap);
    }
}

int ll_metal_run_ffn(void *vh,
                     unsigned long long gate_id, unsigned long long up_id,
                     unsigned long long down_id,
                     const char *gate_kernel, const char *up_kernel,
                     const char *down_kernel,
                     const unsigned char *params, unsigned int inter,
                     const float *x, size_t x_count, float *out, size_t out_count,
                     char *err, int cap) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        if (!h || !inter || !x_count || !out_count || out_count > 65535) {
            ll_metal_set_err(err, cap, @"invalid fused FFN shape");
            return 0;
        }
        // Gate and up are independent even for a single/shared expert.
        // Reuse the grouped three-phase encoder when its aligned shape fits.
        if (!h->ffn_concurrent_failed && ll_metal_projection_parallel_enabled(h) &&
            x_count==out_count && x_count%4==0 && inter%4==0) {
            if (@available(macOS 10.14, *)) {
                const unsigned long long ids[3]={gate_id,up_id,down_id};
                if (ll_metal_moe_concurrent(h,ids,1,gate_kernel,up_kernel,down_kernel,
                    params,inter,x,x_count,0,out,out_count,err,cap)) return 1;
                h->ffn_concurrent_failed=1;
                if (ll_metal_projection_parallel_strict(h)) { ll_metal_set_err(err,cap,@"concurrent FFN failed (strict test)"); return 0; }
            }
        }
        size_t mid_bytes = (size_t)inter * sizeof(float);
        id<MTLBuffer> bx = ll_metal_scratch(h, &h->scratch_b,
            &h->scratch_b_cap, x_count * sizeof(float));
        id<MTLBuffer> bg = ll_metal_scratch(h, &h->scratch_gate,
            &h->scratch_gate_cap, mid_bytes);
        id<MTLBuffer> bu = ll_metal_scratch(h, &h->scratch_up,
            &h->scratch_up_cap, mid_bytes);
        id<MTLBuffer> bm = ll_metal_scratch(h, &h->scratch_mid,
            &h->scratch_mid_cap, mid_bytes);
        id<MTLBuffer> bo = ll_metal_scratch(h, &h->scratch_out,
            &h->scratch_out_cap, out_count * sizeof(float));
        if (!bx || !bg || !bu || !bm || !bo) {
            ll_metal_set_err(err, cap, @"fused FFN scratch allocation failed");
            return 0;
        }
        memcpy([bx contents], x, x_count * sizeof(float));
        id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
        if (h->serial_single_encoder) {
            if (@available(macOS 10.14, *)) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                int ok = enc != nil
                    && ll_metal_encode_parallel(h, enc, gate_kernel, ll_metal_resident(h, gate_id), 0, bx, 0, bg, 0, params, inter)
                    && ll_metal_encode_parallel(h, enc, up_kernel, ll_metal_resident(h, up_id), 0, bx, 0, bu, 0, params + 48, inter);
                if (ok) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ok = ok && ll_metal_encode_parallel(h, enc, "ll_silu_mul", bg, 0, bu, 0, bm, 0, params + 96, (inter + 255) / 256);
                if (ok) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ok = ok && ll_metal_encode_parallel(h, enc, down_kernel, ll_metal_resident(h, down_id), 0, bm, 0, bo, 0, params + 144, (unsigned int)out_count);
                if (enc) [enc endEncoding];
                if (!ok) { ll_metal_set_err(err, cap, @"fused FFN serial encode failed"); return 0; }
                return ll_metal_group_finish(h, cmd, bo, out, out_count, err, cap);
            }
        }
        if (!ll_metal_encode(h, cmd, gate_kernel, ll_metal_resident(h, gate_id),
                bx, bg, 0, params, inter, err, cap) ||
            !ll_metal_encode(h, cmd, up_kernel, ll_metal_resident(h, up_id),
                bx, bu, 0, params + 48, inter, err, cap) ||
            !ll_metal_encode(h, cmd, "ll_silu_mul", bg, bu, bm, 0,
                params + 96, (inter + 255) / 256, err, cap) ||
            !ll_metal_encode(h, cmd, down_kernel, ll_metal_resident(h, down_id),
                bm, bo, 0, params + 144, (unsigned int)out_count, err, cap))
            return 0;
        return ll_metal_group_finish(h, cmd, bo, out, out_count, err, cap);
    }
}

// One command for 1..8 independent experts. Separate tracked encoders
// keep each expert's gate/up/mid alive until down consumes it; the same
// scratch triplet is then reused by the next expert. Outputs remain
// separate to preserve the engine's exact router-weighted sum order.
// Three dependency phases, with independent experts dispatched concurrently.
// All writes within a phase target disjoint byte ranges. Explicit buffer
// barriers enforce gate/up -> activation -> down dependencies.
static int ll_metal_encode_parallel(ll_metal_handle *h, id<MTLComputeCommandEncoder> enc,
    const char *kernel, id<MTLBuffer> a, size_t ao, id<MTLBuffer> b, size_t bi,
    id<MTLBuffer> out, size_t oo, const unsigned char *p, unsigned int groups) {
    int simd_rows=0;
    id<MTLComputePipelineState> pipe=ll_metal_select_pipeline(h,kernel,&simd_rows);
    if (!pipe || !a || !b || !out || !enc || !groups) return 0;
    [enc setComputePipelineState:pipe];
    [enc setBuffer:a offset:ao atIndex:0];
    [enc setBuffer:b offset:bi atIndex:1];
    [enc setBuffer:out offset:oo atIndex:2];
    [enc setBytes:p length:48 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(simd_rows ? (groups+h->simd_group_rows-1u)/h->simd_group_rows : groups,1,1) threadsPerThreadgroup:MTLSizeMake(simd_rows ? 32u*h->simd_group_rows : 256u,1,1)];
    return 1;
}

static int ll_metal_moe_concurrent(ll_metal_handle *h, const unsigned long long *ids, int count,
    const char *g, const char *u, const char *d, const unsigned char *params,
    unsigned int inter, const float *x, size_t hidden, int distinct_inputs, float *out, size_t out_count,
    char *err, int cap) {
    size_t x_count = distinct_inputs ? hidden*(size_t)count : hidden;
    size_t stride = (size_t)inter * sizeof(float), all = stride * (size_t)count;
    id<MTLBuffer> bx = ll_metal_scratch(h,&h->scratch_b,&h->scratch_b_cap,x_count*sizeof(float));
    id<MTLBuffer> bg = ll_metal_scratch(h,&h->scratch_gate,&h->scratch_gate_cap,all);
    id<MTLBuffer> bu = ll_metal_scratch(h,&h->scratch_up,&h->scratch_up_cap,all);
    id<MTLBuffer> bm = ll_metal_scratch(h,&h->scratch_mid,&h->scratch_mid_cap,all);
    id<MTLBuffer> bo = ll_metal_scratch(h,&h->scratch_out,&h->scratch_out_cap,out_count*sizeof(float));
    if (!bx || !bg || !bu || !bm || !bo) return 0;
    memcpy([bx contents],x,x_count*sizeof(float));
    id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!enc) return 0;
    int ok=1;
    for (int i=0;i<count && ok;i++) {
        const unsigned char *p=params+i*192;
        size_t off=(size_t)i*stride;
        size_t inoff=distinct_inputs ? (size_t)i*hidden*sizeof(float) : 0;
        ok=ll_metal_encode_parallel(h,enc,g,ll_metal_resident(h,ids[3*i]),0,bx,inoff,bg,off,p,inter)
           && ll_metal_encode_parallel(h,enc,u,ll_metal_resident(h,ids[3*i+1]),0,bx,inoff,bu,off,p+48,inter);
    }
    if (ok) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (ok && h->moe_activation_batch) {
        // The intermediate slices are contiguous. One elementwise
        // launch covers the entire group instead of N small launches.
        unsigned char activation[48];
        memcpy(activation,params+96,48);
        unsigned int n=inter*(unsigned int)count;
        memcpy(activation,&n,sizeof(n));
        memcpy(activation+4,&n,sizeof(n));
        ok=ll_metal_encode_parallel(h,enc,"ll_silu_mul",bg,0,bu,0,bm,0,activation,(n+255)/256);
    } else {
        for (int i=0;i<count && ok;i++) {
            size_t off=(size_t)i*stride;
            ok=ll_metal_encode_parallel(h,enc,"ll_silu_mul",bg,off,bu,off,bm,off,params+i*192+96,(inter+255)/256);
        }
    }
    if (ok) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    for (int i=0;i<count && ok;i++) {
        size_t off=(size_t)i*stride;
        ok=ll_metal_encode_parallel(h,enc,d,ll_metal_resident(h,ids[3*i+2]),0,bm,off,bo,(size_t)i*hidden*sizeof(float),params+i*192+144,(unsigned int)hidden);
    }
    [enc endEncoding];
    if (!ok) return 0;
    return ll_metal_group_finish(h,cmd,bo,out,out_count,err,cap);
}

int ll_metal_run_moe(void *vh, const unsigned long long *ids, int count,
    const char *gate_kernel, const char *up_kernel, const char *down_kernel,
    const unsigned char *params, unsigned int inter,
    const float *x, size_t x_count, float *out, size_t out_count,
    char *err, int cap) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        if (!h || count < 1 || count > 8 || !inter || !x_count ||
            x_count > 65535 || x_count % 4 || out_count != x_count * (size_t)count) {
            ll_metal_set_err(err, cap, @"invalid MoE group shape");
            return 0;
        }
        if (!h->moe_concurrent_failed && h->moe_parallel && inter % 4 == 0) {
            if (@available(macOS 10.14, *)) {
                if (ll_metal_moe_concurrent(h,ids,count,gate_kernel,up_kernel,down_kernel,params,inter,x,x_count,0,out,out_count,err,cap)) return 1;
                // A failed command is discarded; recompute every expert using
                // the known serial implementation, no partial output accepted.
                h->moe_concurrent_failed=1;
                if (h->moe_parallel_force) { ll_metal_set_err(err,cap,@"concurrent MoE command failed (strict test)"); return 0; }
            }
        }
        size_t mid_bytes = (size_t)inter * sizeof(float);
        id<MTLBuffer> bx = ll_metal_scratch(h, &h->scratch_b, &h->scratch_b_cap, x_count*sizeof(float));
        id<MTLBuffer> bg = ll_metal_scratch(h, &h->scratch_gate, &h->scratch_gate_cap, mid_bytes);
        id<MTLBuffer> bu = ll_metal_scratch(h, &h->scratch_up, &h->scratch_up_cap, mid_bytes);
        id<MTLBuffer> bm = ll_metal_scratch(h, &h->scratch_mid, &h->scratch_mid_cap, mid_bytes);
        id<MTLBuffer> bo = ll_metal_scratch(h, &h->scratch_out, &h->scratch_out_cap, out_count*sizeof(float));
        if (!bx || !bg || !bu || !bm || !bo) {
            ll_metal_set_err(err, cap, @"MoE group scratch allocation failed");
            return 0;
        }
        memcpy([bx contents], x, x_count*sizeof(float));
        id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
        if (h->serial_single_encoder) {
            if (@available(macOS 10.14, *)) {
                // One serial encoder for all experts instead of four
                // encoders per expert; barriers keep the scratch
                // triplet reuse ordered exactly as before.
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                int ok = enc != nil;
                for (int i = 0; i < count && ok; ++i) {
                    const unsigned char *p = params + i*192;
                    const unsigned long long *w = ids + i*3;
                    ok = ll_metal_encode_parallel(h, enc, gate_kernel, ll_metal_resident(h, w[0]), 0, bx, 0, bg, 0, p, inter)
                      && ll_metal_encode_parallel(h, enc, up_kernel, ll_metal_resident(h, w[1]), 0, bx, 0, bu, 0, p+48, inter);
                    if (ok) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    ok = ok && ll_metal_encode_parallel(h, enc, "ll_silu_mul", bg, 0, bu, 0, bm, 0, p+96, (inter+255)/256);
                    if (ok) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    ok = ok && ll_metal_encode_parallel(h, enc, down_kernel, ll_metal_resident(h, w[2]), 0, bm, 0, bo, (size_t)i*x_count*sizeof(float), p+144, (unsigned int)x_count);
                    if (ok && i+1 < count) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                if (enc) [enc endEncoding];
                if (!ok) { ll_metal_set_err(err, cap, @"MoE serial encode failed"); return 0; }
                return ll_metal_group_finish(h, cmd, bo, out, out_count, err, cap);
            }
        }
        for (int i = 0; i < count; ++i) {
            const unsigned char *p = params + i*192;
            const unsigned long long *w = ids + i*3;
            if (!ll_metal_encode(h, cmd, gate_kernel, ll_metal_resident(h, w[0]), bx, bg, 0, p, inter, err, cap) ||
                !ll_metal_encode(h, cmd, up_kernel, ll_metal_resident(h, w[1]), bx, bu, 0, p+48, inter, err, cap) ||
                !ll_metal_encode(h, cmd, "ll_silu_mul", bg, bu, bm, 0, p+96, (inter+255)/256, err, cap) ||
                !ll_metal_encode(h, cmd, down_kernel, ll_metal_resident(h, w[2]), bm, bo, (size_t)i*x_count*sizeof(float), p+144, (unsigned int)x_count, err, cap))
                return 0;
        }
        return ll_metal_group_finish(h, cmd, bo, out, out_count, err, cap);
    }
}

// The shared FFN and routed experts can have different intermediate widths
// and quantization kernels. Encode their independent SwiGLU phases over
// disjoint aligned ranges; the existing shaders and activation are unchanged.
int ll_metal_run_mixed_moe(void *vh,const unsigned long long *ids,int count,
    const char *kernels,const unsigned char *params,const unsigned int *inters,
    int separate,const float *x,size_t x_count,float *out,size_t out_count,char *err,int cap) {
    ll_metal_handle *h=vh;
    @autoreleasepool {
        size_t hidden=separate && count>0 ? x_count/(size_t)count : x_count;
        if(separate && (count<1 || x_count%(size_t)count))return 0;
        if(!h || !ids || !kernels || !params || !inters || !x || !out || count<1 || count>(separate?16:9) ||
            !hidden || hidden%4 || hidden>65535 || out_count!=hidden*(size_t)count) return 0;
        size_t offsets[16],total=0;
        id<MTLBuffer> weights[48];
        for(int i=0;i<count;i++){
            if(!inters[i] || inters[i]%4 || inters[i]>65535) return 0;
            offsets[i]=total*sizeof(float);total+=inters[i];
            for(int j=0;j<3;j++){weights[3*i+j]=ll_metal_resident(h,ids[3*i+j]);if(!weights[3*i+j])return 0;}
        }
        id<MTLBuffer> bx=ll_metal_scratch(h,&h->scratch_b,&h->scratch_b_cap,x_count*sizeof(float));
        id<MTLBuffer> bg=ll_metal_scratch(h,&h->scratch_gate,&h->scratch_gate_cap,total*sizeof(float));
        id<MTLBuffer> bu=ll_metal_scratch(h,&h->scratch_up,&h->scratch_up_cap,total*sizeof(float));
        id<MTLBuffer> bm=ll_metal_scratch(h,&h->scratch_mid,&h->scratch_mid_cap,total*sizeof(float));
        id<MTLBuffer> bo=ll_metal_scratch(h,&h->scratch_out,&h->scratch_out_cap,out_count*sizeof(float));
        if(!bx||!bg||!bu||!bm||!bo)return 0;
        memcpy([bx contents],x,x_count*sizeof(float));
        int *failed=separate?&h->mixed_moe_inputs_concurrent_failed:&h->mixed_moe_concurrent_failed;
        int *single_failed=separate?&h->mixed_moe_inputs_single_failed:&h->mixed_moe_single_failed;
        if(separate && count>9){failed=&h->mixed_moe_wide_concurrent_failed;single_failed=&h->mixed_moe_wide_single_failed;}
        int batch_activation=h->moe_activation_batch;
        unsigned char activation[48];
        memcpy(activation,params+96,48);
        unsigned int flat_count=(unsigned int)total;
        memcpy(activation,&flat_count,sizeof(flat_count));
        memcpy(activation+4,&flat_count,sizeof(flat_count));
        // Prefer a single concurrent encoder, with explicit buffer
        // barriers between dependent phases. Retry the old three-encoder
        // command before disabling concurrent execution for this layout.
        for(int pass=0;pass<3;pass++){
            int concurrent=(pass<2 && !*failed && h->moe_parallel);
            int single=(pass==0 && concurrent && !*single_failed && h->mixed_single_encoder);
            if(pass==0 && !single)continue;
            if(pass==1 && !concurrent)continue;
            if(pass==2 && h->moe_parallel_force)return 0;
            if(concurrent){if(@available(macOS 10.14,*)){}else{continue;}}
            id<MTLCommandBuffer> cmd=[h->queue commandBuffer];
            int ok=cmd!=nil;
            id<MTLComputeCommandEncoder> enc=nil;
            for(int phase=0;phase<3 && ok;phase++){
                if(!single || phase==0){
                    if(concurrent)enc=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    else enc=[cmd computeCommandEncoder];
                }
                ok=enc!=nil;
                if(phase==1 && batch_activation){
                    if(ok)ok=ll_metal_encode_parallel(h,enc,"ll_silu_mul",bg,0,bu,0,bm,0,activation,(flat_count+255)/256);
                }else for(int i=0;i<count && ok;i++){
                    const unsigned char *p=params+i*192;
                    const char *k=kernels+i*3*64;
                    size_t off=offsets[i], xoff=separate?(size_t)i*hidden*sizeof(float):0;
                    if(phase==0)
                        ok=ll_metal_encode_parallel(h,enc,k,weights[3*i],0,bx,xoff,bg,off,p,inters[i]) &&
                           ll_metal_encode_parallel(h,enc,k+64,weights[3*i+1],0,bx,xoff,bu,off,p+48,inters[i]);
                    else if(phase==1)
                        ok=ll_metal_encode_parallel(h,enc,"ll_silu_mul",bg,off,bu,off,bm,off,p+96,(inters[i]+255)/256);
                    else
                        ok=ll_metal_encode_parallel(h,enc,k+128,weights[3*i+2],0,bm,off,bo,(size_t)i*hidden*sizeof(float),p+144,(unsigned int)hidden);
                }
                if(enc){
                    if(single && phase<2 && ok)[enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    else{[enc endEncoding];enc=nil;}
                }
            }
            if(ok && ll_metal_group_finish(h,cmd,bo,out,out_count,err,cap))return 1;
            if(single){*single_failed=1;continue;}
            if(concurrent){*failed=1;continue;}
            return 0;
        }
        return 0;
    }
}

// Two dependent HC projections, one command and no host activation roundtrip.
int ll_metal_run_hc(void *vh,const unsigned long long *ids,const char *kernels,
 const unsigned char *params,unsigned int down_rows,unsigned int rank,
 const float *x,size_t x_count,float *gate,size_t gate_count,float *inject,size_t inject_count,char *err,int cap){
 ll_metal_handle *h=vh;
 @autoreleasepool {
  if(!h||!ids||!kernels||!params||!x||!gate||!rank||rank%4||down_rows!=rank+inject_count||
     !x_count||gate_count!=x_count||(inject_count&&!inject))return 0;
  id<MTLBuffer> dw=ll_metal_resident(h,ids[0]),uw=ll_metal_resident(h,ids[1]);
  id<MTLBuffer> bx=ll_metal_scratch(h,&h->scratch_b,&h->scratch_b_cap,x_count*sizeof(float));
  id<MTLBuffer> bd=ll_metal_scratch(h,&h->scratch_gate,&h->scratch_gate_cap,down_rows*sizeof(float));
  id<MTLBuffer> bm=ll_metal_scratch(h,&h->scratch_mid,&h->scratch_mid_cap,rank*sizeof(float));
  id<MTLBuffer> bo=ll_metal_scratch(h,&h->scratch_out,&h->scratch_out_cap,gate_count*sizeof(float));
  if(!dw||!uw||!bx||!bd||!bm||!bo)return 0;
  memcpy([bx contents],x,x_count*sizeof(float));
  id<MTLCommandBuffer> cmd=[h->queue commandBuffer];
  // Serial dispatch encoder orders dependent kernels automatically.
  id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
  if(!enc)return 0;
  int ok=ll_metal_encode_parallel(h,enc,kernels,dw,0,bx,0,bd,0,params,down_rows)
      && ll_metal_encode_parallel(h,enc,"ll_hc_scaled_silu",bd,0,bd,0,bm,0,params+48,(rank+255)/256)
      && ll_metal_encode_parallel(h,enc,kernels+64,uw,0,bm,0,bo,0,params+96,(unsigned int)gate_count);
  [enc endEncoding];
  if(!ok||!ll_metal_group_finish(h,cmd,bo,gate,gate_count,err,cap))return 0;
  if(inject_count)memcpy(inject,(const float*)[bd contents]+rank,inject_count*sizeof(float));
  return 1;
 }
}

int ll_metal_run_hc_multi(void *vh,const unsigned long long *ids,const char *kernels,
 const unsigned char *params,unsigned int down_rows,unsigned int rank,
 const float *x,size_t x_count,float *gate,size_t gate_count,float *inject,size_t inject_count,int count,char *err,int cap){
 ll_metal_handle *h=vh;
 @autoreleasepool {
  if(!h||!ids||!kernels||!params||!x||!gate||count<2||count>4||!rank||rank%4||
     !x_count||gate_count!=x_count||x_count%count||inject_count%count||
     down_rows!=rank+inject_count/count||(inject_count&&!inject))return 0;
  size_t width=x_count/count,tail=inject_count/count;
  id<MTLBuffer> dw=ll_metal_resident(h,ids[0]),uw=ll_metal_resident(h,ids[1]);
  id<MTLBuffer> bx=ll_metal_scratch(h,&h->scratch_b,&h->scratch_b_cap,x_count*sizeof(float));
  id<MTLBuffer> bd=ll_metal_scratch(h,&h->scratch_gate,&h->scratch_gate_cap,count*down_rows*sizeof(float));
  id<MTLBuffer> bm=ll_metal_scratch(h,&h->scratch_mid,&h->scratch_mid_cap,count*rank*sizeof(float));
  id<MTLBuffer> bo=ll_metal_scratch(h,&h->scratch_out,&h->scratch_out_cap,gate_count*sizeof(float));
  if(!dw||!uw||!bx||!bd||!bm||!bo)return 0;
  memcpy([bx contents],x,x_count*sizeof(float));
  id<MTLCommandBuffer> cmd=[h->queue commandBuffer];
  id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
  if(!enc)return 0;
  int ok=1;
  for(int i=0;i<count&&ok;i++){
   size_t xo=i*width*sizeof(float),dd=i*(size_t)down_rows*sizeof(float),mm=i*(size_t)rank*sizeof(float);
   ok=ll_metal_encode_parallel(h,enc,kernels,dw,0,bx,xo,bd,dd,params,down_rows)
      && ll_metal_encode_parallel(h,enc,"ll_hc_scaled_silu",bd,dd,bd,dd,bm,mm,params+48,(rank+255)/256)
      && ll_metal_encode_parallel(h,enc,kernels+64,uw,0,bm,mm,bo,xo,params+96,(unsigned int)width);
  }
  [enc endEncoding];
  if(!ok||!ll_metal_group_finish(h,cmd,bo,gate,gate_count,err,cap))return 0;
  for(int i=0;i<count&&tail;i++)memcpy(inject+i*tail,(const float*)[bd contents]+i*(size_t)down_rows+rank,tail*sizeof(float));
  return 1;
 }
}

// Multiple position vectors, one immutable matrix and one command.
int ll_metal_run_multi(void *vh, unsigned long long buffer_id, const char *kernel,
    const unsigned char *params, unsigned int rows, unsigned int cols, int count,
    const float *x, size_t x_count, float *out, size_t out_count, char *err, int cap) {
    ll_metal_handle *h=vh;
    @autoreleasepool {
        if (!h || count<2 || count>16 || !rows || !cols || rows%4 || cols%4 ||
            x_count!=(size_t)count*cols || out_count!=(size_t)count*rows) {
            ll_metal_set_err(err,cap,@"invalid multi-vector shape");return 0;
        }
        id<MTLBuffer> w=ll_metal_resident(h,buffer_id);
        id<MTLBuffer> bx=ll_metal_scratch(h,&h->scratch_b,&h->scratch_b_cap,x_count*sizeof(float));
        id<MTLBuffer> bo=ll_metal_scratch(h,&h->scratch_out,&h->scratch_out_cap,out_count*sizeof(float));
        if(!w || !bx || !bo) {ll_metal_set_err(err,cap,@"multi-vector scratch allocation failed");return 0;}
        memcpy([bx contents],x,x_count*sizeof(float));
        // Retry with one ordered encoder if concurrent dispatch fails.
        for(int pass=0;pass<2;pass++) {
            int concurrent=(pass==0 && !h->multi_concurrent_failed && ll_metal_projection_parallel_enabled(h));
            id<MTLCommandBuffer> cmd=[h->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=nil;
            if(concurrent) {
                if(@available(macOS 10.14,*)) enc=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                else concurrent=0;
            }
            if(!concurrent) enc=[cmd computeCommandEncoder];
            int ok=enc!=nil;
            for(int i=0;i<count && ok;i++)
                ok=ll_metal_encode_parallel(h,enc,kernel,w,0,bx,(size_t)i*cols*sizeof(float),
                    bo,(size_t)i*rows*sizeof(float),params,rows);
            if(enc) [enc endEncoding];
            if(ok && ll_metal_group_finish(h,cmd,bo,out,out_count,err,cap)) return 1;
            if(!concurrent) return 0;
            h->multi_concurrent_failed=1;
            if(ll_metal_projection_parallel_strict(h)) {ll_metal_set_err(err,cap,@"concurrent multi-vector failed (strict test)");return 0;}
        }
        return 0;
    }
}

// Multiple independent projections AND positions: one upload of activations,
// one command buffer and one completion. All output ranges are disjoint;
// the ordered encoder fallback uses the same kernels and output offsets.
int ll_metal_run_projection_multi(void *vh,const char *kernels,
    const unsigned long long *ids,const unsigned int *rows,const unsigned char *params,
    int matrices,int positions,const float *x,size_t x_count,float *out,size_t out_count,char *err,int cap) {
    ll_metal_handle *h=vh;
    @autoreleasepool {
        if(!h || !kernels || !ids || !rows || !params || !x || !out ||
            matrices<2 || matrices>8 || positions<2 || positions>16 ||
            !x_count || !out_count || x_count%positions || out_count%positions) {
            ll_metal_set_err(err,cap,@"invalid multi-projection shape");return 0;
        }
        size_t cols=x_count/positions,width=out_count/positions,offset=0;
        if(cols%4 || width%4) {ll_metal_set_err(err,cap,@"unaligned multi-projection shape");return 0;}
        id<MTLBuffer> weights[8];
        for(int i=0;i<matrices;i++) {
            if(!rows[i] || rows[i]%4 || rows[i]>width-offset ||
                !(weights[i]=ll_metal_resident(h,ids[i]))) {
                ll_metal_set_err(err,cap,@"invalid multi-projection weight");return 0;
            }
            offset+=rows[i];
        }
        if(offset!=width) {ll_metal_set_err(err,cap,@"invalid multi-projection output");return 0;}
        id<MTLBuffer> bx=ll_metal_scratch(h,&h->scratch_b,&h->scratch_b_cap,x_count*sizeof(float));
        id<MTLBuffer> bo=ll_metal_scratch(h,&h->scratch_out,&h->scratch_out_cap,out_count*sizeof(float));
        if(!bx || !bo) {ll_metal_set_err(err,cap,@"multi-projection scratch allocation failed");return 0;}
        memcpy([bx contents],x,x_count*sizeof(float));
        for(int pass=0;pass<2;pass++) {
            int concurrent=(pass==0 && !h->projection_multi_concurrent_failed && ll_metal_projection_parallel_enabled(h));
            id<MTLCommandBuffer> cmd=[h->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=nil;
            if(concurrent) {
                if(@available(macOS 10.14,*)) enc=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                else concurrent=0;
            }
            if(!concurrent) enc=[cmd computeCommandEncoder];
            int ok=enc!=nil;
            for(int pos=0;pos<positions && ok;pos++) {
                size_t off=(size_t)pos*width;
                for(int i=0;i<matrices && ok;i++) {
                    ok=ll_metal_encode_parallel(h,enc,kernels+i*64,weights[i],0,
                        bx,(size_t)pos*cols*sizeof(float),bo,off*sizeof(float),params+i*48,rows[i]);
                    off+=rows[i];
                }
            }
            if(enc) [enc endEncoding];
            if(ok && ll_metal_group_finish(h,cmd,bo,out,out_count,err,cap)) return 1;
            if(!concurrent) return 0;
            h->projection_multi_concurrent_failed=1;
            if(ll_metal_projection_parallel_strict(h)) return 0;
        }
        return 0;
    }
}

int ll_metal_run_ffn_multi(void *vh, const unsigned long long *ids,
    const char *g,const char *u,const char *d,const unsigned char *params,
    unsigned int inter,unsigned int hidden,int count,const float *x,size_t x_count,
    float *out,size_t out_count,char *err,int cap) {
    ll_metal_handle *h=vh;
    @autoreleasepool {
        if (!h || count<2 || count>16 || !inter || !hidden || inter%4 || hidden%4 ||
            inter>65535 || hidden>65535 || x_count!=(size_t)count*hidden || out_count!=x_count ||
            !ll_metal_projection_parallel_enabled(h)) {
            ll_metal_set_err(err,cap,@"unsupported multi-position FFN shape");return 0;
        }
        if (@available(macOS 10.14,*)) {
            unsigned long long repeated[48];
            unsigned char packed[16*192];
            for(int i=0;i<count;i++) {
                memcpy(repeated+i*3,ids,3*sizeof(unsigned long long));
                memcpy(packed+i*192,params,192);
            }
            return ll_metal_moe_concurrent(h,repeated,count,g,u,d,packed,inter,x,hidden,1,out,out_count,err,cap);
        }
        ll_metal_set_err(err,cap,@"multi-position FFN unavailable");return 0;
    }
}

void ll_metal_free_buffer(void *vh, unsigned long long buf_id) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        unsigned int slot=(unsigned int)(buf_id&4095u);
        if(h->resident_cache[slot].ident==buf_id) {
            h->resident_cache[slot].buffer=nil;
            h->resident_cache[slot].ident=0;
        }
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
        [h->scratch_gate release];
        [h->scratch_up release];
        [h->scratch_mid release];
        [h->buffers release];
        [h->pipelines release];
        [h->queue release];
        [h->library release];
        [h->device release];
    }
    free(h);
}
