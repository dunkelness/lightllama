//go:build darwin && cgo && lightllama_metal

package gpu

// Metal host binding (darwin, cgo, -tags lightllama_metal).
//
// The embedded MSL source is compiled at runtime by the Metal
// framework (newLibraryWithSource), so no metallib build step and no
// Xcode tooling are needed to build: just CGO_ENABLED=1 on a Mac.
// Buffers use shared storage (unified memory on Apple Silicon).
//
// UNTESTED: written on a Linux VM with no Mac/M1 available. It has
// not been compiled against the macOS SDK nor run on hardware; the
// first M1 session must build it, run the package tests, and diff
// every op against the CPU reference before any GPU claim
// (docs/gpu-design.md validation gates). Until then doctor keeps
// reporting the native engine route as CPU SIMD.

/*
#cgo darwin LDFLAGS: -framework Metal -framework Foundation
#include <stdlib.h>
#include <string.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    NSMutableDictionary *pipelines; // name -> id<MTLComputePipelineState>
} ll_metal_handle;

static void ll_metal_set_err(char *err, int cap, NSString *msg) {
    if (err && cap > 0)
        snprintf(err, cap, "%s", msg ? [msg UTF8String] : "unknown Metal error");
}

static int ll_metal_probe(char *name, int name_cap, char *err, int cap) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            ll_metal_set_err(err, cap, @"MTLCreateSystemDefaultDevice returned nil");
            return 0;
        }
        if (name && name_cap > 0)
            snprintf(name, name_cap, "%s (Metal device present; execution "
                     "untested until M1 hardware run)",
                     [[device name] UTF8String]);
        return 1;
    }
}

// names_csv: comma-separated kernel entry points to build pipelines for.
static void *ll_metal_create(const char *source, const char *names_csv,
                             char *err, int cap) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            ll_metal_set_err(err, cap, @"MTLCreateSystemDefaultDevice returned nil");
            return NULL;
        }
        NSError *nserr = nil;
        id<MTLLibrary> library = [device
            newLibraryWithSource:[NSString stringWithUTF8String:source]
                         options:nil
                           error:&nserr];
        if (!library) {
            ll_metal_set_err(err, cap,
                [NSString stringWithFormat:@"MSL compile failed: %@",
                                           [nserr localizedDescription]]);
            return NULL;
        }
        ll_metal_handle *h = calloc(1, sizeof *h);
        if (!h) { ll_metal_set_err(err, cap, @"out of memory"); return NULL; }
        h->device = [device retain];
        h->queue = [[device newCommandQueue] retain];
        h->pipelines = [[NSMutableDictionary alloc] init];
        NSString *names = [NSString stringWithUTF8String:names_csv];
        for (NSString *name in [names componentsSeparatedByString:@","]) {
            id<MTLFunction> fn = [library newFunctionWithName:name];
            if (!fn) {
                ll_metal_set_err(err, cap,
                    [NSString stringWithFormat:@"kernel %@ not in MSL library", name]);
                goto fail;
            }
            id<MTLComputePipelineState> pipe =
                [device newComputePipelineStateWithFunction:fn error:&nserr];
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
                goto fail;
            }
            [h->pipelines setObject:pipe forKey:name];
        }
        return h;
    fail:
        [h->pipelines release];
        [h->queue release];
        [h->device release];
        free(h);
        return NULL;
    }
}

static int ll_metal_run(void *vh, const char *kernel,
                        const unsigned char *a, size_t a_bytes,
                        const float *b, size_t b_count,
                        float *out, size_t out_count,
                        const unsigned char *params,
                        unsigned int grid_x, unsigned int grid_y,
                        char *err, int cap) {
    ll_metal_handle *h = vh;
    @autoreleasepool {
        id<MTLComputePipelineState> pipe =
            [h->pipelines objectForKey:[NSString stringWithUTF8String:kernel]];
        if (!pipe) {
            ll_metal_set_err(err, cap, @"unknown kernel");
            return 0;
        }
        id<MTLBuffer> buf_a = a_bytes
            ? [h->device newBufferWithBytes:a length:a_bytes
                                    options:MTLResourceStorageModeShared]
            : [h->device newBufferWithLength:4
                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_b = [h->device
            newBufferWithBytes:b length:b_count * sizeof(float)
                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_out = [h->device
            newBufferWithLength:out_count * sizeof(float)
                        options:MTLResourceStorageModeShared];
        if (!buf_a || !buf_b || !buf_out) {
            ll_metal_set_err(err, cap, @"MTLBuffer allocation failed");
            return 0;
        }
        id<MTLCommandBuffer> cmd = [h->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:buf_a offset:0 atIndex:0];
        [enc setBuffer:buf_b offset:0 atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBytes:params length:48 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd error]) {
            ll_metal_set_err(err, cap,
                [NSString stringWithFormat:@"command buffer failed: %@",
                                           [[cmd error] localizedDescription]]);
            return 0;
        }
        memcpy(out, [buf_out contents], out_count * sizeof(float));
        return 1;
    }
}

static void ll_metal_destroy(void *vh) {
    ll_metal_handle *h = vh;
    if (!h) return;
    [h->pipelines release];
    [h->queue release];
    [h->device release];
    free(h);
}
*/
import "C"

import (
	"fmt"
	"strings"
	"unsafe"
)

func init() {
	registerCompiled(KindMetal, nativeFactory{
		probe: func() (bool, string) {
			name := make([]byte, 256)
			errBuf := make([]byte, 512)
			ok := C.ll_metal_probe((*C.char)(unsafe.Pointer(&name[0])), C.int(len(name)),
				(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
			if ok == 0 {
				return false, cstrMetal(errBuf)
			}
			return true, cstrMetal(name)
		},
		create: func() (runner, error) {
			src, _ := Source(KindMetal)
			csrc := C.CString(src)
			defer C.free(unsafe.Pointer(csrc))
			cnames := C.CString(strings.Join(KernelNames(), ","))
			defer C.free(unsafe.Pointer(cnames))
			errBuf := make([]byte, 1024)
			h := C.ll_metal_create(csrc, cnames,
				(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
			if h == nil {
				return nil, fmt.Errorf("%w: metal: %s", ErrNotAvailable, cstrMetal(errBuf))
			}
			return &metalRunner{h: h}, nil
		},
	})
}

type metalRunner struct{ h unsafe.Pointer }

func (r *metalRunner) run(kernel string, a []byte, b, out []float32, p Params, gridX, gridY uint32) error {
	ck := C.CString(kernel)
	defer C.free(unsafe.Pointer(ck))
	params := p.MarshalBinary()
	errBuf := make([]byte, 512)
	var aPtr *C.uchar
	if len(a) > 0 {
		aPtr = (*C.uchar)(unsafe.Pointer(&a[0]))
	}
	ok := C.ll_metal_run(r.h, ck, aPtr, C.size_t(len(a)),
		(*C.float)(unsafe.Pointer(&b[0])), C.size_t(len(b)),
		(*C.float)(unsafe.Pointer(&out[0])), C.size_t(len(out)),
		(*C.uchar)(unsafe.Pointer(&params[0])),
		C.uint(gridX), C.uint(gridY),
		(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
	if ok == 0 {
		return fmt.Errorf("gpu: metal %s: %s", kernel, cstrMetal(errBuf))
	}
	return nil
}

func (r *metalRunner) close() error {
	C.ll_metal_destroy(r.h)
	r.h = nil
	return nil
}

func cstrMetal(buf []byte) string {
	for i, c := range buf {
		if c == 0 {
			return string(buf[:i])
		}
	}
	return string(buf)
}
