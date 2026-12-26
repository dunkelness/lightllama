//go:build linux && cgo && lightllama_cuda

package gpu

// CUDA host binding (linux, cgo, -tags lightllama_cuda).
//
// No CUDA headers or toolkit at build time: libcuda.so.1 (driver API)
// and libnvrtc.so* are dlopen'ed at runtime and the embedded
// kernels.cu source is JIT-compiled to PTX by NVRTC for the actual
// device's compute capability. On a machine without an NVIDIA driver
// or NVRTC, probe reports unavailable with the reason and Select
// falls back to CPU. This compiles and probes honestly on a GPU-less
// Linux VM; actual kernel execution is UNTESTED until run on NVIDIA
// hardware (see docs/gpu-design.md validation gates).

/*
#cgo LDFLAGS: -ldl
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef uintptr_t CUdeviceptr;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef int nvrtcResult;
typedef void *nvrtcProgram;

static void *ll_libcuda, *ll_libnvrtc;
static char ll_load_err[256];

#define LL_SYM(lib, name) static void *p_##name;
LL_SYM(cuda, cuInit) LL_SYM(cuda, cuDeviceGetCount) LL_SYM(cuda, cuDeviceGet)
LL_SYM(cuda, cuDeviceGetName) LL_SYM(cuda, cuDeviceTotalMem)
LL_SYM(cuda, cuDeviceGetAttribute) LL_SYM(cuda, cuCtxCreate)
LL_SYM(cuda, cuCtxDestroy) LL_SYM(cuda, cuCtxSetCurrent)
LL_SYM(cuda, cuMemAlloc) LL_SYM(cuda, cuMemFree)
LL_SYM(cuda, cuMemcpyHtoD) LL_SYM(cuda, cuMemcpyDtoH)
LL_SYM(cuda, cuModuleLoadData) LL_SYM(cuda, cuModuleUnload)
LL_SYM(cuda, cuModuleGetFunction) LL_SYM(cuda, cuLaunchKernel)
LL_SYM(cuda, cuCtxSynchronize) LL_SYM(cuda, cuGetErrorString)
LL_SYM(nvrtc, nvrtcCreateProgram) LL_SYM(nvrtc, nvrtcDestroyProgram)
LL_SYM(nvrtc, nvrtcCompileProgram) LL_SYM(nvrtc, nvrtcGetPTXSize)
LL_SYM(nvrtc, nvrtcGetPTX) LL_SYM(nvrtc, nvrtcGetProgramLogSize)
LL_SYM(nvrtc, nvrtcGetProgramLog)

static void ll_set_err(char *err, int cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg);
}

static void ll_load_once(void) {
    const char *cuda_names[] = {"libcuda.so.1", "libcuda.so", NULL};
    for (int i = 0; cuda_names[i] && !ll_libcuda; i++)
        ll_libcuda = dlopen(cuda_names[i], RTLD_NOW | RTLD_GLOBAL);
    if (!ll_libcuda) {
        snprintf(ll_load_err, sizeof ll_load_err,
                 "libcuda.so.1 not found (no NVIDIA driver installed)");
        return;
    }
    const char *nvrtc_names[] = {"libnvrtc.so", "libnvrtc.so.13",
        "libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so.11", NULL};
    for (int i = 0; nvrtc_names[i] && !ll_libnvrtc; i++)
        ll_libnvrtc = dlopen(nvrtc_names[i], RTLD_NOW | RTLD_GLOBAL);
    if (!ll_libnvrtc) {
        snprintf(ll_load_err, sizeof ll_load_err,
                 "libnvrtc not found (install the CUDA toolkit runtime; "
                 "kernels are JIT-compiled from embedded source)");
        return;
    }
#define LL_RESOLVE(lib, name) do { \
        p_##name = dlsym(lib, #name); \
        if (!p_##name) { snprintf(ll_load_err, sizeof ll_load_err, \
            "missing symbol " #name); return; } } while (0)
    LL_RESOLVE(ll_libcuda, cuInit);
    LL_RESOLVE(ll_libcuda, cuDeviceGetCount);
    LL_RESOLVE(ll_libcuda, cuDeviceGet);
    LL_RESOLVE(ll_libcuda, cuDeviceGetName);
    // cuDeviceTotalMem is the v2 entry in modern drivers; accept both.
    p_cuDeviceTotalMem = dlsym(ll_libcuda, "cuDeviceTotalMem_v2");
    if (!p_cuDeviceTotalMem) p_cuDeviceTotalMem = dlsym(ll_libcuda, "cuDeviceTotalMem");
    if (!p_cuDeviceTotalMem) { snprintf(ll_load_err, sizeof ll_load_err, "missing cuDeviceTotalMem"); return; }
    LL_RESOLVE(ll_libcuda, cuDeviceGetAttribute);
    p_cuCtxCreate = dlsym(ll_libcuda, "cuCtxCreate_v2");
    if (!p_cuCtxCreate) p_cuCtxCreate = dlsym(ll_libcuda, "cuCtxCreate");
    if (!p_cuCtxCreate) { snprintf(ll_load_err, sizeof ll_load_err, "missing cuCtxCreate"); return; }
    LL_RESOLVE(ll_libcuda, cuCtxDestroy);
    LL_RESOLVE(ll_libcuda, cuCtxSetCurrent);
    p_cuMemAlloc = dlsym(ll_libcuda, "cuMemAlloc_v2");
    if (!p_cuMemAlloc) p_cuMemAlloc = dlsym(ll_libcuda, "cuMemAlloc");
    if (!p_cuMemAlloc) { snprintf(ll_load_err, sizeof ll_load_err, "missing cuMemAlloc"); return; }
    p_cuMemFree = dlsym(ll_libcuda, "cuMemFree_v2");
    if (!p_cuMemFree) p_cuMemFree = dlsym(ll_libcuda, "cuMemFree");
    if (!p_cuMemFree) { snprintf(ll_load_err, sizeof ll_load_err, "missing cuMemFree"); return; }
    p_cuMemcpyHtoD = dlsym(ll_libcuda, "cuMemcpyHtoD_v2");
    if (!p_cuMemcpyHtoD) p_cuMemcpyHtoD = dlsym(ll_libcuda, "cuMemcpyHtoD");
    if (!p_cuMemcpyHtoD) { snprintf(ll_load_err, sizeof ll_load_err, "missing cuMemcpyHtoD"); return; }
    p_cuMemcpyDtoH = dlsym(ll_libcuda, "cuMemcpyDtoH_v2");
    if (!p_cuMemcpyDtoH) p_cuMemcpyDtoH = dlsym(ll_libcuda, "cuMemcpyDtoH");
    if (!p_cuMemcpyDtoH) { snprintf(ll_load_err, sizeof ll_load_err, "missing cuMemcpyDtoH"); return; }
    LL_RESOLVE(ll_libcuda, cuModuleLoadData);
    LL_RESOLVE(ll_libcuda, cuModuleUnload);
    LL_RESOLVE(ll_libcuda, cuModuleGetFunction);
    LL_RESOLVE(ll_libcuda, cuLaunchKernel);
    LL_RESOLVE(ll_libcuda, cuCtxSynchronize);
    p_cuGetErrorString = dlsym(ll_libcuda, "cuGetErrorString"); // optional
    LL_RESOLVE(ll_libnvrtc, nvrtcCreateProgram);
    LL_RESOLVE(ll_libnvrtc, nvrtcDestroyProgram);
    LL_RESOLVE(ll_libnvrtc, nvrtcCompileProgram);
    LL_RESOLVE(ll_libnvrtc, nvrtcGetPTXSize);
    LL_RESOLVE(ll_libnvrtc, nvrtcGetPTX);
    LL_RESOLVE(ll_libnvrtc, nvrtcGetProgramLogSize);
    LL_RESOLVE(ll_libnvrtc, nvrtcGetProgramLog);
#undef LL_RESOLVE
}

static int ll_loaded(char *err, int cap) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, ll_load_once);
    if (ll_load_err[0]) { ll_set_err(err, cap, ll_load_err); return 0; }
    return 1;
}

static int ll_cu_check(CUresult r, const char *what, char *err, int cap) {
    if (r == 0) return 1;
    const char *msg = NULL;
    if (p_cuGetErrorString)
        ((CUresult (*)(CUresult, const char **))p_cuGetErrorString)(r, &msg);
    if (err && cap > 0)
        snprintf(err, cap, "%s failed: %s (%d)", what, msg ? msg : "CUDA error", r);
    return 0;
}

#define LL_CU(name, ...) ((CUresult (*)())p_##name)(__VA_ARGS__)

// Returns 1 when a CUDA device is usable; detail in name/total/err.
static int ll_cuda_probe(char *name, int name_cap,
                         unsigned long long *total, char *err, int cap) {
    if (!ll_loaded(err, cap)) return 0;
    if (!ll_cu_check(LL_CU(cuInit, 0), "cuInit", err, cap)) return 0;
    int count = 0;
    if (!ll_cu_check(LL_CU(cuDeviceGetCount, &count), "cuDeviceGetCount", err, cap))
        return 0;
    if (count <= 0) { ll_set_err(err, cap, "no CUDA devices"); return 0; }
    CUdevice dev = 0;
    if (!ll_cu_check(LL_CU(cuDeviceGet, &dev, 0), "cuDeviceGet", err, cap)) return 0;
    if (name && name_cap > 0) {
        name[0] = 0;
        LL_CU(cuDeviceGetName, name, name_cap, dev);
    }
    size_t bytes = 0;
    if (total && LL_CU(cuDeviceTotalMem, &bytes, dev) == 0) *total = bytes;
    return 1;
}

typedef struct {
    CUcontext ctx;
    CUmodule module;
} ll_cuda_handle;

static void *ll_cuda_create(const char *source, char *err, int cap) {
    if (!ll_loaded(err, cap)) return NULL;
    if (!ll_cu_check(LL_CU(cuInit, 0), "cuInit", err, cap)) return NULL;
    CUdevice dev = 0;
    if (!ll_cu_check(LL_CU(cuDeviceGet, &dev, 0), "cuDeviceGet", err, cap))
        return NULL;
    int major = 0, minor = 0;
    LL_CU(cuDeviceGetAttribute, &major, 75, dev); // COMPUTE_CAPABILITY_MAJOR
    LL_CU(cuDeviceGetAttribute, &minor, 76, dev); // COMPUTE_CAPABILITY_MINOR
    ll_cuda_handle *h = calloc(1, sizeof *h);
    if (!h) { ll_set_err(err, cap, "out of memory"); return NULL; }
    if (!ll_cu_check(LL_CU(cuCtxCreate, &h->ctx, 0, dev), "cuCtxCreate", err, cap)) {
        free(h); return NULL;
    }
    nvrtcProgram prog = NULL;
    nvrtcResult nr = ((nvrtcResult (*)(nvrtcProgram *, const char *, const char *,
                                       int, const char **, const char **))
                      p_nvrtcCreateProgram)(&prog, source, "kernels.cu", 0, NULL, NULL);
    if (nr != 0) {
        ll_set_err(err, cap, "nvrtcCreateProgram failed");
        LL_CU(cuCtxDestroy, h->ctx); free(h); return NULL;
    }
    char arch[64];
    snprintf(arch, sizeof arch, "--gpu-architecture=compute_%d%d", major, minor);
    const char *opts[] = {arch, "--std=c++14"};
    nr = ((nvrtcResult (*)(nvrtcProgram, int, const char **))
          p_nvrtcCompileProgram)(prog, 2, opts);
    if (nr != 0) {
        size_t log_size = 0;
        ((nvrtcResult (*)(nvrtcProgram, size_t *))p_nvrtcGetProgramLogSize)(prog, &log_size);
        char *log = malloc(log_size + 1);
        if (log) {
            ((nvrtcResult (*)(nvrtcProgram, char *))p_nvrtcGetProgramLog)(prog, log);
            log[log_size] = 0;
            if (err && cap > 0) snprintf(err, cap, "NVRTC compile failed: %.400s", log);
            free(log);
        } else ll_set_err(err, cap, "NVRTC compile failed");
        ((nvrtcResult (*)(nvrtcProgram *))p_nvrtcDestroyProgram)(&prog);
        LL_CU(cuCtxDestroy, h->ctx); free(h); return NULL;
    }
    size_t ptx_size = 0;
    ((nvrtcResult (*)(nvrtcProgram, size_t *))p_nvrtcGetPTXSize)(prog, &ptx_size);
    char *ptx = malloc(ptx_size);
    ((nvrtcResult (*)(nvrtcProgram, char *))p_nvrtcGetPTX)(prog, ptx);
    ((nvrtcResult (*)(nvrtcProgram *))p_nvrtcDestroyProgram)(&prog);
    CUresult r = LL_CU(cuModuleLoadData, &h->module, ptx);
    free(ptx);
    if (!ll_cu_check(r, "cuModuleLoadData", err, cap)) {
        LL_CU(cuCtxDestroy, h->ctx); free(h); return NULL;
    }
    return h;
}

static int ll_cuda_run(void *vh, const char *kernel,
                       const unsigned char *a, size_t a_bytes,
                       const float *b, size_t b_count,
                       float *out, size_t out_count,
                       const unsigned char *params,
                       unsigned int grid_x, unsigned int grid_y,
                       char *err, int cap) {
    ll_cuda_handle *h = vh;
    if (!ll_cu_check(LL_CU(cuCtxSetCurrent, h->ctx), "cuCtxSetCurrent", err, cap))
        return 0;
    CUfunction fn = NULL;
    if (!ll_cu_check(LL_CU(cuModuleGetFunction, &fn, h->module, kernel),
                     "cuModuleGetFunction", err, cap)) return 0;
    CUdeviceptr d_a = 0, d_b = 0, d_out = 0;
    int ok = 0;
    if (!ll_cu_check(LL_CU(cuMemAlloc, &d_a, a_bytes ? a_bytes : 4), "cuMemAlloc A", err, cap)) goto done;
    if (!ll_cu_check(LL_CU(cuMemAlloc, &d_b, b_count * 4), "cuMemAlloc B", err, cap)) goto done;
    if (!ll_cu_check(LL_CU(cuMemAlloc, &d_out, out_count * 4), "cuMemAlloc out", err, cap)) goto done;
    if (a_bytes && !ll_cu_check(LL_CU(cuMemcpyHtoD, d_a, a, a_bytes), "cuMemcpyHtoD A", err, cap)) goto done;
    if (!ll_cu_check(LL_CU(cuMemcpyHtoD, d_b, b, b_count * 4), "cuMemcpyHtoD B", err, cap)) goto done;
    {
        unsigned char params_copy[48];
        memcpy(params_copy, params, 48);
        void *args[] = {&d_a, &d_b, &d_out, params_copy};
        if (!ll_cu_check(((CUresult (*)(CUfunction, unsigned, unsigned, unsigned,
                                        unsigned, unsigned, unsigned, unsigned,
                                        CUstream, void **, void **))p_cuLaunchKernel)(
                             fn, grid_x, grid_y, 1, 256, 1, 1, 0, NULL, args, NULL),
                         "cuLaunchKernel", err, cap)) goto done;
    }
    if (!ll_cu_check(LL_CU(cuCtxSynchronize), "cuCtxSynchronize", err, cap)) goto done;
    if (!ll_cu_check(LL_CU(cuMemcpyDtoH, out, d_out, out_count * 4), "cuMemcpyDtoH", err, cap)) goto done;
    ok = 1;
done:
    if (d_a) LL_CU(cuMemFree, d_a);
    if (d_b) LL_CU(cuMemFree, d_b);
    if (d_out) LL_CU(cuMemFree, d_out);
    return ok;
}

static void ll_cuda_destroy(void *vh) {
    ll_cuda_handle *h = vh;
    if (!h) return;
    LL_CU(cuCtxSetCurrent, h->ctx);
    if (h->module) LL_CU(cuModuleUnload, h->module);
    if (h->ctx) LL_CU(cuCtxDestroy, h->ctx);
    free(h);
}
*/
import "C"

import (
	"fmt"
	"unsafe"
)

func init() {
	registerCompiled(KindCUDA, nativeFactory{
		probe: func() (bool, string) {
			name := make([]byte, 128)
			errBuf := make([]byte, 512)
			var total C.ulonglong
			ok := C.ll_cuda_probe((*C.char)(unsafe.Pointer(&name[0])), C.int(len(name)),
				&total, (*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
			if ok == 0 {
				return false, cstrCUDA(errBuf)
			}
			return true, fmt.Sprintf("%s, %d MiB VRAM (driver+NVRTC present; execution untested until hardware run)",
				cstrCUDA(name), uint64(total)>>20)
		},
		create: func() (runner, error) {
			src, _ := Source(KindCUDA)
			csrc := C.CString(src)
			defer C.free(unsafe.Pointer(csrc))
			errBuf := make([]byte, 1024)
			h := C.ll_cuda_create(csrc, (*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
			if h == nil {
				return nil, fmt.Errorf("%w: cuda: %s", ErrNotAvailable, cstrCUDA(errBuf))
			}
			return &cudaRunner{h: h}, nil
		},
	})
}

type cudaRunner struct{ h unsafe.Pointer }

func (r *cudaRunner) run(kernel string, a []byte, b, out []float32, p Params, gridX, gridY uint32) error {
	ck := C.CString(kernel)
	defer C.free(unsafe.Pointer(ck))
	params := p.MarshalBinary()
	errBuf := make([]byte, 512)
	var aPtr *C.uchar
	if len(a) > 0 {
		aPtr = (*C.uchar)(unsafe.Pointer(&a[0]))
	}
	ok := C.ll_cuda_run(r.h, ck, aPtr, C.size_t(len(a)),
		(*C.float)(unsafe.Pointer(&b[0])), C.size_t(len(b)),
		(*C.float)(unsafe.Pointer(&out[0])), C.size_t(len(out)),
		(*C.uchar)(unsafe.Pointer(&params[0])),
		C.uint(gridX), C.uint(gridY),
		(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
	if ok == 0 {
		return fmt.Errorf("gpu: cuda %s: %s", kernel, cstrCUDA(errBuf))
	}
	return nil
}

func (r *cudaRunner) close() error {
	C.ll_cuda_destroy(r.h)
	r.h = nil
	return nil
}

// cstr reads a NUL-terminated C string from a Go byte buffer.
func cstrCUDA(buf []byte) string {
	for i, c := range buf {
		if c == 0 {
			return string(buf[:i])
		}
	}
	return string(buf)
}
