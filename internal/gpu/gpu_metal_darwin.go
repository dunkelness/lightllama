//go:build darwin && cgo && lightllama_metal

package gpu

// Metal host binding (darwin, cgo, -tags lightllama_metal).
//
// The embedded MSL source is compiled at runtime by the Metal
// framework (newLibraryWithSource), so no offline metallib compilation
// is needed. The macOS SDK and clang (Command Line Tools) are required.
// The Objective-C implementation is in metal_host_darwin.m; the cgo
// preamble is deliberately pure C so cgo can compile its wrappers.
// Buffers use shared storage (unified memory on Apple Silicon).
// Resident weight buffers (ll_metal_upload) are kept in the handle
// across launches so decode does not re-upload a matrix per token;
// the Go side owns the budget/LRU policy (cmd/lightllama
// gpu_dispatch.go), this shim only owns the MTLBuffer lifetime.
//
// Memory management is manual (no ARC in cgo): every +1 object
// (MTLCreateSystemDefaultDevice, newLibrary/newFunction/newPipeline/
// newCommandQueue/newBuffer, alloc/init) is released exactly once.
// The previous revision leaked the per-launch buffers, which would
// have grown without bound over a decode loop.
//
// UNTESTED: written on a Linux VM with no Mac/M1 available. It has
// not been compiled against the macOS SDK nor run on hardware; the
// first M1 session must build it, run `lightllama gpu-selftest` and
// the package tests, and diff every op against the CPU reference
// before any GPU claim (docs/metal-m1.md). The ObjC below is
// syntax-checked on Linux against mock Metal/Foundation headers
// (scripts/metal-syntax-check.sh); that proves neither SDK
// compilation nor execution.

/*
#cgo darwin LDFLAGS: -framework Metal -framework Foundation
#include <stdlib.h>
#include "metal_host.h"
*/
import "C"

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"unsafe"
)

func init() {
	registerCompiled(KindMetal, nativeFactory{
		resident: true,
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
			baseNames:=KernelNamesFor(KindMetal)
			// The runtime compiler may return multiple shader diagnostics.
			errBuf := make([]byte, 16384)
			const legacy = "#define LL_METAL_DISABLE_SIMD_REDUCE 1\n"
			create := func(source string,names []string) unsafe.Pointer {
				clear(errBuf)
				csrc := C.CString(source)
				defer C.free(unsafe.Pointer(csrc))
				cnames:=C.CString(strings.Join(names,","))
				defer C.free(unsafe.Pointer(cnames))
				return C.ll_metal_create(csrc, cnames,
					(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
			}
			useSIMD := os.Getenv("LIGHTLLAMA_METAL_SIMD_REDUCE") != "0"
			if !useSIMD {
				src = legacy + src
			}
			var h unsafe.Pointer
			rows:=os.Getenv("LIGHTLLAMA_METAL_SIMD_ROWS")
			if useSIMD && (rows=="1" || rows=="force") {
				fastNames:=append([]string(nil),baseNames...)
				for _,name:=range []string{"ll_matvec_iq1_s_simdrows","ll_matvec_iq3_s_simdrows","ll_matvec_iq2_xxs_simdrows","ll_matvec_iq2_xs_simdrows","ll_matvec_iq2_s_simdrows","ll_matvec_iq3_xxs_simdrows","ll_matvec_iq1_m_simdrows","ll_matvec_iq4_xs_simdrows","ll_matvec_q5_k_simdrows","ll_matvec_bf16_simdrows","ll_matvec_q4_k_simdrows"} {fastNames=append(fastNames,name)}
				groupRows := os.Getenv("LIGHTLLAMA_METAL_SIMD_GROUP_ROWS")
                if groupRows != "2" && groupRows != "4" && groupRows != "8" {
                    groupRows = "8"
                }
                extended := os.Getenv("LIGHTLLAMA_METAL_SIMD_EXTENDED") == "1"
                if extended {
                    fastNames = append(fastNames, "ll_matvec_f32_simdrows", "ll_matvec_f16_simdrows",
                        "ll_matvec_iq4_nl_simdrows", "ll_matvec_q4_0_simdrows", "ll_matvec_q8_0_simdrows", "ll_matvec_q6_k_simdrows")
                }
                h=create("#define LL_METAL_SIMD_ROWS 1\n#define LL_METAL_SIMD_GROUP_ROWS "+groupRows+"\n"+src,fastNames)
                if h!=nil {fmt.Fprintf(os.Stderr,"metal: experimental %s-row SIMD kernels enabled (extended=%t)\n",groupRows,extended)} else {
					fmt.Fprintln(os.Stderr,"metal: SIMD-row initialization failed; using standard kernels:",cstrMetal(errBuf))
				}
			}
			if h==nil {h=create(src,baseNames)}
			if h == nil && useSIMD && (strings.Contains(cstrMetal(errBuf), "MSL compile failed") || strings.Contains(cstrMetal(errBuf), "pipeline ")) {
				fastErr := cstrMetal(errBuf)
				h = create(legacy + src,baseNames)
				if h != nil {
					fmt.Fprintln(os.Stderr, "metal: SIMD reduction initialization failed; using compatible reduction")
				} else {
					return nil, fmt.Errorf("%w: metal: SIMD: %s; compatible: %s", ErrNotAvailable, fastErr, cstrMetal(errBuf))
				}
			}
			if h == nil {
				return nil, fmt.Errorf("%w: metal: %s", ErrNotAvailable, cstrMetal(errBuf))
			}
			return &metalRunner{h: h}, nil
		},
	})
}

type metalRunner struct{
 h unsafe.Pointer
 sharedPins map[uint64]*runtime.Pinner // protected by nativeBackend.mu; all commands synchronous
}
// Kernel names are a finite internal set (<64 bytes). A stack buffer
// replaces a C.CString malloc/free pair on every command; nil means
// the name cannot be represented and the caller must refuse.
func metalKernelName(name string, buf *[64]byte) *C.char {
	if len(name) == 0 || len(name) >= len(buf) {
		return nil
	}
	copy(buf[:], name)
	return (*C.char)(unsafe.Pointer(&buf[0]))
}

func (r *metalRunner) uploadSharedResident(a []byte)(uint64,error){
 n:=sharedPageLength(a,os.Getpagesize())
 if n==0{return 0,fmt.Errorf("gpu: shared weights need complete aligned pages")}
 pin:=new(runtime.Pinner)
 pin.Pin(&a[0])
 id:=uint64(C.ll_metal_upload_shared(r.h,unsafe.Pointer(&a[0]),C.size_t(n)))
 if id==0 {pin.Unpin();return 0,fmt.Errorf("gpu: Metal rejected shared pages")}
 if r.sharedPins==nil {r.sharedPins=make(map[uint64]*runtime.Pinner)}
 r.sharedPins[id]=pin
 return id,nil
}

func (r *metalRunner) run(kernel string, a []byte, b, out []float32, p Params, gridX, gridY uint32) error {
	if len(b) == 0 || len(out) == 0 {
		return fmt.Errorf("gpu: metal %s: empty b/out (%d/%d)", kernel, len(b), len(out))
	}
	var nameBuf [64]byte
	ck := metalKernelName(kernel, &nameBuf)
	if ck == nil {
		return ErrUnsupported
	}
	params := p.MarshalBinary()
	var errBuf [512]byte
	var aPtr *C.uchar
	if len(a) > 0 {
		aPtr = (*C.uchar)(unsafe.Pointer(&a[0]))
	}
	ok := C.ll_metal_run(r.h, ck, aPtr, C.size_t(len(a)),
		(*C.float)(unsafe.Pointer(&b[0])), C.size_t(len(b)),
		(*C.float)(unsafe.Pointer(&out[0])), C.size_t(len(out)),
		(*C.uchar)(unsafe.Pointer(&params[0])), C.int(ParamsBytes),
		C.uint(gridX), C.uint(gridY),
		(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
	if ok == 0 {
		return fmt.Errorf("gpu: metal %s: %s", kernel, cstrMetal(errBuf[:]))
	}
	return nil
}

func (r *metalRunner) uploadResident(a []byte) (uint64, error) {
	if len(a) == 0 {
		return 0, fmt.Errorf("gpu: metal upload: empty weights")
	}
	var errBuf [512]byte
	id := C.ll_metal_upload(r.h, (*C.uchar)(unsafe.Pointer(&a[0])),
		C.size_t(len(a)),
		(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
	if id == 0 {
		return 0, fmt.Errorf("gpu: metal upload: %s", cstrMetal(errBuf[:]))
	}
	return uint64(id), nil
}

func (r *metalRunner) runResident(id uint64, kernel string, b, out []float32, p Params, gridX, gridY uint32) error {
	if len(b) == 0 || len(out) == 0 {
		return fmt.Errorf("gpu: metal %s: empty b/out (%d/%d)", kernel, len(b), len(out))
	}
	var nameBuf [64]byte
	ck := metalKernelName(kernel, &nameBuf)
	if ck == nil {
		return ErrUnsupported
	}
	params := p.MarshalBinary()
	var errBuf [512]byte
	ok := C.ll_metal_run_resident(r.h, C.ulonglong(id), ck,
		(*C.float)(unsafe.Pointer(&b[0])), C.size_t(len(b)),
		(*C.float)(unsafe.Pointer(&out[0])), C.size_t(len(out)),
		(*C.uchar)(unsafe.Pointer(&params[0])), C.int(ParamsBytes),
		C.uint(gridX), C.uint(gridY),
		(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
	if ok == 0 {
		return fmt.Errorf("gpu: metal %s (resident %d): %s", kernel, id, cstrMetal(errBuf[:]))
	}
	return nil
}

// Each grouped operation passes only C-compatible scalars and
// temporary primitive arrays, and returns after command completion.
// No Go pointer is retained by a Metal object.
func (r *metalRunner) runResidentBatch(ids []uint64, kernel string, params []Params, x, out []float32) error {
	if len(ids) == 0 || len(ids) != len(params) || len(x) == 0 || len(out) == 0 {
		return ErrUnsupported
	}
	if len(ids) > 64 {
		return ErrUnsupported
	}
	var nameBuf [64]byte
	ck := metalKernelName(kernel, &nameBuf)
	if ck == nil {
		return ErrUnsupported
	}
	var packed [64 * ParamsBytes]byte
	var rows [64]uint32
	for i, p := range params {
		raw := p.MarshalBinary()
		copy(packed[i*ParamsBytes:], raw[:])
		rows[i] = p.Rows
	}
	var errBuf [512]byte
	ok := C.ll_metal_run_batch(r.h, ck, 0, (*C.ulonglong)(unsafe.Pointer(&ids[0])),
		(*C.uint)(unsafe.Pointer(&rows[0])), (*C.uchar)(unsafe.Pointer(&packed[0])), C.int(len(ids)),
		(*C.float)(unsafe.Pointer(&x[0])), C.size_t(len(x)),
		(*C.float)(unsafe.Pointer(&out[0])), C.size_t(len(out)),
		(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
	if ok == 0 {
		return fmt.Errorf("gpu: metal grouped matvec: %s", cstrMetal(errBuf[:]))
	}
	return nil
}


func (r *metalRunner) runResidentMixed(ids []uint64,kernels []string,params []Params,x,out []float32) error {
 if len(ids)<2 || len(ids)>64 || len(ids)!=len(params) || len(ids)!=len(kernels) || len(x)==0 || len(out)==0{return ErrUnsupported}
 const stride=64
 var names [64*stride]byte
 var packed [64*ParamsBytes]byte;var rows [64]uint32
 for i,p:=range params {
  if len(kernels[i])==0 || len(kernels[i])>=stride{return ErrUnsupported}
  copy(names[i*stride:],kernels[i]);raw:=p.MarshalBinary();copy(packed[i*ParamsBytes:],raw[:]);rows[i]=p.Rows
 }
 var errBuf [512]byte
 ok:=C.ll_metal_run_batch(r.h,(*C.char)(unsafe.Pointer(&names[0])),C.int(stride),(*C.ulonglong)(unsafe.Pointer(&ids[0])),
  (*C.uint)(unsafe.Pointer(&rows[0])),(*C.uchar)(unsafe.Pointer(&packed[0])),C.int(len(ids)),
  (*C.float)(unsafe.Pointer(&x[0])),C.size_t(len(x)),(*C.float)(unsafe.Pointer(&out[0])),C.size_t(len(out)),
  (*C.char)(unsafe.Pointer(&errBuf[0])),C.int(len(errBuf)))
 if ok==0{return fmt.Errorf("gpu: metal mixed projections: %s",cstrMetal(errBuf[:]))}
 return nil
}

func (r *metalRunner) runResidentProjectionMulti(ids []uint64,kernels []string,params []Params,x,out []float32,positions int) error {
 if len(ids)<2 || len(ids)>8 || len(ids)!=len(kernels) || len(ids)!=len(params) || len(x)==0 || len(out)==0{return ErrUnsupported}
 const stride=64
 var names [8*stride]byte
 var packed [8*ParamsBytes]byte
 var rows [8]uint32
 for i,p:=range params {
  if len(kernels[i])==0 || len(kernels[i])>=stride{return ErrUnsupported}
  copy(names[i*stride:],kernels[i]);raw:=p.MarshalBinary();copy(packed[i*ParamsBytes:],raw[:]);rows[i]=p.Rows
 }
 var errBuf [512]byte
 ok:=C.ll_metal_run_projection_multi(r.h,(*C.char)(unsafe.Pointer(&names[0])),(*C.ulonglong)(unsafe.Pointer(&ids[0])),
  (*C.uint)(unsafe.Pointer(&rows[0])),(*C.uchar)(unsafe.Pointer(&packed[0])),C.int(len(ids)),C.int(positions),
  (*C.float)(unsafe.Pointer(&x[0])),C.size_t(len(x)),(*C.float)(unsafe.Pointer(&out[0])),C.size_t(len(out)),
  (*C.char)(unsafe.Pointer(&errBuf[0])),C.int(len(errBuf)))
 if ok==0{return fmt.Errorf("gpu: metal multi-projection: %s",cstrMetal(errBuf[:]))}
 return nil
}

func (r *metalRunner) runResidentFFN(ids [3]uint64, kernels [3]string, params [3]Params, silu Params, x, out []float32) error {
	if len(x) == 0 || len(out) == 0 {
		return ErrUnsupported
	}
	var nameBufs [3][64]byte
	g := metalKernelName(kernels[0], &nameBufs[0])
	u := metalKernelName(kernels[1], &nameBufs[1])
	d := metalKernelName(kernels[2], &nameBufs[2])
	if g == nil || u == nil || d == nil {
		return ErrUnsupported
	}
	var packed [4 * ParamsBytes]byte
	for i, p := range []Params{params[0], params[1], silu, params[2]} {
		raw := p.MarshalBinary()
		copy(packed[i*ParamsBytes:], raw[:])
	}
	var errBuf [512]byte
	ok := C.ll_metal_run_ffn(r.h, C.ulonglong(ids[0]), C.ulonglong(ids[1]), C.ulonglong(ids[2]),
		g, u, d, (*C.uchar)(unsafe.Pointer(&packed[0])), C.uint(params[0].Rows),
		(*C.float)(unsafe.Pointer(&x[0])), C.size_t(len(x)),
		(*C.float)(unsafe.Pointer(&out[0])), C.size_t(len(out)),
		(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
	if ok == 0 {
		return fmt.Errorf("gpu: metal fused FFN: %s", cstrMetal(errBuf[:]))
	}
	return nil
}

func (r *metalRunner) gpuCommandNanoseconds() uint64 {
	return uint64(C.ll_metal_gpu_ns(r.h))
}

func (r *metalRunner) runResidentHC(ids [2]uint64,kernels [2]string,params [3]Params,x,gate,inject []float32)error{
 if len(x)==0||len(gate)==0{return ErrUnsupported}
 var names [128]byte
 for i,k:=range kernels{if len(k)==0||len(k)>=64{return ErrUnsupported};copy(names[i*64:],k)}
 var packed [3*ParamsBytes]byte
 for i,p:=range params{raw:=p.MarshalBinary();copy(packed[i*ParamsBytes:],raw[:])}
 var tail *C.float
 if len(inject)>0{tail=(*C.float)(unsafe.Pointer(&inject[0]))}
 var errBuf [512]byte
 ok:=C.ll_metal_run_hc(r.h,(*C.ulonglong)(unsafe.Pointer(&ids[0])),(*C.char)(unsafe.Pointer(&names[0])),
 (*C.uchar)(unsafe.Pointer(&packed[0])),C.uint(params[0].Rows),C.uint(params[1].Rows),
 (*C.float)(unsafe.Pointer(&x[0])),C.size_t(len(x)),(*C.float)(unsafe.Pointer(&gate[0])),C.size_t(len(gate)),tail,C.size_t(len(inject)),
 (*C.char)(unsafe.Pointer(&errBuf[0])),C.int(len(errBuf)))
 if ok==0{return fmt.Errorf("gpu: HC mix: %s",cstrMetal(errBuf[:]))};return nil
}

func (r *metalRunner) runResidentHCMulti(ids [2]uint64,kernels [2]string,params [3]Params,x,gate,inject []float32,positions int)error{
 if len(x)==0||len(gate)==0{return ErrUnsupported}
 var names [128]byte
 for i,k:=range kernels{if len(k)==0||len(k)>=64{return ErrUnsupported};copy(names[i*64:],k)}
 var packed [3*ParamsBytes]byte
 for i,p:=range params{raw:=p.MarshalBinary();copy(packed[i*ParamsBytes:],raw[:])}
 var tail *C.float
 if len(inject)>0{tail=(*C.float)(unsafe.Pointer(&inject[0]))}
 var errBuf [512]byte
 ok:=C.ll_metal_run_hc_multi(r.h,(*C.ulonglong)(unsafe.Pointer(&ids[0])),(*C.char)(unsafe.Pointer(&names[0])),
 (*C.uchar)(unsafe.Pointer(&packed[0])),C.uint(params[0].Rows),C.uint(params[1].Rows),
 (*C.float)(unsafe.Pointer(&x[0])),C.size_t(len(x)),(*C.float)(unsafe.Pointer(&gate[0])),C.size_t(len(gate)),tail,C.size_t(len(inject)),C.int(positions),
 (*C.char)(unsafe.Pointer(&errBuf[0])),C.int(len(errBuf)))
 if ok==0{return fmt.Errorf("gpu: HC mix: %s",cstrMetal(errBuf[:]))};return nil
}

func (r *metalRunner) runResidentMixedMoE(ids []uint64,kernels []string,params []Params,silus []Params,x,out []float32,distinct bool) error {
 n:=len(ids)/3
 limit:=9;if distinct{limit=16}
 if n<1||n>limit||len(ids)!=3*n||len(kernels)!=len(ids)||len(params)!=len(ids)||len(silus)!=n||len(x)==0||len(out)==0{return ErrUnsupported}
 var names [48*64]byte
 var packed [16*4*ParamsBytes]byte
 var widths [16]uint32
 for i:=0;i<n;i++{
  widths[i]=params[3*i].Rows
  for j:=0;j<3;j++{k:=kernels[3*i+j];if len(k)==0||len(k)>=64{return ErrUnsupported};copy(names[(3*i+j)*64:],k)}
  for j,p:=range []Params{params[3*i],params[3*i+1],silus[i],params[3*i+2]}{raw:=p.MarshalBinary();copy(packed[(4*i+j)*ParamsBytes:],raw[:])}
 }
 var errBuf [512]byte
 var separate C.int; if distinct {separate=1}
 ok:=C.ll_metal_run_mixed_moe(r.h,(*C.ulonglong)(unsafe.Pointer(&ids[0])),C.int(n),(*C.char)(unsafe.Pointer(&names[0])),
  (*C.uchar)(unsafe.Pointer(&packed[0])),(*C.uint)(unsafe.Pointer(&widths[0])),separate,(*C.float)(unsafe.Pointer(&x[0])),C.size_t(len(x)),
  (*C.float)(unsafe.Pointer(&out[0])),C.size_t(len(out)),(*C.char)(unsafe.Pointer(&errBuf[0])),C.int(len(errBuf)))
 if ok==0{return fmt.Errorf("gpu: mixed MoE: %s",cstrMetal(errBuf[:]))}
 return nil
}

func (r *metalRunner) runResidentMoE(ids []uint64, kernels [3]string, params []Params, silu Params, x, out []float32) error {
	count := len(ids)/3
	if count < 1 || count > 8 || len(params) != len(ids) || len(x) == 0 || len(out) == 0 {
		return ErrUnsupported
	}
	var nameBufs [3][64]byte
	g := metalKernelName(kernels[0], &nameBufs[0])
	u := metalKernelName(kernels[1], &nameBufs[1])
	d := metalKernelName(kernels[2], &nameBufs[2])
	if g == nil || u == nil || d == nil {
		return ErrUnsupported
	}
	var packed [8 * 4 * ParamsBytes]byte
	for i := 0; i < count; i++ {
		for j, p := range []Params{params[3*i], params[3*i+1], silu, params[3*i+2]} {
			raw := p.MarshalBinary()
			copy(packed[(4*i+j)*ParamsBytes:], raw[:])
		}
	}
	var errBuf [512]byte
	ok := C.ll_metal_run_moe(r.h, (*C.ulonglong)(unsafe.Pointer(&ids[0])), C.int(count),
		g, u, d, (*C.uchar)(unsafe.Pointer(&packed[0])), C.uint(params[0].Rows),
		(*C.float)(unsafe.Pointer(&x[0])), C.size_t(len(x)),
		(*C.float)(unsafe.Pointer(&out[0])), C.size_t(len(out)),
		(*C.char)(unsafe.Pointer(&errBuf[0])), C.int(len(errBuf)))
	if ok == 0 {
		return fmt.Errorf("gpu: metal grouped MoE: %s", cstrMetal(errBuf[:]))
	}
	return nil
}


func (r *metalRunner) runResidentFFNMulti(ids [3]uint64,kernels [3]string,params [3]Params,silu Params,x,out []float32,positions int) error {
 if positions<2 || positions>16 || len(x)==0 || len(out)==0{return ErrUnsupported}
 var nameBufs [3][64]byte
 g:=metalKernelName(kernels[0],&nameBufs[0]);u:=metalKernelName(kernels[1],&nameBufs[1]);d:=metalKernelName(kernels[2],&nameBufs[2])
 if g==nil||u==nil||d==nil{return ErrUnsupported}
 var packed [4*ParamsBytes]byte
 for i,p:=range []Params{params[0],params[1],silu,params[2]} {raw:=p.MarshalBinary();copy(packed[i*ParamsBytes:],raw[:])}
 var errBuf [512]byte
 ok:=C.ll_metal_run_ffn_multi(r.h,(*C.ulonglong)(unsafe.Pointer(&ids[0])),g,u,d,
  (*C.uchar)(unsafe.Pointer(&packed[0])),C.uint(params[0].Rows),C.uint(params[0].Cols),C.int(positions),
  (*C.float)(unsafe.Pointer(&x[0])),C.size_t(len(x)),(*C.float)(unsafe.Pointer(&out[0])),C.size_t(len(out)),
  (*C.char)(unsafe.Pointer(&errBuf[0])),C.int(len(errBuf)))
 if ok==0{return fmt.Errorf("gpu: metal multi-position FFN: %s",cstrMetal(errBuf[:]))}
 return nil
}

func (r *metalRunner) runResidentMulti(id uint64,kernel string,p Params,x,out []float32,positions int) error {
    if positions<2 || positions>16 || len(x)==0 || len(out)==0 {return ErrUnsupported}
    var nameBuf [64]byte
    k:=metalKernelName(kernel,&nameBuf);if k==nil{return ErrUnsupported}
    raw:=p.MarshalBinary();var errBuf [512]byte
    ok:=C.ll_metal_run_multi(r.h,C.ulonglong(id),k,(*C.uchar)(unsafe.Pointer(&raw[0])),
        C.uint(p.Rows),C.uint(p.Cols),C.int(positions),(*C.float)(unsafe.Pointer(&x[0])),
        C.size_t(len(x)),(*C.float)(unsafe.Pointer(&out[0])),C.size_t(len(out)),
        (*C.char)(unsafe.Pointer(&errBuf[0])),C.int(len(errBuf)))
    if ok==0 {return fmt.Errorf("gpu: metal multi-vector: %s",cstrMetal(errBuf[:]))}
    return nil
}

func (r *metalRunner) freeResident(id uint64) error {
	if r.h != nil {
		C.ll_metal_free_buffer(r.h, C.ulonglong(id))
	}
 if p:=r.sharedPins[id];p!=nil {delete(r.sharedPins,id);p.Unpin()}
	return nil
}

func (r *metalRunner) close() error {
	if r.h != nil {
		C.ll_metal_destroy(r.h)
		r.h = nil
	}
 for id,p:=range r.sharedPins {p.Unpin();delete(r.sharedPins,id)}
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
