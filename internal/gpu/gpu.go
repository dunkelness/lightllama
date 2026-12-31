// Package gpu is LightLlama's native GPU kernel layer: Metal, CUDA
// and Vulkan compute kernels for the decode hot ops, behind build
// tags, with an honest CPU reference and fallback.
//
// Honest state (2026-12-26, Linux VM with no GPU and no Mac):
//   - Kernel sources for all three stacks are embedded below
//     (shaders/) and share one params/buffer layout, pinned by tests.
//   - The CPU reference in reference.go implements the exact shader
//     semantics in Go and is validated against the engine's GGML
//     dequantizers; it is the correctness oracle for hardware runs.
//   - Native host bindings compile only with
//     -tags lightllama_metal|lightllama_cuda|lightllama_vulkan and
//     CGO_ENABLED=1 (Metal: darwin; CUDA/Vulkan: linux). The default
//     release build (CGO_ENABLED=0, no tags) contains no GPU code
//     paths and routes to CPU SIMD, saying so.
//   - No GPU execution has been proven yet: that needs an M1 (Metal),
//     an NVIDIA box (CUDA + NVRTC) or a Vulkan device (+ shaderc).
//     Available() probes the real driver/device and reports false
//     with the reason instead of pretending.
//   - Resident weights (UploadMatVecQ) exist for Metal (shared
//     MTLBuffer kept across launches, so decode does not re-upload a
//     matrix per token) and for the CPU reference; CUDA/Vulkan
//     bindings do not implement them yet and say ErrUnsupported.
//     The engine dispatches to a resident GPU matvec only on an
//     explicit LIGHTLLAMA_BACKEND=metal|cuda|vulkan request (auto
//     stays CPU until the M1 hardware gate in docs/metal-m1.md
//     passes), with per-call CPU fallback and counters.
package gpu

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
 "time"
)

// Kind identifies a compute stack.
type Kind string

const (
	KindCPU    Kind = "cpu"
	KindMetal  Kind = "metal"
	KindCUDA   Kind = "cuda"
	KindVulkan Kind = "vulkan"
)

// GGML tensor type ids covered by the GPU matvec kernels (same ids as
// GGUF headers / cmd/lightllama ggmlTypes).
const (
	TypeF32   uint32 = 0
	TypeF16   uint32 = 1
	TypeQ4_0  uint32 = 2
	TypeQ8_0  uint32 = 8
	TypeQ4_K  uint32 = 12
	TypeQ6_K  uint32 = 14
	TypeQ5_K uint32 = 13
	TypeBF16 uint32 = 30
	TypeIQ1_S uint32 = 19
	TypeIQ4_NL uint32 = 20
	TypeIQ3_S uint32 = 21
	TypeIQ2_XXS uint32 = 16
	TypeIQ2_XS uint32 = 17
	TypeIQ3_XXS uint32 = 18
	TypeIQ2_S uint32 = 22
	TypeIQ4_XS uint32 = 23
	TypeIQ1_M uint32 = 29
)

// Op codes; also written into Params.Op for the Vulkan single-entry
// shader. Values are part of the shader ABI: do not renumber.
const (
	OpMatVec  uint32 = 1
	OpRMSNorm uint32 = 2
	OpSoftmax uint32 = 3
	OpSiLUMul uint32 = 4
)

// ThreadsPerGroup is the fixed workgroup/block size every kernel is
// written for (one group per matvec row / norm / softmax).
const ThreadsPerGroup = 256

var (
	// ErrNotCompiled: the requested stack was not built into this
	// binary (missing build tag or CGO_ENABLED=0).
	ErrNotCompiled = errors.New("gpu: backend not compiled into this build")
	// ErrNotAvailable: compiled in, but no usable device/driver here.
	ErrNotAvailable = errors.New("gpu: backend not available on this machine")
	// ErrUnsupported: op/type/shape the kernels do not cover.
	ErrUnsupported = errors.New("gpu: unsupported op, type or shape")
)

// Caps are the conservative, spec-guaranteed dispatch limits used for
// planning; a real device may allow more, never less.
type Caps struct {
	MaxGridX, MaxGridY uint32
	ThreadsPerGroup    uint32
	SourceLanguage     string // "MSL" | "CUDA C++ (NVRTC)" | "GLSL (shaderc)"
	BuildTag           string
}

func (k Kind) Caps() Caps {
	switch k {
	case KindMetal:
		return Caps{65535, 65535, ThreadsPerGroup, "MSL", "lightllama_metal"}
	case KindCUDA:
		return Caps{2147483647, 65535, ThreadsPerGroup, "CUDA C++ (NVRTC)", "lightllama_cuda"}
	case KindVulkan:
		// Vulkan guarantees maxComputeWorkGroupCount >= 65535 per dim.
		return Caps{65535, 65535, ThreadsPerGroup, "GLSL (shaderc)", "lightllama_vulkan"}
	}
	return Caps{ThreadsPerGroup: ThreadsPerGroup}
}

// Params is the uniform/push-constant block shared by every kernel in
// every shader language. The byte layout is ABI: shaders declare the
// same fields in the same order (tests pin the layout token in each
// source and the golden bytes here).
//
//	rows@0 cols@4 blocks_per_row@8 op@12 eps@16 scale@20
//	row_stride_bytes@24 x_stride@28 out_stride@32 flags@36
//	reserved0@40 reserved1@44   (48 bytes total, little-endian)
//
// For matvec: rows/cols are the matrix shape, row_stride_bytes the
// encoded bytes per row. For elementwise ops rows==cols==n.
type Params struct {
	Rows, Cols, BlocksPerRow, Op              uint32
	Eps, Scale                                float32
	RowStrideBytes, XStride, OutStride, Flags uint32
}

const ParamsBytes = 48

func (p Params) MarshalBinary() [ParamsBytes]byte {
	var b [ParamsBytes]byte
	le := binary.LittleEndian
	le.PutUint32(b[0:], p.Rows)
	le.PutUint32(b[4:], p.Cols)
	le.PutUint32(b[8:], p.BlocksPerRow)
	le.PutUint32(b[12:], p.Op)
	le.PutUint32(b[16:], math.Float32bits(p.Eps))
	le.PutUint32(b[20:], math.Float32bits(p.Scale))
	le.PutUint32(b[24:], p.RowStrideBytes)
	le.PutUint32(b[28:], p.XStride)
	le.PutUint32(b[32:], p.OutStride)
	le.PutUint32(b[36:], p.Flags)
	return b
}

// LayoutToken is the exact comment every shader source must carry so
// a layout drift between Go and a shader fails tests, not hardware.
const LayoutToken = "layout: rows@0 cols@4 blocks_per_row@8 op@12 eps@16 scale@20 row_stride_bytes@24 x_stride@28 out_stride@32 flags@36 reserved0@40 reserved1@44"

// Block geometry per GGML type (elements, encoded bytes).
func blockGeometry(typ uint32) (elems, bytes int, ok bool) {
	switch typ {
	case TypeF32:
		return 1, 4, true
	case TypeF16, TypeBF16:
		return 1, 2, true
	case TypeQ4_0, TypeIQ4_NL:
		return 32, 18, true
	case TypeQ8_0:
		return 32, 34, true
	case TypeQ4_K:
		return 256, 144, true
	case TypeQ6_K:
		return 256, 210, true
	case TypeQ5_K:
		return 256,176,true
	case TypeIQ1_S:
		return 256, 50, true
	case TypeIQ3_S:
		return 256, 110, true
	case TypeIQ2_XXS:
		return 256, 66, true
	case TypeIQ2_XS:
		return 256, 74, true
	case TypeIQ3_XXS:
		return 256, 98, true
	case TypeIQ2_S:
		return 256, 82, true
	case TypeIQ4_XS:
		return 256, 136, true
	case TypeIQ1_M:
		return 256, 56, true
	}
	return 0, 0, false
}

// MatVecShape validates a quantized matvec and returns its Params.
// weights must be exactly rows*cols in GGML encoding, row-major,
// cols a multiple of the block size (rows block-aligned) — the same
// contract as the CPU quantMatrix.
func MatVecShape(typ uint32, weightsLen, rows, cols, xLen, outLen int) (Params, error) {
	elems, blockBytes, ok := blockGeometry(typ)
	if !ok {
		return Params{}, fmt.Errorf("%w: matvec type %d (kernels cover F32, Q8_0, Q4_K, Q6_K, IQ1_S, IQ3_S)", ErrUnsupported, typ)
	}
	if rows <= 0 || cols <= 0 {
		return Params{}, fmt.Errorf("%w: matvec shape %dx%d", ErrUnsupported, rows, cols)
	}
	if cols%elems != 0 {
		return Params{}, fmt.Errorf("%w: cols=%d not a multiple of block size %d", ErrUnsupported, cols, elems)
	}
	if uint64(rows) > math.MaxUint32 || uint64(cols) > math.MaxUint32 {
		return Params{}, fmt.Errorf("%w: matvec shape %dx%d overflows u32 params", ErrUnsupported, rows, cols)
	}
	blocksPerRow := cols / elems
	rowBytes := blocksPerRow * blockBytes
	if weightsLen != rows*rowBytes {
		return Params{}, fmt.Errorf("gpu: matvec weights %d bytes for %dx%d, want %d", weightsLen, rows, cols, rows*rowBytes)
	}
	if xLen != cols || outLen != rows {
		return Params{}, fmt.Errorf("gpu: matvec x=%d out=%d, want x=%d out=%d", xLen, outLen, cols, rows)
	}
	return Params{
		Rows: uint32(rows), Cols: uint32(cols),
		BlocksPerRow: uint32(blocksPerRow), Op: OpMatVec,
		RowStrideBytes: uint32(rowBytes), XStride: 1, OutStride: 1,
		Flags: typ, // Vulkan single-entry shader selects the type
	}, nil
}

func elementwiseShape(op uint32, n int, eps, scale float32) (Params, error) {
	if n <= 0 || uint64(n) > math.MaxUint32 {
		return Params{}, fmt.Errorf("%w: elementwise n=%d", ErrUnsupported, n)
	}
	return Params{Rows: uint32(n), Cols: uint32(n), Op: op,
		Eps: eps, Scale: scale, XStride: 1, OutStride: 1}, nil
}

// PlanDispatch splits `groups` workgroups over the grid X/Y dims
// within the kind's guaranteed limits. Kernel row index is
// gy*gridX+gx, so gridX is part of the launch contract.
func PlanDispatch(kind Kind, groups uint32) (gridX, gridY uint32, err error) {
	if groups == 0 {
		return 0, 0, fmt.Errorf("%w: zero workgroups", ErrUnsupported)
	}
	caps := kind.Caps()
	if caps.MaxGridX == 0 { // cpu reference: single "group"
		return groups, 1, nil
	}
	gridX = groups
	if gridX > caps.MaxGridX {
		gridX = caps.MaxGridX
	}
	gridY = (groups + gridX - 1) / gridX
	if gridY > caps.MaxGridY {
		return 0, 0, fmt.Errorf("%w: %d workgroups exceed %s grid limits %dx%d",
			ErrUnsupported, groups, kind, caps.MaxGridX, caps.MaxGridY)
	}
	return gridX, gridY, nil
}

// PackU32LE pads data to a multiple of 4 bytes with zeros. Vulkan
// storage buffers are uint32 arrays in the shader, so weight uploads
// are padded at the end only; row offsets are unchanged.
func PackU32LE(data []byte) []byte {
	if len(data)%4 == 0 {
		return data
	}
	out := make([]byte, len(data)+4-len(data)%4)
	copy(out, data)
	return out
}

// PackF32LE encodes floats little-endian (all supported GPU stacks
// are little-endian; the layout tests pin this).
func PackF32LE(v []float32) []byte {
	out := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(f))
	}
	return out
}

func UnpackF32LE(data []byte, out []float32) {
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
	}
}

// Backend is one compute stack. Implementations: the CPU reference
// (always available, correctness oracle, not fast) and the native
// Metal/CUDA/Vulkan bindings behind build tags.
type Backend interface {
	Kind() Kind
	// Available probes the real driver/device. detail explains a
	// false (missing library, no device, built without cgo...).
	Available() (bool, string)
	MatVecQ(ctx context.Context, typ uint32, weights []byte, rows, cols int, x, out []float32) error
	RMSNorm(ctx context.Context, x, weight []float32, eps float32, out []float32) error
	Softmax(ctx context.Context, x []float32, scale float32, out []float32) error
	SiLUMul(ctx context.Context, gate, up, out []float32) error
	Close() error
}

// MatVecSupportedType reports whether the kernels cover a GGML type.
func MatVecSupportedType(typ uint32) bool {
	_, _, ok := blockGeometry(typ)
	return ok
}

// MatVecSupportedTypeFor reports the actual kernel set of a backend.
// The reference and Metal implement IQ1_S/IQ3_S; the other stacks do not.
func MatVecSupportedTypeFor(kind Kind, typ uint32) bool {
	if typ == TypeQ5_K || typ == TypeBF16 || typ == TypeIQ2_XXS || typ == TypeIQ2_XS || typ == TypeIQ3_XXS || typ == TypeIQ2_S || typ == TypeIQ4_XS || typ == TypeIQ1_M || typ == TypeIQ1_S || typ == TypeIQ3_S || typ == TypeIQ4_NL || typ == TypeF16 || typ == TypeQ4_0 {
		return kind == KindMetal || kind == KindCPU
	}
	return MatVecSupportedType(typ)
}

// ResidentMatrix is a weight matrix uploaded once and reused across
// matvec launches. Close releases the device buffer; MatVecQ after
// Close is an error, never a use-after-free. Implementations must be
// safe for concurrent MatVecQ (the native backend serialises launches
// on its mutex; the reference is read-only after upload).
type ResidentMatrix interface {
	MatVecQ(ctx context.Context, x, out []float32) error
	// Bytes is the encoded weight size held resident.
	Bytes() int
	Close() error
}

// ResidentBackend is implemented by backends that can keep weights
// resident. ResidentSupported is false for compiled bindings whose
// host code has no resident-buffer path yet (CUDA/Vulkan today):
// UploadMatVecQ then returns ErrUnsupported and callers fall back to
// CPU instead of re-uploading weights on every launch.
type ResidentBackend interface {
	Backend
	ResidentSupported() bool
	UploadMatVecQ(typ uint32, weights []byte, rows, cols int) (ResidentMatrix, error)
}

// OpportunisticResidentBackend is a low-priority, non-waiting admission
// path. A nil matrix and nil error means the backend lock was busy.
type OpportunisticResidentBackend interface {
 TryUploadMatVecQ(typ uint32,weights []byte,rows,cols int,shared bool)(ResidentMatrix,error)
}

// ResidentGroupedBackend optionally encodes multiple projections in
// one command buffer. MatVecBatchQ concatenates outputs in matrix
// order (same input); FusedFFNQ computes down@(SiLU(gate@x)*(up@x)).
// On error callers must discard the entire output.
type ResidentGroupedBackend interface {
	GroupedSupported() bool
	MatVecBatchQ(ctx context.Context, matrices []ResidentMatrix, x, out []float32) error
	FusedFFNQ(ctx context.Context, gate, up, down ResidentMatrix, x, out []float32) error
}

// ResidentMoEBackend batches independent expert FFNs over the same input.
// ResidentMultiVecBackend runs independent inputs against one immutable
// resident matrix. Input/output are position-major, with no approximations.
// Optional one-command, multi-position SwiGLU FFN.
type ResidentMultiFFNBackend interface {
    FusedFFNMultiQ(ctx context.Context,gate,up,down ResidentMatrix,x,out []float32,positions int) error
}
// ResidentProjectionMultiBackend evaluates several independent resident
// projections over the same positions, in one command. Both input and
// output are position-major; matrices are concatenated within a position.
type ResidentProjectionMultiBackend interface {
 MatVecProjectionMultiQ(ctx context.Context, matrices []ResidentMatrix, x,out []float32, positions int) error
}
type ResidentMultiVecBackend interface {
    MatVecMultiQ(ctx context.Context, mat ResidentMatrix, x,out []float32, positions int) error
}

// Mixed resident experts may use different quantization kernels and
// intermediate widths, but must share the same hidden input and output.
type ResidentMixedMoEBackend interface {
 MixedMoESupported() bool
 MixedMoEFFNQ(ctx context.Context, matrices []ResidentMatrix, x,out []float32) error
}
// Independent inputs, one per FFN triplet, for exact speculative verification.
// HCMixQ computes down -> scaled SiLU -> up in one device command.
 // inject holds the unscaled tail of the down projection.
 type ResidentHCMixBackend interface {
 HCMixQ(ctx context.Context,down,up ResidentMatrix,x,gate,inject []float32,scale float32) error
 }
type ResidentHCMixMultiBackend interface {
 HCMixMultiQ(ctx context.Context,down,up ResidentMatrix,x,gate,inject []float32,scale float32,positions int) error
}
type ResidentMixedMoEInputsBackend interface {
 MixedMoEFFNInputsQ(ctx context.Context, matrices []ResidentMatrix, x,out []float32) error
}
type ResidentMoEBackend interface {
	MoESupported() bool
	MoEFFNQ(ctx context.Context, matrices []ResidentMatrix, x, out []float32) error
}

// GPUCommandTiming exposes accumulated device command execution time, not
// whole-system GPU utilization. Unknown timestamps are explicitly false.
type GPUCommandTiming interface {
	GPUCommandNanoseconds() (uint64, bool)
}

// SupportsResident is the caller-side check (false for a plain
// Backend without the resident path).
func SupportsResident(b Backend) bool {
	rb, ok := b.(ResidentBackend)
	return ok && rb.ResidentSupported()
}

// --- compiled-backend registry -------------------------------------
// Tagged binding files register themselves from init(). The default
// build registers nothing, which is exactly what doctor reports.

type nativeFactory struct {
	probe  func() (bool, string)
	create func() (runner, error)
	// resident: the binding implements residentRunner (Metal today).
	resident bool
}

// runner is the per-stack host binding: one kernel launch with
// buffers A (weights/gate, raw bytes), B (x/up, f32), out (f32).
type runner interface {
	run(kernel string, a []byte, b, out []float32, p Params, gridX, gridY uint32) error
	close() error
}

// residentRunner is the optional host-binding extension for resident
// weight buffers: upload returns an opaque handle id, runResident
// launches with that buffer as buffer A, freeResident releases it.
type residentRunner interface {
	runner
	uploadResident(a []byte) (uint64, error)
	runResident(id uint64, kernel string, b, out []float32, p Params, gridX, gridY uint32) error
	freeResident(id uint64) error
}

// groupedResidentRunner is optional; the Metal binding supports
// it without changing CUDA/Vulkan or the reference backend.
type groupedResidentRunner interface {
	residentRunner
	runResidentBatch(ids []uint64, kernel string, params []Params, x, out []float32) error
	runResidentFFN(ids [3]uint64, kernels [3]string, params [3]Params, silu Params, x, out []float32) error
}

type mixedProjectionResidentRunner interface {
 runResidentMixed(ids []uint64,kernels []string,params []Params,x,out []float32) error
}
type projectionMultiResidentRunner interface {
 runResidentProjectionMulti(ids []uint64,kernels []string,params []Params,x,out []float32,positions int) error
}
type multiFFNResidentRunner interface {
    runResidentFFNMulti(ids [3]uint64,kernels [3]string,params [3]Params,silu Params,x,out []float32,positions int) error
}
type multiResidentRunner interface {
    runResidentMulti(id uint64,kernel string,p Params,x,out []float32,positions int) error
}
type mixedMoEResidentRunner interface {
 runResidentMixedMoE(ids []uint64,kernels []string,params []Params,silus []Params,x,out []float32,distinct bool) error
}
type moeResidentRunner interface {
	runResidentMoE(ids []uint64, kernels [3]string, params []Params, silu Params, x, out []float32) error
}
type hcMixMultiResidentRunner interface {
 runResidentHCMulti(ids [2]uint64,kernels [2]string,params [3]Params,x,gate,inject []float32,positions int) error
}
type hcMixResidentRunner interface {
 runResidentHC(ids [2]uint64,kernels [2]string,params [3]Params,x,gate,inject []float32) error
}
type timedRunner interface {
	gpuCommandNanoseconds() uint64
}

var (
	registryMu sync.Mutex
	registry   = map[Kind]nativeFactory{}
)

func registerCompiled(kind Kind, f nativeFactory) {
	registryMu.Lock()
	defer registryMu.Unlock()
	registry[kind] = f
}

// CompiledKinds lists GPU stacks built into this binary (tag + cgo
// permitting), sorted. Empty in the default release build.
func CompiledKinds() []Kind {
	registryMu.Lock()
	defer registryMu.Unlock()
	kinds := make([]Kind, 0, len(registry))
	for k := range registry {
		kinds = append(kinds, k)
	}
	sort.Slice(kinds, func(i, j int) bool { return kinds[i] < kinds[j] })
	return kinds
}

func compiledFactory(kind Kind) (nativeFactory, bool) {
	registryMu.Lock()
	defer registryMu.Unlock()
	f, ok := registry[kind]
	return f, ok
}

// Select resolves a requested backend ("", auto, cpu, metal, cuda,
// vulkan) against what is compiled in and what the machine offers
// (detected: cheap OS signals from the caller, e.g. backend.go).
// It always returns a usable Backend: the native one only when it is
// compiled, detected AND its driver probe succeeds; otherwise the
// CPU reference with a note naming the exact reason. It never
// returns a GPU backend that would silently run on CPU.
func Select(requested string, detected map[Kind]bool) (Backend, string, error) {
	req := Kind(strings.ToLower(strings.TrimSpace(requested)))
	switch req {
	case "", "auto":
		// Prefer a compiled+detected+available GPU, else CPU.
		for _, kind := range []Kind{KindMetal, KindCUDA, KindVulkan} {
			if b, note, ok := tryNative(kind, detected); ok {
				return b, note, nil
			}
		}
		return NewReference(), "no compiled+available GPU backend; executing on CPU reference/SIMD", nil
	case KindCPU:
		return NewReference(), "cpu requested; executing on CPU reference/SIMD", nil
	case KindMetal, KindCUDA, KindVulkan:
		if b, note, ok := tryNative(req, detected); ok {
			return b, note, nil
		}
		_, reason := nativeUnavailableReason(req, detected)
		return NewReference(), fmt.Sprintf("%s requested but %s; executing on CPU reference/SIMD", req, reason), nil
	}
	return nil, "", fmt.Errorf("gpu: unknown backend %q, want auto, cpu, metal, cuda or vulkan", requested)
}

func tryNative(kind Kind, detected map[Kind]bool) (Backend, string, bool) {
	f, ok := compiledFactory(kind)
	if !ok || !detected[kind] {
		return nil, "", false
	}
	b := &nativeBackend{kind: kind, factory: f}
	if avail, detail := b.Available(); avail {
		return b, fmt.Sprintf("%s backend compiled and available (%s)", kind, detail), true
	}
	return nil, "", false
}

func nativeUnavailableReason(kind Kind, detected map[Kind]bool) (bool, string) {
	f, ok := compiledFactory(kind)
	if !ok {
		return false, fmt.Sprintf("native %s kernels are not compiled into this build (rebuild with CGO_ENABLED=1 -tags %s)", kind, kind.Caps().BuildTag)
	}
	if !detected[kind] {
		return false, fmt.Sprintf("no %s stack detected on this machine", kind)
	}
	avail, detail := f.probe()
	if !avail {
		return false, fmt.Sprintf("%s driver/device probe failed: %s", kind, detail)
	}
	return true, detail
}

// nativeBackend adapts a runner to Backend: validation, dispatch
// planning and buffer packing live here so each stack binding only
// does device/queue/launch.
type nativeBackend struct {
	kind    Kind
	factory nativeFactory

	probeOnce sync.Once
	avail     bool
	detail    string

	mu         sync.Mutex
	runner     runner
	generation uint64 // changes whenever the runner is recreated
	gpuNS atomic.Uint64
 queueCommandNS atomic.Uint64
 queueMaintenanceNS atomic.Uint64
 commandHoldNS,maintenanceHoldNS atomic.Uint64
}

func (b *nativeBackend) Kind() Kind { return b.kind }

// Measure time before the backend lock, separately from synchronous
// device execution. These are summed contention durations, not wall time.
func (b *nativeBackend) lockMeasured(command bool) time.Time {
 start:=time.Now()
 b.mu.Lock()
 acquired:=time.Now()
 ns:=uint64(acquired.Sub(start))
 if command {b.queueCommandNS.Add(ns)}else{b.queueMaintenanceNS.Add(ns)}
 return acquired
}
func (b *nativeBackend) unlockMeasured(command bool,acquired time.Time) {
 ns:=uint64(time.Since(acquired))
 if command{b.commandHoldNS.Add(ns)}else{b.maintenanceHoldNS.Add(ns)}
 b.mu.Unlock()
}
func (b *nativeBackend) GPUQueueHoldNanoseconds()(uint64,uint64){
 return b.commandHoldNS.Load(),b.maintenanceHoldNS.Load()
}
func (b *nativeBackend) GPUQueueWaitNanoseconds()(uint64,uint64){
 return b.queueCommandNS.Load(),b.queueMaintenanceNS.Load()
}

func (b *nativeBackend) recordGPUTimeLocked() {
	if t, ok := b.runner.(timedRunner); ok {
		b.gpuNS.Store(t.gpuCommandNanoseconds())
	}
}

func (b *nativeBackend) GPUCommandNanoseconds() (uint64, bool) {
	n := b.gpuNS.Load()
	return n, n > 0
}

func (b *nativeBackend) Available() (bool, string) {
	b.probeOnce.Do(func() { b.avail, b.detail = b.factory.probe() })
	return b.avail, b.detail
}

// ensureRunnerLocked creates the host binding on first use.
// Caller holds b.mu.
func (b *nativeBackend) ensureRunnerLocked() error {
	if b.runner != nil {
		return nil
	}
	r, err := b.factory.create()
	if err != nil {
		return fmt.Errorf("gpu: %s init: %w", b.kind, err)
	}
	b.runner = r
	b.generation++
	return nil
}

func (b *nativeBackend) launch(kernel string, a []byte, x, out []float32, p Params, groups uint32) error {
	if avail, detail := b.Available(); !avail {
		return fmt.Errorf("%w: %s: %s", ErrNotAvailable, b.kind, detail)
	}
	gridX, gridY, err := PlanDispatch(b.kind, groups)
	if err != nil {
		return err
	}
	defer b.unlockMeasured(true,b.lockMeasured(true))
	if err := b.ensureRunnerLocked(); err != nil {
		return err
	}
	if b.kind == KindVulkan {
		a = PackU32LE(a)
	}
	defer b.recordGPUTimeLocked()
	return b.runner.run(kernel, a, x, out, p, gridX, gridY)
}

func (b *nativeBackend) ResidentSupported() bool { return b.factory.resident }

// UploadMatVecQ copies weights into a resident device buffer once.
// The caller may reuse/free its slice afterwards. Unsupported
// bindings (CUDA/Vulkan today) return ErrUnsupported so the engine
// falls back to CPU rather than uploading per launch.
func (b *nativeBackend) UploadMatVecQ(typ uint32, weights []byte, rows, cols int) (ResidentMatrix, error) {
 return b.uploadMatVecQ(typ,weights,rows,cols,false,false)
}
// UploadSharedMatVecQ requires immutable bytes for the resident's lifetime.
// If the optional shared route refuses the allocation, use an ordinary copy.
func (b *nativeBackend) UploadSharedMatVecQ(typ uint32, weights []byte, rows, cols int) (ResidentMatrix,error){
 return b.uploadMatVecQ(typ,weights,rows,cols,true,false)
}
func (b *nativeBackend) TryUploadMatVecQ(typ uint32,weights []byte,rows,cols int,shared bool)(ResidentMatrix,error){
 return b.uploadMatVecQ(typ,weights,rows,cols,shared,true)
}
func (b *nativeBackend) uploadMatVecQ(typ uint32, weights []byte, rows, cols int,shared,opportunistic bool) (ResidentMatrix, error) {
	p, err := MatVecShape(typ, len(weights), rows, cols, cols, rows)
	if err != nil {
		return nil, err
	}
	kernel, ok := matVecKernel(typ)
	if !ok || !MatVecSupportedTypeFor(b.kind, typ) {
		return nil, fmt.Errorf("%w: matvec type %d", ErrUnsupported, typ)
	}
	if avail, detail := b.Available(); !avail {
		return nil, fmt.Errorf("%w: %s: %s", ErrNotAvailable, b.kind, detail)
	}
	if !b.factory.resident {
		return nil, fmt.Errorf("%w: %s binding has no resident-buffer path yet", ErrUnsupported, b.kind)
	}
	var acquired time.Time
 if opportunistic {
  if !b.mu.TryLock(){return nil,nil}
  acquired=time.Now()
 }else{acquired=b.lockMeasured(false)}
 defer b.unlockMeasured(false,acquired)
 // Speculation must not initialize a device or wait on its setup.
 if opportunistic && b.runner==nil{return nil,nil}
	if err := b.ensureRunnerLocked(); err != nil {
		return nil, err
	}
	rr, ok := b.runner.(residentRunner)
	if !ok {
		return nil, fmt.Errorf("%w: %s runner is not resident-capable", ErrUnsupported, b.kind)
	}
	a := weights
	if b.kind == KindVulkan {
		a = PackU32LE(a)
	}
	var id uint64
 sharedBacking:=false
 if shared && b.kind==KindMetal && SharedWeightsEnabled() {
  if sr,ok:=b.runner.(interface{uploadSharedResident([]byte)(uint64,error)});ok {
   id,err=sr.uploadSharedResident(a)
   if id!=0 && err==nil {sharedBacking=true;sharedUploadCount.Add(1);sharedUploadBytes.Add(int64(len(a)))}else{id=0;sharedUploadFallbacks.Add(1)}
  }
 }
 if id==0 {id,err=rr.uploadResident(a)}
	if err != nil {
		return nil, fmt.Errorf("gpu: %s upload %dx%d: %w", b.kind, rows, cols, err)
	}
	return &nativeResident{backend: b, id: id, kernel: kernel, params: p,
		rows: rows, cols: cols, bytes: len(weights), generation: b.generation, sharedBacking: sharedBacking}, nil
}

type nativeResident struct {
	backend *nativeBackend
	id      uint64
	kernel  string
	params  Params
	rows    int
	cols    int
	bytes   int
 sharedBacking bool // immutable, true only after successful no-copy upload

	// Lifetime is protected by backend.mu so multi-resident commands
	// can validate all handles atomically without lock-order hazards.
	generation uint64
	closed     bool
}

func (m *nativeResident) Bytes() int { return m.bytes }
func (m *nativeResident) SharedWeightBacking() bool { return m.sharedBacking }

func (m *nativeResident) MatVecQ(_ context.Context, x, out []float32) error {
	if len(x) != m.cols || len(out) != m.rows {
		return fmt.Errorf("gpu: resident matvec x=%d out=%d, want x=%d out=%d",
			len(x), len(out), m.cols, m.rows)
	}
	gridX, gridY, err := PlanDispatch(m.backend.kind, uint32(m.rows))
	if err != nil {
		return err
	}
	b := m.backend
	defer b.unlockMeasured(true,b.lockMeasured(true))
	if m.closed || b.runner == nil || m.generation != b.generation {
		return fmt.Errorf("gpu: resident matrix already closed or backend replaced")
	}
	rr, ok := b.runner.(residentRunner)
	if !ok {
		return fmt.Errorf("%w: %s runner is not resident-capable", ErrUnsupported, b.kind)
	}
	defer b.recordGPUTimeLocked()
	return rr.runResident(m.id, m.kernel, x, out, m.params, gridX, gridY)
}

func (m *nativeResident) Close() error {
	b := m.backend
	defer b.unlockMeasured(false,b.lockMeasured(false))
	if m.closed {
		return nil
	}
	m.closed = true
	if b.runner == nil || m.generation != b.generation {
		return nil // backend already closed; device buffers died with it
	}
	rr, ok := b.runner.(residentRunner)
	if !ok {
		return nil
	}
	return rr.freeResident(m.id)
}

func (b *nativeBackend) GroupedSupported() bool {
	return b.kind == KindMetal && b.factory.resident
}

func (b *nativeBackend) checkedResidentLocked(mat ResidentMatrix) (*nativeResident, error) {
	m, ok := mat.(*nativeResident)
	if !ok || m == nil || m.backend != b || m.closed || b.runner == nil || m.generation != b.generation {
		return nil, fmt.Errorf("%w: invalid or stale resident matrix", ErrUnsupported)
	}
	return m, nil
}


func (b *nativeBackend) FusedFFNMultiQ(_ context.Context,gate,up,down ResidentMatrix,x,out []float32,positions int) error {
 if !b.GroupedSupported() || positions<2 || positions>16 {return ErrUnsupported}
 defer b.unlockMeasured(true,b.lockMeasured(true))
 rr,ok:=b.runner.(multiFFNResidentRunner);if !ok{return ErrUnsupported}
 var mats [3]*nativeResident
 for i,m:=range []ResidentMatrix{gate,up,down}{
  v,err:=b.checkedResidentLocked(m);if err!=nil{return err};mats[i]=v
 }
 g,u,d:=mats[0],mats[1],mats[2]
 if g.rows<=0 || g.cols<=0 || g.rows%4!=0 || g.cols%4!=0 ||
  u.rows!=g.rows || u.cols!=g.cols || d.rows!=g.cols || d.cols!=g.rows ||
  len(x)!=positions*g.cols || len(out)!=positions*d.rows ||
  uint32(g.rows)>b.kind.Caps().MaxGridX || uint32(d.rows)>b.kind.Caps().MaxGridX {return ErrUnsupported}
 silu,err:=elementwiseShape(OpSiLUMul,g.rows,0,0);if err!=nil{return err}
 defer b.recordGPUTimeLocked()
 return rr.runResidentFFNMulti([3]uint64{g.id,u.id,d.id},[3]string{g.kernel,u.kernel,d.kernel},
  [3]Params{g.params,u.params,d.params},silu,x,out,positions)
}

func (b *nativeBackend) MatVecMultiQ(_ context.Context, mat ResidentMatrix, x,out []float32, positions int) error {
    if b.kind!=KindMetal || positions<2 || positions>16 {return ErrUnsupported}
    defer b.unlockMeasured(true,b.lockMeasured(true))
    rr,ok:=b.runner.(multiResidentRunner);if !ok {return ErrUnsupported}
    m,err:=b.checkedResidentLocked(mat);if err!=nil {return err}
    if m.cols<=0 || m.rows<=0 || m.cols%4!=0 || m.rows%4!=0 ||
        uint32(m.rows)>b.kind.Caps().MaxGridX || len(x)!=positions*m.cols || len(out)!=positions*m.rows {return ErrUnsupported}
    defer b.recordGPUTimeLocked()
    return rr.runResidentMulti(m.id,m.kernel,m.params,x,out,positions)
}

// Keep the lock and the immutable resident leases for the entire command.
func (b *nativeBackend) MatVecProjectionMultiQ(_ context.Context, matrices []ResidentMatrix, x,out []float32, positions int) error {
 if !b.GroupedSupported() || positions<2 || positions>16 || len(matrices)<2 || len(matrices)>8 || len(x)%positions!=0 || len(out)%positions!=0 {return ErrUnsupported}
 cols, width:=len(x)/positions,len(out)/positions
 if cols==0 || width==0 || cols%4!=0 || width%4!=0{return ErrUnsupported}
 defer b.unlockMeasured(true,b.lockMeasured(true))
 rr,ok:=b.runner.(projectionMultiResidentRunner);if !ok{return ErrUnsupported}
 var ids [8]uint64;var kernels [8]string;var params [8]Params
 offset:=0
 for i,mat:=range matrices {
  m,err:=b.checkedResidentLocked(mat);if err!=nil{return err}
  if m.cols!=cols || m.rows<=0 || m.rows%4!=0 || uint32(m.rows)>b.kind.Caps().MaxGridX || m.rows>width-offset{return ErrUnsupported}
  ids[i],kernels[i],params[i]=m.id,m.kernel,m.params
  offset+=m.rows
 }
 if offset!=width{return ErrUnsupported}
 defer b.recordGPUTimeLocked()
 return rr.runResidentProjectionMulti(ids[:len(matrices)],kernels[:len(matrices)],params[:len(matrices)],x,out,positions)
}

func (b *nativeBackend) MatVecBatchQ(_ context.Context, matrices []ResidentMatrix, x, out []float32) error {
	if len(matrices) < 2 || len(matrices) > 64 || !b.GroupedSupported() {
		return ErrUnsupported
	}
	defer b.unlockMeasured(true,b.lockMeasured(true))
	rr, ok := b.runner.(groupedResidentRunner)
	if !ok {
		return ErrUnsupported
	}
	var ids [64]uint64
	var params [64]Params
	var kernels [64]string
 mixed:=false
	rows := 0
	for i, mat := range matrices {
		m, err := b.checkedResidentLocked(mat)
		if err != nil {
			return err
		}
		kernels[i]=m.kernel
        if i>0 && m.kernel!=kernels[0] {mixed=true}
		// 16-byte aligned output offsets, identical input/kernel.
		if m.cols != len(x) || rows%4 != 0 ||
			m.rows <= 0 || uint32(m.rows) > b.kind.Caps().MaxGridX || m.rows > len(out)-rows {
			return ErrUnsupported
		}
		ids[i], params[i] = m.id, m.params
		rows += m.rows
	}
	if rows != len(out) {
		return ErrUnsupported
	}
	defer b.recordGPUTimeLocked()
	if mixed {
  mr,ok:=b.runner.(mixedProjectionResidentRunner);if !ok{return ErrUnsupported}
  return mr.runResidentMixed(ids[:len(matrices)],kernels[:len(matrices)],params[:len(matrices)],x,out)
 }
 return rr.runResidentBatch(ids[:len(matrices)],kernels[0],params[:len(matrices)],x,out)
}

func (b *nativeBackend) FusedFFNQ(_ context.Context, gate, up, down ResidentMatrix, x, out []float32) error {
	if !b.GroupedSupported() {
		return ErrUnsupported
	}
	defer b.unlockMeasured(true,b.lockMeasured(true))
	rr, ok := b.runner.(groupedResidentRunner)
	if !ok {
		return ErrUnsupported
	}
	var mats [3]*nativeResident
	for i, mat := range []ResidentMatrix{gate, up, down} {
		m, err := b.checkedResidentLocked(mat)
		if err != nil {
			return err
		}
		mats[i] = m
	}
	g, u, d := mats[0], mats[1], mats[2]
	if g.cols != len(x) || u.cols != g.cols || g.rows != u.rows ||
		d.cols != g.rows || d.rows != len(out) || g.rows <= 0 || d.rows <= 0 ||
		uint32(g.rows) > b.kind.Caps().MaxGridX || uint32(d.rows) > b.kind.Caps().MaxGridX {
		return ErrUnsupported
	}
	silu, err := elementwiseShape(OpSiLUMul, g.rows, 0, 0)
	if err != nil {
		return err
	}
	defer b.recordGPUTimeLocked()
	return rr.runResidentFFN([3]uint64{g.id, u.id, d.id},
		[3]string{g.kernel, u.kernel, d.kernel}, [3]Params{g.params, u.params, d.params}, silu, x, out)
}

// The Metal implementation uses one command and a single scratch activation
// triplet, retaining every expert weight until completion.
func (b *nativeBackend) MoESupported() bool {
	return b.kind == KindMetal && b.GroupedSupported()
}

func (b *nativeBackend) HCMixQ(_ context.Context,down,up ResidentMatrix,x,gate,inject []float32,scale float32) error {
 if b.kind!=KindMetal || !b.GroupedSupported() || scale<=0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale),0){return ErrUnsupported}
 defer b.unlockMeasured(true,b.lockMeasured(true))
 rr,ok:=b.runner.(hcMixResidentRunner);if !ok{return ErrUnsupported}
 d,err:=b.checkedResidentLocked(down);if err!=nil{return err}
 u,err:=b.checkedResidentLocked(up);if err!=nil{return err}
 rank:=u.cols
 if rank<=0 || rank%4!=0 || d.rows!=rank+len(inject) || d.cols!=len(x) || u.rows!=len(gate) || u.rows!=d.cols ||
  d.rows<=0 || uint32(d.rows)>b.kind.Caps().MaxGridX || uint32(u.rows)>b.kind.Caps().MaxGridX{return ErrUnsupported}
 act:=Params{Rows:uint32(rank),Cols:uint32(rank),Scale:scale}
 defer b.recordGPUTimeLocked()
 return rr.runResidentHC([2]uint64{d.id,u.id},[2]string{d.kernel,u.kernel},[3]Params{d.params,act,u.params},x,gate,inject)
}

func (b *nativeBackend) HCMixMultiQ(_ context.Context,down,up ResidentMatrix,x,gate,inject []float32,scale float32,positions int) error {
 if positions<2||positions>4||len(x)%positions!=0||len(gate)%positions!=0||len(inject)%positions!=0||b.kind!=KindMetal || !b.GroupedSupported() || scale<=0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale),0){return ErrUnsupported}
 defer b.unlockMeasured(true,b.lockMeasured(true))
 rr,ok:=b.runner.(hcMixMultiResidentRunner);if !ok{return ErrUnsupported}
 d,err:=b.checkedResidentLocked(down);if err!=nil{return err}
 u,err:=b.checkedResidentLocked(up);if err!=nil{return err}
 rank:=u.cols
 if rank<=0 || rank%4!=0 || d.rows!=rank+len(inject)/positions || d.cols!=len(x)/positions || u.rows!=len(gate)/positions || u.rows!=d.cols ||
  d.rows<=0 || uint32(d.rows)>b.kind.Caps().MaxGridX || uint32(u.rows)>b.kind.Caps().MaxGridX{return ErrUnsupported}
 act:=Params{Rows:uint32(rank),Cols:uint32(rank),Scale:scale}
 defer b.recordGPUTimeLocked()
 return rr.runResidentHCMulti([2]uint64{d.id,u.id},[2]string{d.kernel,u.kernel},[3]Params{d.params,act,u.params},x,gate,inject,positions)
}

func (b *nativeBackend) MixedMoESupported() bool {return b.MoESupported()}

func (b *nativeBackend) MixedMoEFFNQ(_ context.Context, matrices []ResidentMatrix,x,out []float32) error {
 return b.mixedMoEFFN(matrices,x,out,false)
}

func (b *nativeBackend) MixedMoEFFNInputsQ(_ context.Context, matrices []ResidentMatrix,x,out []float32) error {
 return b.mixedMoEFFN(matrices,x,out,true)
}

func (b *nativeBackend) mixedMoEFFN(matrices []ResidentMatrix,x,out []float32,distinct bool) error {
 n:=len(matrices)/3;hidden:=len(x)
 if distinct {if n<1 || len(x)%n!=0{return ErrUnsupported};hidden/=n}
 limit:=9;if distinct{limit=16}
 if !b.MixedMoESupported() || n<1 || n>limit || len(matrices)!=3*n || hidden<=0 || hidden%4!=0 || len(out)!=n*hidden{return ErrUnsupported}
 defer b.unlockMeasured(true,b.lockMeasured(true))
 rr,ok:=b.runner.(mixedMoEResidentRunner);if !ok{return ErrUnsupported}
 var ids [48]uint64;var kernels [48]string;var params [48]Params;var silus [16]Params
 for i:=0;i<n;i++{
  var ms [3]*nativeResident
  for j:=0;j<3;j++{m,err:=b.checkedResidentLocked(matrices[3*i+j]);if err!=nil{return err};ms[j]=m}
  g,u,d:=ms[0],ms[1],ms[2];inter:=g.rows
  if inter<=0 || inter%4!=0 || inter>65535 || hidden>65535 || g.cols!=hidden || u.cols!=hidden || u.rows!=inter || d.cols!=inter || d.rows!=hidden ||
   uint32(inter)>b.kind.Caps().MaxGridX || uint32(hidden)>b.kind.Caps().MaxGridX{return ErrUnsupported}
  silu,err:=elementwiseShape(OpSiLUMul,inter,0,0);if err!=nil{return err};silus[i]=silu
  for j,m:=range ms {at:=3*i+j;ids[at],kernels[at],params[at]=m.id,m.kernel,m.params}
 }
 defer b.recordGPUTimeLocked()
 return rr.runResidentMixedMoE(ids[:len(matrices)],kernels[:len(matrices)],params[:len(matrices)],silus[:n],x,out,distinct)
}

func (b *nativeBackend) MoEFFNQ(_ context.Context, matrices []ResidentMatrix, x, out []float32) error {
	if !b.MoESupported() || len(matrices)%3 != 0 || len(matrices) < 3 || len(matrices) > 24 {
		return ErrUnsupported
	}
	defer b.unlockMeasured(true,b.lockMeasured(true))
	rr, ok := b.runner.(moeResidentRunner)
	if !ok {
		return ErrUnsupported
	}
	var ids [24]uint64
	var params [24]Params
	var kernels [3]string
	var inter, hidden int
	for i, mat := range matrices {
		m, err := b.checkedResidentLocked(mat)
		if err != nil { return err }
		slot := i%3
		if i == 0 { inter, hidden = m.rows, m.cols }
		if i < 3 { kernels[slot] = m.kernel }
		rows, cols := inter, hidden
		if slot == 2 { rows, cols = hidden, inter }
		if m.rows != rows || m.cols != cols || m.kernel != kernels[slot] ||
			m.rows <= 0 || uint32(m.rows) > b.kind.Caps().MaxGridX {
			return ErrUnsupported
		}
		ids[i], params[i] = m.id, m.params
	}
	if hidden <= 0 || hidden%4 != 0 || len(x) != hidden || len(out) != hidden*(len(matrices)/3) {
		return ErrUnsupported
	}
	silu, err := elementwiseShape(OpSiLUMul, inter, 0, 0)
	if err != nil { return err }
	defer b.recordGPUTimeLocked()
	return rr.runResidentMoE(ids[:len(matrices)], kernels, params[:len(matrices)], silu, x, out)
}

func (b *nativeBackend) MatVecQ(_ context.Context, typ uint32, weights []byte, rows, cols int, x, out []float32) error {
	p, err := MatVecShape(typ, len(weights), rows, cols, len(x), len(out))
	if err != nil {
		return err
	}
	kernel, ok := matVecKernel(typ)
	if !ok || !MatVecSupportedTypeFor(b.kind, typ) {
		return fmt.Errorf("%w: matvec type %d", ErrUnsupported, typ)
	}
	return b.launch(kernel, weights, x, out, p, uint32(rows))
}

func (b *nativeBackend) RMSNorm(_ context.Context, x, weight []float32, eps float32, out []float32) error {
	if len(weight) != len(x) || len(out) != len(x) {
		return fmt.Errorf("gpu: rmsnorm x=%d weight=%d out=%d", len(x), len(weight), len(out))
	}
	p, err := elementwiseShape(OpRMSNorm, len(x), eps, 0)
	if err != nil {
		return err
	}
	return b.launch("ll_rmsnorm", PackF32LE(weight), x, out, p, 1)
}

func (b *nativeBackend) Softmax(_ context.Context, x []float32, scale float32, out []float32) error {
	if len(out) != len(x) {
		return fmt.Errorf("gpu: softmax x=%d out=%d", len(x), len(out))
	}
	p, err := elementwiseShape(OpSoftmax, len(x), 0, scale)
	if err != nil {
		return err
	}
	// A buffer is unused by softmax; pass x bytes so bindings always
	// have a non-empty buffer 0.
	return b.launch("ll_softmax", PackF32LE(x), x, out, p, 1)
}

func (b *nativeBackend) SiLUMul(_ context.Context, gate, up, out []float32) error {
	if len(up) != len(gate) || len(out) != len(gate) {
		return fmt.Errorf("gpu: silu_mul gate=%d up=%d out=%d", len(gate), len(up), len(out))
	}
	p, err := elementwiseShape(OpSiLUMul, len(gate), 0, 0)
	if err != nil {
		return err
	}
	groups := uint32((len(gate) + ThreadsPerGroup - 1) / ThreadsPerGroup)
	return b.launch("ll_silu_mul", PackF32LE(gate), up, out, p, groups)
}

func (b *nativeBackend) Close() error {
	defer b.unlockMeasured(false,b.lockMeasured(false))
	if b.runner != nil {
		err := b.runner.close()
		b.runner = nil
		return err
	}
	return nil
}

func matVecKernel(typ uint32) (string, bool) {
	switch typ {
	case TypeF32:
		return "ll_matvec_f32", true
	case TypeF16:
		return "ll_matvec_f16", true
	case TypeBF16:
		return "ll_matvec_bf16",true
	case TypeQ5_K:
		return "ll_matvec_q5_k",true
	case TypeQ4_0:
		return "ll_matvec_q4_0", true
	case TypeIQ4_NL:
		return "ll_matvec_iq4_nl", true
	case TypeQ8_0:
		return "ll_matvec_q8_0", true
	case TypeQ4_K:
		return "ll_matvec_q4_k", true
	case TypeQ6_K:
		return "ll_matvec_q6_k", true
	case TypeIQ1_S:
		return "ll_matvec_iq1_s", true
	case TypeIQ3_S:
		return "ll_matvec_iq3_s", true
	case TypeIQ2_XXS:
		return "ll_matvec_iq2_xxs", true
	case TypeIQ2_XS:
		return "ll_matvec_iq2_xs", true
	case TypeIQ3_XXS:
		return "ll_matvec_iq3_xxs", true
	case TypeIQ2_S:
		return "ll_matvec_iq2_s", true
	case TypeIQ4_XS:
		return "ll_matvec_iq4_xs", true
	case TypeIQ1_M:
		return "ll_matvec_iq1_m", true
	}
	return "", false
}

// KernelNames lists every entry point the shaders must provide
// (Vulkan: single "main" dispatched by Params.Op).
func KernelNames() []string {
	return []string{"ll_matvec_f32", "ll_matvec_q8_0", "ll_matvec_q4_k",
		"ll_matvec_q6_k", "ll_rmsnorm", "ll_softmax", "ll_silu_mul"}
}

// KernelNamesFor keeps the common list stable for CUDA and adds
// extra Apple Silicon kernels only to Metal's compiled pipeline set.
func KernelNamesFor(kind Kind) []string {
	names := KernelNames()
	if kind == KindMetal {
		names = append(names, "ll_matvec_iq1_s", "ll_matvec_iq3_s", "ll_matvec_iq4_nl", "ll_matvec_f16", "ll_matvec_q4_0", "ll_matvec_iq2_xxs", "ll_matvec_iq2_xs", "ll_matvec_iq3_xxs", "ll_matvec_iq2_s", "ll_matvec_iq4_xs", "ll_matvec_iq1_m", "ll_matvec_q5_k", "ll_matvec_bf16", "ll_hc_scaled_silu")
	}
	return names
}
