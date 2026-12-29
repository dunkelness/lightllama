package gpu

import (
	"context"
	"encoding/binary"
	"math"
	"regexp"
	"strings"
	"testing"
)

func f16bits(f float32) uint16 {
	// Only used with exactly representable test values (0.5, 1, 2...).
	if f == 0 {
		return 0
	}
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int(b>>23)&0xff - 127 + 15
	frac := uint16(b>>13) & 0x3ff
	return sign | uint16(exp)<<10 | frac
}

func putF16(b []byte, off int, f float32) {
	binary.LittleEndian.PutUint16(b[off:], f16bits(f))
}

func TestParamsGoldenLayout(t *testing.T) {
	p := Params{Rows: 3, Cols: 256, BlocksPerRow: 1, Op: OpMatVec,
		Eps: 1e-5, Scale: 0.125, RowStrideBytes: 144, XStride: 1,
		OutStride: 1, Flags: TypeQ4_K}
	b := p.MarshalBinary()
	if len(b) != 48 {
		t.Fatalf("params %d bytes, want 48", len(b))
	}
	le := binary.LittleEndian
	checks := map[int]uint32{0: 3, 4: 256, 8: 1, 12: 1,
		16: math.Float32bits(1e-5), 20: math.Float32bits(0.125),
		24: 144, 28: 1, 32: 1, 36: 12, 40: 0, 44: 0}
	for off, want := range checks {
		if got := le.Uint32(b[off:]); got != want {
			t.Fatalf("params@%d = %d, want %d", off, got, want)
		}
	}
}

func TestValidateSourcesAndSummary(t *testing.T) {
	if err := ValidateSources(); err != nil {
		t.Fatal(err)
	}
	s := SourcesSummary()
	for _, want := range []string{"kernels=embedded[metal@", "cuda@", "vulkan@", "compiled=["} {
		if !strings.Contains(s, want) {
			t.Fatalf("summary %q missing %q", s, want)
		}
	}
	for _, kind := range []Kind{KindMetal, KindCUDA, KindVulkan} {
		if len(SourceHash(kind)) != 12 {
			t.Fatalf("%s hash %q", kind, SourceHash(kind))
		}
	}
}

func TestPlanDispatch(t *testing.T) {
	if x, y, err := PlanDispatch(KindVulkan, 70000); err != nil || x != 65535 || y != 2 {
		t.Fatalf("vulkan 70000 -> %d,%d,%v", x, y, err)
	}
	if x, y, err := PlanDispatch(KindCUDA, 70000); err != nil || x != 70000 || y != 1 {
		t.Fatalf("cuda 70000 -> %d,%d,%v", x, y, err)
	}
	if _, _, err := PlanDispatch(KindMetal, 65535*65535+1); err == nil {
		t.Fatal("metal overflow accepted")
	}
	if _, _, err := PlanDispatch(KindVulkan, 0); err == nil {
		t.Fatal("zero groups accepted")
	}
}

func TestPacking(t *testing.T) {
	if got := PackU32LE([]byte{1, 2, 3}); len(got) != 4 || got[3] != 0 {
		t.Fatalf("pack u32 pad: %v", got)
	}
	in := []float32{1.5, -2.25, 0}
	out := make([]float32, 3)
	UnpackF32LE(PackF32LE(in), out)
	for i := range in {
		if out[i] != in[i] {
			t.Fatalf("f32 roundtrip %v != %v", out, in)
		}
	}
	// Little-endian pinned: 1.0 = 00 00 80 3f.
	if b := PackF32LE([]float32{1}); b[0] != 0 || b[2] != 0x80 || b[3] != 0x3f {
		t.Fatalf("f32 LE bytes % x", b)
	}
}

func TestReferenceMatVecKnown(t *testing.T) {
	ctx := context.Background()
	ref := NewReference()

	// Q8_0: d=0.5, qs = 2 for all 32 -> each value 1.0; x=1 -> 32.
	w := make([]byte, 34)
	putF16(w, 0, 0.5)
	for i := 0; i < 32; i++ {
		w[2+i] = 2
	}
	x := make([]float32, 32)
	for i := range x {
		x[i] = 1
	}
	out := make([]float32, 1)
	if err := ref.MatVecQ(ctx, TypeQ8_0, w, 1, 32, x, out); err != nil || out[0] != 32 {
		t.Fatalf("q8_0 out=%v err=%v, want 32", out, err)
	}

	// Q4_K: d=1, dmin=0, all scales 1 (sub<4: scales[j]=1;
	// sub>=4 needs scales[j+4] low nibble 1 and high bits 0),
	// all nibbles 3 -> each value 3; x=1 over 256 -> 768.
	w = make([]byte, 144)
	putF16(w, 0, 1)
	putF16(w, 2, 0)
	for j := 0; j < 4; j++ {
		w[4+j] = 1      // sc for sub 0..3 (mn bytes stay 0)
		w[4+8+j] = 0x11 // sub 4..7: sc low nibble 1, mn high nibble 1*0? dmin=0
	}
	for i := 16; i < 144; i++ {
		w[i] = 0x33
	}
	x = make([]float32, 256)
	for i := range x {
		x[i] = 1
	}
	if err := ref.MatVecQ(ctx, TypeQ4_K, w, 1, 256, x, out); err != nil || out[0] != 768 {
		t.Fatalf("q4_k out=%v err=%v, want 768", out, err)
	}

	// Q6_K: d=1, scales all 1, q=32 everywhere (ql low/high nibble 0,
	// qh bits 0b10 per pair -> q = 0 | 2<<4 = 32) -> value 0.
	// Then qh=0xff -> q=63 -> value 31 each -> 31*256.
	w = make([]byte, 210)
	for i := 192; i < 208; i++ {
		w[i] = 1
	}
	putF16(w, 208, 1)
	for i := 128; i < 192; i++ {
		w[i] = 0xaa // qh pairs 0b10 -> q = 32 -> value 0
	}
	if err := ref.MatVecQ(ctx, TypeQ6_K, w, 1, 256, x, out); err != nil || out[0] != 0 {
		t.Fatalf("q6_k zero out=%v err=%v", out, err)
	}
	for i := 128; i < 192; i++ {
		w[i] = 0xff
	}
	for i := 0; i < 128; i++ {
		w[i] = 0xff
	}
	if err := ref.MatVecQ(ctx, TypeQ6_K, w, 1, 256, x, out); err != nil || out[0] != 31*256 {
		t.Fatalf("q6_k max out=%v err=%v, want %d", out, err, 31*256)
	}

	// F32 identity row.
	w = PackF32LE([]float32{1, 2, 3, 4})
	if err := ref.MatVecQ(ctx, TypeF32, w, 1, 4, []float32{1, 1, 1, 1}, out); err != nil || out[0] != 10 {
		t.Fatalf("f32 out=%v err=%v, want 10", out, err)
	}

	// Shape/type errors are explicit, never silent.
	if err := ref.MatVecQ(ctx, TypeQ4_K, w, 1, 4, x[:4], out); err == nil {
		t.Fatal("q4_k cols=4 accepted")
	}
	if err := ref.MatVecQ(ctx, 99, w, 1, 4, x[:4], out); err == nil {
		t.Fatal("unknown type accepted")
	}
}

func TestReferenceElementwiseKnown(t *testing.T) {
	ctx := context.Background()
	ref := NewReference()
	out := make([]float32, 4)
	// RMSNorm of [1,1,1,1] with weight 2, eps 0 -> 2 each.
	if err := ref.RMSNorm(ctx, []float32{1, 1, 1, 1},
		[]float32{2, 2, 2, 2}, 0, out); err != nil {
		t.Fatal(err)
	}
	for _, v := range out {
		if math.Abs(float64(v-2)) > 1e-6 {
			t.Fatalf("rmsnorm %v", out)
		}
	}
	// Softmax of equal logits -> uniform; scale must not break it.
	if err := ref.Softmax(ctx, []float32{5, 5, 5, 5}, 0.5, out); err != nil {
		t.Fatal(err)
	}
	for _, v := range out {
		if math.Abs(float64(v-0.25)) > 1e-6 {
			t.Fatalf("softmax %v", out)
		}
	}
	// SiLU(0)=0; SiLU large ~ gate.
	if err := ref.SiLUMul(ctx, []float32{0, 20, -20, 1},
		[]float32{3, 1, 1, 1}, out); err != nil {
		t.Fatal(err)
	}
	if out[0] != 0 || math.Abs(float64(out[1]-20)) > 1e-4 || math.Abs(float64(out[2])) > 1e-6 {
		t.Fatalf("silu_mul %v", out)
	}
}

func TestSelectFallbackHonest(t *testing.T) {
	none := map[Kind]bool{}
	for _, req := range []string{"", "auto", "cpu", "metal", "cuda", "vulkan"} {
		b, note, err := Select(req, none)
		if err != nil {
			t.Fatalf("req %q: %v", req, err)
		}
		if b.Kind() != KindCPU {
			// Only acceptable if a native backend is compiled AND
			// detected; detected is empty here, so never.
			t.Fatalf("req %q selected %s with no detection: %s", req, b.Kind(), note)
		}
		if strings.Contains(note, "executing on GPU") {
			t.Fatalf("req %q claims GPU: %s", req, note)
		}
	}
	if _, _, err := Select("tpu", none); err == nil {
		t.Fatal("unknown backend accepted")
	}
	// Detected but (in the default test build) not compiled: the
	// note must name the rebuild route, not claim execution.
	b, note, err := Select("cuda", map[Kind]bool{KindCUDA: true})
	if err != nil || b.Kind() != KindCPU {
		t.Fatalf("cuda detected-only: kind=%s err=%v note=%s", b.Kind(), err, note)
	}
	if len(CompiledKinds()) == 0 && !strings.Contains(note, "not compiled") {
		t.Fatalf("note should explain not compiled: %s", note)
	}
}

// With native bindings compiled in (-tags lightllama_cuda etc.),
// probing must answer honestly: available with a device detail, or
// unavailable with a reason, and Select must match that answer.
func TestCompiledProbeHonest(t *testing.T) {
	for _, kind := range CompiledKinds() {
		b, note, err := Select(string(kind), map[Kind]bool{kind: true})
		if err != nil {
			t.Fatalf("%s: %v", kind, err)
		}
		t.Logf("%s compiled: selected=%s note=%s", kind, b.Kind(), note)
		if b.Kind() == kind {
			if avail, detail := b.Available(); !avail || detail == "" {
				t.Fatalf("%s selected but Available=%v detail=%q", kind, avail, detail)
			}
		} else if b.Kind() != KindCPU {
			t.Fatalf("%s selected unexpected %s", kind, b.Kind())
		}
		_ = b.Close()
	}
}

// The Metal matvec kernels must not regress to per-element f16
// decoding: exact half conversion, block scales hoisted into
// threadgroup memory, one superblock per pass. (Source-level pin;
// execution is the M1 gate, docs/metal-m1.md.)
func TestMetalShaderHoistsBlockScales(t *testing.T) {
	src, ok := Source(KindMetal)
	if !ok {
		t.Fatal("no metal source")
	}
	for _, want := range []string{
		"as_type<half>", "threadgroup float scales[8]",
		"threadgroup uint sc[8]", "threadgroup float ds[16]",
	} {
		if !strings.Contains(src, want) {
			t.Fatalf("metal source missing %q", want)
		}
	}
	if strings.Contains(src, "exp2(float") {
		t.Fatal("metal source regressed to exp2-based f16 decode")
	}
}

// MSL scalar type names are reserved even when a host C++ compiler
// would allow shadowing a typedef. Keep the actual half-precision
// type conversions while rejecting accidental use as a variable name.
func TestGPUShaderMetalReservedIdentifiers(t *testing.T) {
	src, ok := Source(KindMetal)
	if !ok {
		t.Fatal("embedded Metal source missing")
	}
	collision := regexp.MustCompile(`\b(?:uint|int|float|ushort|uchar|bool|ulong|short|long|half)\s+(?:half|float|int|uint|ushort|uchar|bool|ulong|short|long|device|thread|threadgroup|constant|kernel|vertex|fragment|sampler)\s*(?:=|;|,|\[|\))`)
	if m := collision.FindString(src); m != "" {
		t.Fatalf("Metal shader uses a reserved type/address-space name as a variable: %q", m)
	}
}
