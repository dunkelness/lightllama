package gpu

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestReferenceResidentUploadCopyAndClose(t *testing.T) {
	ctx := context.Background()
	ref := NewReference()
	if !SupportsResident(ref) {
		t.Fatal("reference must support resident upload")
	}
	// Q8_0 d=0.5 qs=2 -> values 1.0; x=1 -> 32 (as in reference test).
	w := make([]byte, 34)
	putF16(w, 0, 0.5)
	for i := 0; i < 32; i++ {
		w[2+i] = 2
	}
	mat, err := ref.UploadMatVecQ(TypeQ8_0, w, 1, 32)
	if err != nil {
		t.Fatal(err)
	}
	if mat.Bytes() != 34 {
		t.Fatalf("Bytes=%d want 34", mat.Bytes())
	}
	// Upload copies: mutating the caller's slice must not change it.
	for i := range w {
		w[i] = 0
	}
	x := make([]float32, 32)
	for i := range x {
		x[i] = 1
	}
	out := make([]float32, 1)
	if err := mat.MatVecQ(ctx, x, out); err != nil || out[0] != 32 {
		t.Fatalf("resident out=%v err=%v want 32", out, err)
	}
	if err := mat.MatVecQ(ctx, x[:16], out); err == nil {
		t.Fatal("resident accepted wrong x length")
	}
	if err := mat.Close(); err != nil {
		t.Fatal(err)
	}
	if err := mat.Close(); err != nil {
		t.Fatalf("double Close: %v", err)
	}
	if err := mat.MatVecQ(ctx, x, out); err == nil {
		t.Fatal("resident ran after Close")
	}
	if _, err := ref.UploadMatVecQ(99, w, 1, 32); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("unknown type upload err=%v want ErrUnsupported", err)
	}
	// Q5_K (13) has geometry, a reference decoder and a Metal kernel;
	// only genuinely unknown types are unsupported, and Q5_K stays
	// Metal/CPU-only for the native stacks without that kernel.
	if !MatVecSupportedType(TypeQ4_K) || !MatVecSupportedType(TypeQ5_K) || MatVecSupportedType(99) {
		t.Fatal("MatVecSupportedType wrong for Q4_K/Q5_K/unknown")
	}
	if !MatVecSupportedTypeFor(KindMetal, TypeQ5_K) || MatVecSupportedTypeFor(KindCUDA, TypeQ5_K) {
		t.Fatal("MatVecSupportedTypeFor wrong for Q5_K")
	}
}

// TestNativeOpsVsReferenceHardwareGate is the per-op hardware gate:
// with a native binding compiled in AND a real device available it
// diffs every op (including resident upload/reuse/close) against the
// CPU reference. Without either it skips with the exact reason — it
// never passes on CPU pretending to be GPU. On the M1:
//
//	CGO_ENABLED=1 go test -tags lightllama_metal ./internal/gpu/ \
//	    -run TestNativeOpsVsReferenceHardwareGate -v
func TestNativeOpsVsReferenceHardwareGate(t *testing.T) {
	if len(CompiledKinds()) == 0 {
		t.Skip("no native GPU binding compiled in (default build); " +
			"rebuild with CGO_ENABLED=1 -tags lightllama_metal on the M1")
	}
	ctx := context.Background()
	ref := NewReference()
	rng := uint32(0xBADC0DE)
	next := func() byte { rng = rng*1664525 + 1013904223; return byte(rng >> 24) }
	randX := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(int(next())-128) / 64
		}
		return x
	}
	weights := func(typ uint32, rows, cols int) []byte {
		elems, blockBytes, _ := blockGeometry(typ)
		w := make([]byte, rows*(cols/elems)*blockBytes)
		for i := range w {
			w[i] = next()
		}
		// Fixed small f16 scales (0x2c00=0.0625, 0x2800=0.03125):
		// model-like magnitudes, tight tolerance.
		for blk := 0; blk < len(w); blk += blockBytes {
			switch typ {
			case TypeF16, TypeQ4_0, TypeIQ4_NL, TypeQ8_0, TypeIQ1_S, TypeIQ3_S:
				w[blk], w[blk+1] = 0x00, 0x2c
			case TypeQ4_K:
				w[blk], w[blk+1] = 0x00, 0x2c
				w[blk+2], w[blk+3] = 0x00, 0x28
			case TypeQ6_K:
				w[blk+208], w[blk+209] = 0x00, 0x2c
			}
		}
		if typ == TypeF32 {
			w = PackF32LE(randX(rows * cols))
		}
		return w
	}
	check := func(name string, got, want []float32) {
		t.Helper()
		var maxErr, maxWant float64
		for i := range want {
			maxErr = math.Max(maxErr, math.Abs(float64(got[i]-want[i])))
			maxWant = math.Max(maxWant, math.Abs(float64(want[i])))
		}
		if tol := 1e-3 * math.Max(1, maxWant); maxErr > tol || math.IsNaN(maxErr) {
			t.Fatalf("%s max_err=%g tol=%g", name, maxErr, tol)
		}
		t.Logf("%s max_err=%.3g", name, maxErr)
	}
	ran := false
	for _, kind := range CompiledKinds() {
		b, note, err := Select(string(kind), map[Kind]bool{kind: true})
		if err != nil {
			t.Fatal(err)
		}
		if b.Kind() == KindCPU {
			t.Logf("%s compiled but not executing: %s", kind, note)
			continue
		}
		ran = true
		t.Logf("%s executing on hardware: %s", kind, note)
		for _, tc := range []struct {
			typ        uint32
			rows, cols int
		}{{TypeF32, 37, 130}, {TypeQ8_0, 33, 64}, {TypeQ4_K, 17, 512},
			{TypeQ6_K, 17, 512}, {TypeQ4_K, 512, 2048}, {TypeIQ1_S, 19, 512}, {TypeIQ3_S, 19, 512},
			{TypeF16, 37, 130}, {TypeQ4_0, 33, 512}, {TypeIQ4_NL, 33, 2048}} {
			if !MatVecSupportedTypeFor(kind, tc.typ) {
				continue
			}
			w := weights(tc.typ, tc.rows, tc.cols)
			x := randX(tc.cols)
			got := make([]float32, tc.rows)
			want := make([]float32, tc.rows)
			if err := b.MatVecQ(ctx, tc.typ, w, tc.rows, tc.cols, x, got); err != nil {
				t.Fatalf("%s matvec type %d: %v", kind, tc.typ, err)
			}
			if err := ref.MatVecQ(ctx, tc.typ, w, tc.rows, tc.cols, x, want); err != nil {
				t.Fatal(err)
			}
			check("matvec", got, want)
			rb, ok := b.(ResidentBackend)
			if !ok || !rb.ResidentSupported() {
				if ok {
					if _, err := rb.UploadMatVecQ(tc.typ, w, tc.rows, tc.cols); !errors.Is(err, ErrUnsupported) {
						t.Fatalf("%s resident unsupported but upload err=%v", kind, err)
					}
				}
				continue
			}
			mat, err := rb.UploadMatVecQ(tc.typ, w, tc.rows, tc.cols)
			if err != nil {
				t.Fatalf("%s resident upload type %d: %v", kind, tc.typ, err)
			}
			for run := 0; run < 2; run++ {
				got2 := make([]float32, tc.rows)
				if err := mat.MatVecQ(ctx, x, got2); err != nil {
					t.Fatalf("%s resident run: %v", kind, err)
				}
				check("resident matvec", got2, want)
			}
			if err := mat.Close(); err != nil {
				t.Fatal(err)
			}
			if err := mat.MatVecQ(ctx, x, got); err == nil {
				t.Fatalf("%s resident ran after Close", kind)
			}
		}
		x, wt := randX(1000), randX(1000)
		got, want := make([]float32, 1000), make([]float32, 1000)
		if err := b.RMSNorm(ctx, x, wt, 1e-5, got); err != nil {
			t.Fatal(err)
		}
		_ = ref.RMSNorm(ctx, x, wt, 1e-5, want)
		check("rmsnorm", got, want)
		if err := b.Softmax(ctx, x, 0.125, got); err != nil {
			t.Fatal(err)
		}
		_ = ref.Softmax(ctx, x, 0.125, want)
		check("softmax", got, want)
		gate, up := randX(10007), randX(10007)
		got, want = make([]float32, 10007), make([]float32, 10007)
		if err := b.SiLUMul(ctx, gate, up, got); err != nil {
			t.Fatal(err)
		}
		_ = ref.SiLUMul(ctx, gate, up, want)
		check("silu_mul", got, want)
		_ = b.Close()
	}
	if !ran {
		t.Skip("native binding compiled but no usable GPU device on this machine (see log); hardware gate not run")
	}
}
