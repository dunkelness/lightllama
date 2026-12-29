package main

// Cross-check: internal/gpu's CPU reference (the oracle every GPU
// kernel must match on hardware) against this package's exact GGML
// dequantizers, on deterministic pseudo-random blocks. If the shader
// layout math in internal/gpu drifts from the engine's, this fails
// on any machine, no GPU needed.

import (
	"context"
	"math"
	"testing"

	"github.com/dunkelness/lightllama/internal/gpu"
)

func TestGPUReferenceMatchesEngineDequant(t *testing.T) {
	// Deterministic LCG bytes; force scale fields to sane f16 values
	// by masking exponent bits so values stay finite and comparable.
	rng := uint32(0xC0FFEE)
	next := func() byte {
		rng = rng*1664525 + 1013904223
		return byte(rng >> 24)
	}
	cases := []struct {
		typ    uint32
		cols   int
		decode func(block []byte, out []float32)
	}{
		{gpu.TypeQ8_0, 32, dequantQ8_0Into},
		{gpu.TypeQ4_K, 256, dequantQ4_KInto},
		{gpu.TypeQ5_K, 2048, dequantQ5_KInto},
		{gpu.TypeBF16, 130, func(b []byte,out []float32){copy(out,dequantBF16(b))}},
		{gpu.TypeQ6_K, 256, dequantQ6_KInto},
		{gpu.TypeIQ1_S, 512, dequantIQ1_SInto},
		{gpu.TypeIQ3_S, 512, dequantIQ3_SInto},
		{gpu.TypeIQ2_XXS, 2048, dequantIQ2_XXSInto},
		{gpu.TypeIQ2_XS, 2048, dequantIQ2_XSInto},
		{gpu.TypeIQ3_XXS, 2048, dequantIQ3_XXSInto},
		{gpu.TypeIQ2_S, 2048, dequantIQ2_SInto},
		{gpu.TypeIQ4_XS, 2048, dequantIQ4_XSInto},
		{gpu.TypeIQ1_M, 2048, dequantIQ1_MInto},
	}
	for _, tc := range cases {
		info := ggmlTypes[tc.typ]
		rows := 3
		weights := make([]byte, rows*(tc.cols/info.blockElems)*info.blockBytes)
		for i := range weights {
			weights[i] = next()
		}
		// Keep f16 scales small: clear exponent high bits in the
		// scale positions per type (sign+small exponent).
		for blk := 0; blk < len(weights); blk += info.blockBytes {
			switch tc.typ {
			case gpu.TypeQ8_0, gpu.TypeIQ1_S, gpu.TypeIQ3_S, gpu.TypeIQ2_XXS, gpu.TypeIQ2_XS, gpu.TypeIQ3_XXS, gpu.TypeIQ2_S, gpu.TypeIQ4_XS:
				weights[blk+1] &= 0x3f
			case gpu.TypeIQ1_M:
                for k:=0;k<4;k++ {weights[blk+49+2*k]=(weights[blk+49+2*k]&15)|byte((uint16(0x2c00)>>(4*k)&15)<<4)}
            case gpu.TypeBF16:
                weights[blk+1]=(weights[blk+1]&0x80)|0x3e
            case gpu.TypeQ4_K,gpu.TypeQ5_K:
				weights[blk+1] &= 0x3f
				weights[blk+3] &= 0x3f
			case gpu.TypeQ6_K:
				weights[blk+209] &= 0x3f
			}
		}
		x := make([]float32, tc.cols)
		for i := range x {
			x[i] = float32(int(next())-128) / 64
		}
		got := make([]float32, rows)
		ref := gpu.NewReference()
		if err := ref.MatVecQ(context.Background(), tc.typ, weights,
			rows, tc.cols, x, got); err != nil {
			t.Fatalf("%s: %v", info.name, err)
		}
		scratch := make([]float32, info.blockElems)
		for row := 0; row < rows; row++ {
			var want float64
			rowBytes := (tc.cols / info.blockElems) * info.blockBytes
			for blk := 0; blk < tc.cols/info.blockElems; blk++ {
				off := row*rowBytes + blk*info.blockBytes
				tc.decode(weights[off:off+info.blockBytes], scratch)
				for i, v := range scratch {
					want += float64(v) * float64(x[blk*info.blockElems+i])
				}
			}
			if math.Abs(float64(got[row])-want) > 1e-3*math.Max(1, math.Abs(want)) {
				t.Fatalf("%s row %d: gpu reference %v, engine dequant %v",
					info.name, row, got[row], want)
			}
		}
	}
	if err := gpu.ValidateSources(); err != nil {
		t.Fatal(err)
	}
}
