package main

import (
	"math"
	"testing"
)

// The fused AVX2 block dot must be bit-identical to the scalar
// dequantizer + dotAcc sequence it replaces, for every covered
// type, including degenerate blocks (zero / all-ones payloads,
// which drive scales through subnormal/Inf/NaN f16 patterns).
func dotAccBitsEqual(a, b dotAcc) bool {
	return math.Float64bits(a.s0) == math.Float64bits(b.s0) &&
		math.Float64bits(a.s1) == math.Float64bits(b.s1) &&
		math.Float64bits(a.s2) == math.Float64bits(b.s2) &&
		math.Float64bits(a.s3) == math.Float64bits(b.s3)
}

func TestFusedBlockDotBitIdentical(t *testing.T) {
	if !fusedQuantAvailable() {
		t.Skip("no fused quant kernel on this arch/CPU")
	}
	for _, typ := range []uint32{2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 29} {
		if !fusedQuantSupported(typ) {
			continue
		}
		info := ggmlTypes[typ]
		decode, ok := blockDequantizerInto(typ)
		if !ok {
			t.Fatalf("%s: no dequantizer", info.name)
		}
		x := quantTestX(info.blockElems, 7)
		blocks := [][]byte{
			quantTestData(typ, 1, info.blockElems, 11),
			quantTestData(typ, 1, info.blockElems, 99),
			make([]byte, info.blockBytes),
		}
		ff := make([]byte, info.blockBytes)
		for i := range ff {
			ff[i] = 0xff
		}
		blocks = append(blocks, ff)
		for bi, block := range blocks {
			scratch := make([]float32, info.blockElems)
			decode(block, scratch)
			want := dotAcc{}.add(scratch, x)
			got, ok := fusedBlockDot(typ, block, x, dotAcc{})
			if !ok {
				t.Fatalf("%s: fusedBlockDot not covered", info.name)
			}
			if !dotAccBitsEqual(got, want) {
				t.Fatalf("%s block %d: fused %+v != dequant+dot %+v",
					info.name, bi, got, want)
			}
			// Non-zero incoming accumulator (row streaming) too.
			seed := dotAcc{1.5, -2.25, 3.125, -4.5}
			want2 := seed.add(scratch, x)
			got2, _ := fusedBlockDot(typ, block, x, seed)
			if !dotAccBitsEqual(got2, want2) {
				t.Fatalf("%s block %d seeded: fused %+v != %+v",
					info.name, bi, got2, want2)
			}
		}
	}
}

// Row-level: fused rowDot/rowPairDot (the matvec path) against the
// dequantize-then-matvec reference on a multi-block row.
func TestFusedRowDotBitIdentical(t *testing.T) {
	if !fusedQuantAvailable() || !simdEnabled {
		t.Skip("fused quant kernel not active")
	}
	for _, typ := range []uint32{2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 29} {
		if !fusedQuantSupported(typ) {
			continue
		}
		rows, cols := 6, 2048
		q, err := newQuantMatrix(typ, quantTestData(typ, rows, cols, 5), rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		x := quantTestX(cols, 3)
		scratch := make([]float32, 256)
		for r := 0; r < rows; r++ {
			// Reference: decode each block, dotAcc in order.
			var want dotAcc
			info := q.info
			for b := 0; b < cols/info.blockElems; b++ {
				blk := q.data[(r*(cols/info.blockElems)+b)*info.blockBytes:]
				q.decode(blk[:info.blockBytes], scratch[:info.blockElems])
				want = want.add(scratch[:info.blockElems],
					x[b*info.blockElems:(b+1)*info.blockElems])
			}
			if got := q.rowDot(r, x, scratch); math.Float32bits(got) != math.Float32bits(want.sum()) {
				t.Fatalf("%s row %d: fused %v != reference %v",
					ggmlTypes[typ].name, r, got, want.sum())
			}
		}
		s0, s1 := make([]float32, 256), make([]float32, 256)
		g0, g1 := q.rowPairDot(0, 1, x, s0, s1)
		if g0 != q.rowDot(0, x, scratch) || g1 != q.rowDot(1, x, scratch) {
			t.Fatalf("%s: rowPairDot %v,%v != rowDot", ggmlTypes[typ].name, g0, g1)
		}
	}
}

// Fused vs dequant-to-scratch per row, decode shapes. The scratch
// side is decode+dotAccAdd exactly as rowDot ran before.
func BenchmarkFusedRowDotVsScratch(b *testing.B) {
	if !fusedQuantAvailable() {
		b.Skip("no fused quant kernel on this arch/CPU")
	}
	for _, typ := range []uint32{12, 13, 14, 8, 6, 19, 21, 16, 29, 17} { // Q4_K Q5_K Q6_K Q8_0 Q5_0 IQ1_S IQ2_XXS IQ1_M IQ2_XS
		if !fusedQuantSupported(typ) {
			continue
		}
		info := ggmlTypes[typ]
		rows, cols := 64, 2048
		q, err := newQuantMatrix(typ, quantTestData(typ, rows, cols, 4), rows, cols)
		if err != nil {
			b.Fatal(err)
		}
		x := quantTestX(cols, 1)
		b.Run(info.name+"/fused", func(b *testing.B) {
			b.SetBytes(int64(cols))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				var a dotAcc
				row := q.data[(i%rows)*(cols/info.blockElems)*info.blockBytes:]
				for blk := 0; blk < cols/info.blockElems; blk++ {
					a, _ = fusedBlockDot(typ,
						row[blk*info.blockBytes:(blk+1)*info.blockBytes],
						x[blk*info.blockElems:(blk+1)*info.blockElems], a)
				}
				fastBenchSink = a.sum()
			}
		})
		b.Run(info.name+"/scratch", func(b *testing.B) {
			b.SetBytes(int64(cols))
			scratch := make([]float32, info.blockElems)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				var a dotAcc
				row := q.data[(i%rows)*(cols/info.blockElems)*info.blockBytes:]
				for blk := 0; blk < cols/info.blockElems; blk++ {
					q.decode(row[blk*info.blockBytes:(blk+1)*info.blockBytes], scratch)
					a = a.add(scratch, x[blk*info.blockElems:(blk+1)*info.blockElems])
				}
				fastBenchSink = a.sum()
			}
		})
	}
}
