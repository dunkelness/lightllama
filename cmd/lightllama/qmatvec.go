package main

// Quantized-resident matvec: the weight matrix stays in its on-disk GGML
// encoding (Q*/IQ*/scalar) and each row is dotted with x block by block,
// dequantizing one block (<=256 values) at a time into a per-worker
// scratch buffer. Peak extra RAM for a matvec is
// O(rows + workers*blockElems) floats, independent of rows*cols: a
// 2048x8192 Q4_K layer is 9.4 MB resident instead of 64 MiB of float32,
// and an IQ1_S expert slice never expands at all. This is the piece that
// removes the dequantized-f32 residency architecture.go used to pay per
// layer (the Glimmer OOM shape: whole layers as []float32).
//
// Numeric contract: accumulation mirrors matvec/matvecParallel exactly —
// per row, columns ascending, float64 sum of float64(w[c]*x[c]) with the
// product rounded to float32 first. Block streaming visits columns in
// the same order, so results are bit-identical to dequantize-then-matvec
// (pinned by qmatvec_test.go for every GGML type), not merely close.
//
// Layout contract: data is the GGUF flat order of a [cols rows] tensor,
// i.e. row r is cols consecutive values starting at r*cols, the same
// order dequantTensor produces and matvecParallel consumes. For block
// types cols must be a multiple of the block size so rows are
// block-aligned; callers with unaligned rows keep the whole-tensor
// dequant fallback (newQuantMatrix says so with an error, never a
// silent approximation).

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
)

// quantMatrix is one quantized weight matrix, resident as raw GGML bytes.
type quantMatrix struct {
	typ  uint32
	data []byte // rows*cols values in GGML encoding, row-major
	rows int
	cols int
}

// newQuantMatrix validates geometry without copying data. data must be
// exactly the encoded size; a truncated or padded slice is an error.
func newQuantMatrix(typ uint32, data []byte, rows, cols int) (*quantMatrix, error) {
	info, ok := ggmlTypes[typ]
	if !ok {
		return nil, fmt.Errorf("quantMatrix: unknown GGML type %d", typ)
	}
	if rows < 0 || cols <= 0 {
		return nil, fmt.Errorf("quantMatrix %s: rows=%d cols=%d", info.name, rows, cols)
	}
	if cols%info.blockElems != 0 {
		return nil, fmt.Errorf("quantMatrix %s: cols=%d not a multiple of block size %d (rows not block-aligned)",
			info.name, cols, info.blockElems)
	}
	want := rows * (cols / info.blockElems) * info.blockBytes
	if len(data) != want {
		return nil, fmt.Errorf("quantMatrix %s: %d bytes for %dx%d, want %d", info.name, len(data), rows, cols, want)
	}
	if _, ok := blockDequantizerInto(typ); !ok && !isScalarType(typ) {
		return nil, fmt.Errorf("quantMatrix %s: no exact dequantizer", info.name)
	}
	return &quantMatrix{typ: typ, data: data, rows: rows, cols: cols}, nil
}

func isScalarType(typ uint32) bool {
	_, ok := scalarDequantizer(typ)
	return ok
}

// residentBytes is the RAM the matrix itself occupies (raw encoding).
func (q *quantMatrix) residentBytes() int { return len(q.data) }

// f32Bytes is what dequantize-then-reside would have cost, for reporting.
func (q *quantMatrix) f32Bytes() int { return q.rows * q.cols * 4 }

// blockDequantizerInto is blockDequantizer's allocation-free twin: it
// decodes one block into out (len >= blockElems) and allocates nothing.
func blockDequantizerInto(t uint32) (func(block []byte, out []float32), bool) {
	switch t {
	case 2:
		return dequantQ4_0Into, true
	case 3:
		return dequantQ4_1Into, true
	case 6:
		return dequantQ5_0Into, true
	case 7:
		return dequantQ5_1Into, true
	case 8:
		return dequantQ8_0Into, true
	case 9:
		return dequantQ8_1Into, true
	case 10:
		return dequantQ2_KInto, true
	case 11:
		return dequantQ3_KInto, true
	case 12:
		return dequantQ4_KInto, true
	case 13:
		return dequantQ5_KInto, true
	case 14:
		return dequantQ6_KInto, true
	case 15:
		return dequantQ8_KInto, true
	case 16:
		return dequantIQ2_XXSInto, true
	case 17:
		return dequantIQ2_XSInto, true
	case 18:
		return dequantIQ3_XXSInto, true
	case 19:
		return dequantIQ1_SInto, true
	case 20:
		return dequantIQ4_NLInto, true
	case 21:
		return dequantIQ3_SInto, true
	case 22:
		return dequantIQ2_SInto, true
	case 23:
		return dequantIQ4_XSInto, true
	case 29:
		return dequantIQ1_MInto, true
	}
	return nil, false
}

// scalarValue decodes the i-th value of a scalar-typed tensor in place.
// The arithmetic is copied from the scalar dequantizers in dequant.go /
// native_more.go so values are identical, element for element.
func scalarValue(typ uint32, data []byte, i int) float32 {
	switch typ {
	case 0: // F32
		return math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	case 1: // F16
		return f16ToF32(binary.LittleEndian.Uint16(data[i*2:]))
	case 24: // I8
		return float32(int8(data[i]))
	case 25: // I16
		return float32(int16(binary.LittleEndian.Uint16(data[i*2:])))
	case 26: // I32
		return float32(int32(binary.LittleEndian.Uint32(data[i*4:])))
	case 27: // I64
		return float32(int64(binary.LittleEndian.Uint64(data[i*8:])))
	case 28: // F64
		return float32(math.Float64frombits(binary.LittleEndian.Uint64(data[i*8:])))
	case 30: // BF16
		return math.Float32frombits(uint32(binary.LittleEndian.Uint16(data[i*2:])) << 16)
	}
	return 0
}

// rowDot computes sum_c W[row,c]*x[c] streaming block by block.
// scratch (len >= blockElems) is reused across blocks and rows.
func (q *quantMatrix) rowDot(row int, x, scratch []float32) float32 {
	info := ggmlTypes[q.typ]
	var sum float64
	if isScalarType(q.typ) {
		base := row * q.cols
		for c := 0; c < q.cols; c++ {
			sum += float64(scalarValue(q.typ, q.data, base+c) * x[c])
		}
		return float32(sum)
	}
	decode, _ := blockDequantizerInto(q.typ)
	blocksPerRow := q.cols / info.blockElems
	rowBytes := blocksPerRow * info.blockBytes
	data := q.data[row*rowBytes : (row+1)*rowBytes]
	for b := 0; b < blocksPerRow; b++ {
		decode(data[b*info.blockBytes:(b+1)*info.blockBytes], scratch)
		xb := x[b*info.blockElems : (b+1)*info.blockElems]
		for c := 0; c < info.blockElems; c++ {
			sum += float64(scratch[c] * xb[c])
		}
	}
	return float32(sum)
}

// matvec computes q @ x, parallel over rows like matvecParallel. Each
// worker owns one block-sized scratch; nothing rows*cols-sized is ever
// allocated. len(x) must be exactly cols: unlike the legacy matvec it
// does not silently truncate, because a short x here is a shape bug in
// the caller, not a partial dot product anyone wants.
func (q *quantMatrix) matvec(x []float32) ([]float32, error) {
	if len(x) != q.cols {
		return nil, fmt.Errorf("quantMatrix %s %dx%d: x has %d values", ggmlTypes[q.typ].name, q.rows, q.cols, len(x))
	}
	out := make([]float32, q.rows)
	if q.rows == 0 {
		return out, nil
	}
	workers := runtime.NumCPU()
	if workers > q.rows {
		workers = q.rows
	}
	// Small matrices: goroutine setup costs more than the dot products.
	if workers <= 1 || q.rows*q.cols < 1<<15 {
		scratch := make([]float32, ggmlTypes[q.typ].blockElems)
		for r := 0; r < q.rows; r++ {
			out[r] = q.rowDot(r, x, scratch)
		}
		return out, nil
	}
	var wg sync.WaitGroup
	chunk := (q.rows + workers - 1) / workers
	for start := 0; start < q.rows; start += chunk {
		end := start + chunk
		if end > q.rows {
			end = q.rows
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			scratch := make([]float32, ggmlTypes[q.typ].blockElems)
			for r := start; r < end; r++ {
				out[r] = q.rowDot(r, x, scratch)
			}
		}(start, end)
	}
	wg.Wait()
	return out, nil
}

// rowInto dequantizes a single row into dst (len >= cols), block by
// block. For embedding-style row reads off a quantized-resident matrix
// without expanding the matrix.
func (q *quantMatrix) rowInto(row int, dst []float32) error {
	if row < 0 || row >= q.rows {
		return fmt.Errorf("quantMatrix %s: row %d out of [0,%d)", ggmlTypes[q.typ].name, row, q.rows)
	}
	if len(dst) < q.cols {
		return fmt.Errorf("quantMatrix %s: dst %d values, want %d", ggmlTypes[q.typ].name, len(dst), q.cols)
	}
	info := ggmlTypes[q.typ]
	if isScalarType(q.typ) {
		base := row * q.cols
		for c := 0; c < q.cols; c++ {
			dst[c] = scalarValue(q.typ, q.data, base+c)
		}
		return nil
	}
	decode, _ := blockDequantizerInto(q.typ)
	blocksPerRow := q.cols / info.blockElems
	rowBytes := blocksPerRow * info.blockBytes
	data := q.data[row*rowBytes : (row+1)*rowBytes]
	for b := 0; b < blocksPerRow; b++ {
		decode(data[b*info.blockBytes:(b+1)*info.blockBytes],
			dst[b*info.blockElems:(b+1)*info.blockElems])
	}
	return nil
}

// weightMatrix is a resident projection matrix in whichever form its
// source supplied: quantized raw bytes (remote GGUF path) or float32
// (in-memory tensors, tests, unaligned-row fallback). Exactly one form
// is set; the zero value means "absent" for optional tensors.
type weightMatrix struct {
	f32  []float32
	q    *quantMatrix
	rows int
	cols int
}

func (w weightMatrix) present() bool { return w.q != nil || w.f32 != nil }

// residentBytes reports RAM held by the weights themselves.
func (w weightMatrix) residentBytes() int {
	if w.q != nil {
		return w.q.residentBytes()
	}
	return len(w.f32) * 4
}

// matvec dispatches to the quantized streaming kernel or the legacy
// float32 kernel. rows/cols are the caller's expected shape and are
// checked against the stored shape when known.
func (w weightMatrix) matvec(x []float32, rows, cols int) ([]float32, error) {
	if w.q != nil {
		if w.q.rows != rows || w.q.cols != cols {
			return nil, fmt.Errorf("weightMatrix %s stored %dx%d, caller wants %dx%d",
				ggmlTypes[w.q.typ].name, w.q.rows, w.q.cols, rows, cols)
		}
		return w.q.matvec(x)
	}
	if w.f32 == nil {
		return nil, fmt.Errorf("weightMatrix: absent matrix used as %dx%d", rows, cols)
	}
	if len(w.f32) < rows*cols {
		return nil, fmt.Errorf("weightMatrix: %d float32 values, want %dx%d", len(w.f32), rows, cols)
	}
	return matvecParallel(w.f32, x, rows, cols), nil
}

// ffnWeightMatrices is ffn() over weightMatrix gate/up/down:
// silu(gate@x) * (up@x) then down@mid, same arithmetic order as ffn.
func ffnWeightMatrices(x []float32, gate, up, down weightMatrix, hidden, inter int) ([]float32, error) {
	g, err := gate.matvec(x, inter, hidden)
	if err != nil {
		return nil, fmt.Errorf("ffn gate: %w", err)
	}
	u, err := up.matvec(x, inter, hidden)
	if err != nil {
		return nil, fmt.Errorf("ffn up: %w", err)
	}
	mid := make([]float32, inter)
	for i := range mid {
		mid[i] = silu(g[i]) * u[i]
	}
	out, err := down.matvec(mid, hidden, inter)
	if err != nil {
		return nil, fmt.Errorf("ffn down: %w", err)
	}
	return out, nil
}

// quantFFN runs one SwiGLU expert from quantized gate/up/down matrices.
func quantFFN(x []float32, gate, up, down *quantMatrix, hidden, inter int) ([]float32, error) {
	return ffnWeightMatrices(x,
		weightMatrix{q: gate, rows: inter, cols: hidden},
		weightMatrix{q: up, rows: inter, cols: hidden},
		weightMatrix{q: down, rows: hidden, cols: inter},
		hidden, inter)
}
