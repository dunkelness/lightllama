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
// every path uses the shared dotAcc grouping (kernels.go): products
// rounded to float32 first, accumulated in float64, column c into
// accumulator c%4. Block streaming visits columns in the same order
// and block sizes are multiples of 4, so results are bit-identical to
// dequantize-then-matvec and to matmat per position (pinned by
// qmatvec_test.go for every GGML type), not merely close.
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
	"sync"
)

// quantMatrix is one quantized weight matrix, resident as raw GGML bytes.
type quantMatrix struct {
	typ  uint32
	data []byte // rows*cols values in GGML encoding, row-major
	rows int
	cols int
	// Cached at construction so the per-row hot path does no map or
	// switch lookups: geometry, block decoder (nil for scalar types)
	// and the scalar flag.
	info   ggmlTypeInfo
	decode func(block []byte, out []float32)
	scalar bool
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
	decode, ok := blockDequantizerInto(typ)
	scalar := isScalarType(typ)
	if !ok && !scalar {
		return nil, fmt.Errorf("quantMatrix %s: no exact dequantizer", info.name)
	}
	return &quantMatrix{typ: typ, data: data, rows: rows, cols: cols,
		info: info, decode: decode, scalar: scalar}, nil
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

// scalarRowDot is rowDot for scalar types, with the type switch hoisted
// out of the element loop. The previous form called scalarValue (a
// switch plus a slice expression) per element, which made an F16
// 2048x2048 matvec ~10x slower than Q4_K on the VM. F32/F16/BF16 get
// dedicated loops; the integer/F64 types keep scalarValue but share
// the dotAcc grouping. Values are identical to scalarValue element
// for element, so results stay bit-identical to dequant+matvec.
func (q *quantMatrix) scalarRowDot(row int, x []float32) float32 {
	var s0, s1, s2, s3 float64
	base := row * q.cols
	cols := q.cols
	switch q.typ {
	case 0: // F32
		data := q.data[base*4 : (base+cols)*4]
		c := 0
		for ; c+4 <= cols; c += 4 {
			d := data[c*4:]
			s0 += float64(math.Float32frombits(uint32(d[0])|uint32(d[1])<<8|uint32(d[2])<<16|uint32(d[3])<<24) * x[c])
			s1 += float64(math.Float32frombits(uint32(d[4])|uint32(d[5])<<8|uint32(d[6])<<16|uint32(d[7])<<24) * x[c+1])
			s2 += float64(math.Float32frombits(uint32(d[8])|uint32(d[9])<<8|uint32(d[10])<<16|uint32(d[11])<<24) * x[c+2])
			s3 += float64(math.Float32frombits(uint32(d[12])|uint32(d[13])<<8|uint32(d[14])<<16|uint32(d[15])<<24) * x[c+3])
		}
		for ; c < cols; c++ {
			s0 += float64(scalarValue(q.typ, q.data, base+c) * x[c])
		}
	case 1: // F16
		data := q.data[base*2 : (base+cols)*2]
		c := 0
		for ; c+4 <= cols; c += 4 {
			d := data[c*2:]
			s0 += float64(f16ToF32(uint16(d[0])|uint16(d[1])<<8) * x[c])
			s1 += float64(f16ToF32(uint16(d[2])|uint16(d[3])<<8) * x[c+1])
			s2 += float64(f16ToF32(uint16(d[4])|uint16(d[5])<<8) * x[c+2])
			s3 += float64(f16ToF32(uint16(d[6])|uint16(d[7])<<8) * x[c+3])
		}
		for ; c < cols; c++ {
			s0 += float64(scalarValue(q.typ, q.data, base+c) * x[c])
		}
	case 30: // BF16
		data := q.data[base*2 : (base+cols)*2]
		c := 0
		for ; c+4 <= cols; c += 4 {
			d := data[c*2:]
			s0 += float64(math.Float32frombits(uint32(uint16(d[0])|uint16(d[1])<<8)<<16) * x[c])
			s1 += float64(math.Float32frombits(uint32(uint16(d[2])|uint16(d[3])<<8)<<16) * x[c+1])
			s2 += float64(math.Float32frombits(uint32(uint16(d[4])|uint16(d[5])<<8)<<16) * x[c+2])
			s3 += float64(math.Float32frombits(uint32(uint16(d[6])|uint16(d[7])<<8)<<16) * x[c+3])
		}
		for ; c < cols; c++ {
			s0 += float64(scalarValue(q.typ, q.data, base+c) * x[c])
		}
	default:
		c := 0
		for ; c+4 <= cols; c += 4 {
			s0 += float64(scalarValue(q.typ, q.data, base+c) * x[c])
			s1 += float64(scalarValue(q.typ, q.data, base+c+1) * x[c+1])
			s2 += float64(scalarValue(q.typ, q.data, base+c+2) * x[c+2])
			s3 += float64(scalarValue(q.typ, q.data, base+c+3) * x[c+3])
		}
		for ; c < cols; c++ {
			s0 += float64(scalarValue(q.typ, q.data, base+c) * x[c])
		}
	}
	return dotAcc{s0, s1, s2, s3}.sum()
}

// rowDot computes sum_c W[row,c]*x[c] streaming block by block.
// scratch (len >= blockElems) is reused across blocks and rows.
func (q *quantMatrix) rowDot(row int, x, scratch []float32) float32 {
	if q.scalar {
		return q.scalarRowDot(row, x)
	}
	info := q.info
	blocksPerRow := q.cols / info.blockElems
	rowBytes := blocksPerRow * info.blockBytes
	data := q.data[row*rowBytes : (row+1)*rowBytes]
	scratch = scratch[:info.blockElems]
	var a dotAcc
	for b := 0; b < blocksPerRow; b++ {
		q.decode(data[b*info.blockBytes:(b+1)*info.blockBytes], scratch)
		a = a.add(scratch, x[b*info.blockElems:(b+1)*info.blockElems])
	}
	return a.sum()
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
	workers := parallelWorkers(q.rows, q.rows*q.cols)
	if workers <= 1 {
		scratch := make([]float32, q.info.blockElems)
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
			scratch := make([]float32, q.info.blockElems)
			for r := start; r < end; r++ {
				out[r] = q.rowDot(r, x, scratch)
			}
		}(start, end)
	}
	wg.Wait()
	return out, nil
}

// transposeBatch lays xs out column-major ([cols][n]) so the matmat
// inner loop walks one column's n values contiguously instead of
// striding across n separate vectors. Cost is cols*n copies, trivial
// next to the rows*cols*n dot products it feeds.
func transposeBatch(xs [][]float32, cols int) []float32 {
	n := len(xs)
	xt := make([]float32, cols*n)
	for p, x := range xs {
		for c, v := range x {
			xt[c*n+p] = v
		}
	}
	return xt
}

// matmat computes q @ xs for a batch of n input vectors (prefill):
// out[p] = q @ xs[p]. Each quantized block is decoded ONCE and dotted
// with all n positions, instead of once per position as repeated
// matvec does — for IQ types the decode (grid lookups, sign unpacking)
// is most of the cost, so a 23-token chat prefill stops paying it 23
// times per projection. Accumulation per (row, position) uses the
// same dotAcc grouping as matvec (column c into accumulator c%4,
// tail into s0), so every out[p] is bit-identical to q.matvec(xs[p])
// (pinned by TestQuantMatmatBitIdenticalAllTypes). Parallel over
// rows; extra RAM is the transposed batch (cols*n) plus per-worker
// sums (4n float64) and one block scratch.
// matmatChunk bounds positions per matmat pass. The inner loop walks
// sums[p]/xt column p for every weight element, so an unbounded batch
// (a 152-token chat prompt) spills both out of cache and goes
// superlinear: measured on Glimmer's 19968x6656 IQ2_XXS ffn_gate,
// n=152 took 41.1s vs 4.9s at n=32 (5 chunks ~= 24.7s) on the 1.5-CPU
// VM. Chunking changes no arithmetic: each position still accumulates
// columns ascending in float64, so results stay bit-identical.
const matmatChunk = 32

// matmatSegment folds one decoded weight segment w (columns
// col0..col0+len(w)) into sums, laid out [4][n] to mirror dotAcc:
// column c accumulates into sums[c%4], except tail columns
// (c >= mainCols = cols&^3) which go to sums[0] as in dotAcc.add.
// xt is the transposed batch ([cols][n]).
func matmatSegment(sums []float64, n, col0, mainCols int, w, xt []float32) {
	for c, wv := range w {
		col := col0 + c
		k := 0
		if col < mainCols {
			k = col & 3
		}
		acc := sums[k*n : (k+1)*n]
		xc := xt[col*n : (col+1)*n]
		for p := 0; p < n; p++ {
			acc[p] += float64(wv * xc[p])
		}
	}
}

// matmatFinish combines the [4][n] sums into out[p][r] in dotAcc order.
func matmatFinish(sums []float64, n, r int, out [][]float32) {
	s0, s1 := sums[0:n], sums[n:2*n]
	s2, s3 := sums[2*n:3*n], sums[3*n:4*n]
	for p := 0; p < n; p++ {
		out[p][r] = float32((s0[p] + s1[p]) + (s2[p] + s3[p]))
	}
}

func (q *quantMatrix) matmat(xs [][]float32) ([][]float32, error) {
	if len(xs) > matmatChunk {
		out := make([][]float32, 0, len(xs))
		for start := 0; start < len(xs); start += matmatChunk {
			end := start + matmatChunk
			if end > len(xs) {
				end = len(xs)
			}
			part, err := q.matmat(xs[start:end])
			if err != nil {
				return nil, err
			}
			out = append(out, part...)
		}
		return out, nil
	}
	n := len(xs)
	out := make([][]float32, n)
	for p, x := range xs {
		if len(x) != q.cols {
			return nil, fmt.Errorf("quantMatrix %s %dx%d: xs[%d] has %d values",
				ggmlTypes[q.typ].name, q.rows, q.cols, p, len(x))
		}
		out[p] = make([]float32, q.rows)
	}
	if n == 0 || q.rows == 0 {
		return out, nil
	}
	xt := transposeBatch(xs, q.cols)
	info := q.info
	blocksPerRow := q.cols / info.blockElems
	rowBytes := blocksPerRow * info.blockBytes
	mainCols := q.cols &^ 3
	rowRange := func(start, end int) {
		scratch := make([]float32, info.blockElems)
		var rowScratch []float32
		if q.scalar {
			// Decode the scalar row once instead of switching on the
			// type per column; the segment loop then matches blocks.
			rowScratch = make([]float32, q.cols)
		}
		sums := make([]float64, 4*n)
		for r := start; r < end; r++ {
			for p := range sums {
				sums[p] = 0
			}
			if q.scalar {
				_ = q.rowInto(r, rowScratch)
				matmatSegment(sums, n, 0, mainCols, rowScratch, xt)
			} else {
				data := q.data[r*rowBytes : (r+1)*rowBytes]
				for b := 0; b < blocksPerRow; b++ {
					q.decode(data[b*info.blockBytes:(b+1)*info.blockBytes], scratch)
					matmatSegment(sums, n, b*info.blockElems, mainCols, scratch, xt)
				}
			}
			matmatFinish(sums, n, r, out)
		}
	}
	workers := parallelWorkers(q.rows, q.rows*q.cols*n)
	if workers <= 1 {
		rowRange(0, q.rows)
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
			rowRange(start, end)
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
	info := q.info
	if q.scalar {
		base := row * q.cols
		dst = dst[:q.cols]
		switch q.typ {
		case 0: // F32
			data := q.data[base*4 : (base+q.cols)*4]
			for c := range dst {
				dst[c] = math.Float32frombits(uint32(data[4*c]) | uint32(data[4*c+1])<<8 |
					uint32(data[4*c+2])<<16 | uint32(data[4*c+3])<<24)
			}
		case 1: // F16
			data := q.data[base*2 : (base+q.cols)*2]
			for c := range dst {
				dst[c] = f16ToF32(uint16(data[2*c]) | uint16(data[2*c+1])<<8)
			}
		case 30: // BF16
			data := q.data[base*2 : (base+q.cols)*2]
			for c := range dst {
				dst[c] = math.Float32frombits(uint32(uint16(data[2*c])|uint16(data[2*c+1])<<8) << 16)
			}
		default:
			for c := 0; c < q.cols; c++ {
				dst[c] = scalarValue(q.typ, q.data, base+c)
			}
		}
		return nil
	}
	blocksPerRow := q.cols / info.blockElems
	rowBytes := blocksPerRow * info.blockBytes
	data := q.data[row*rowBytes : (row+1)*rowBytes]
	for b := 0; b < blocksPerRow; b++ {
		q.decode(data[b*info.blockBytes:(b+1)*info.blockBytes],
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

// matmat is matvec for a batch of input vectors (prefill positions):
// out[p] = w @ xs[p], bit-identical to calling matvec per position in
// either resident form. The quantized form decodes each block once for
// the whole batch (quantMatrix.matmat); the float32 form walks each
// weight row once against the transposed batch instead of re-reading
// the matrix per position.
func (w weightMatrix) matmat(xs [][]float32, rows, cols int) ([][]float32, error) {
	if w.q != nil {
		if w.q.rows != rows || w.q.cols != cols {
			return nil, fmt.Errorf("weightMatrix %s stored %dx%d, caller wants %dx%d",
				ggmlTypes[w.q.typ].name, w.q.rows, w.q.cols, rows, cols)
		}
		return w.q.matmat(xs)
	}
	if w.f32 == nil {
		return nil, fmt.Errorf("weightMatrix: absent matrix used as %dx%d", rows, cols)
	}
	if len(w.f32) < rows*cols {
		return nil, fmt.Errorf("weightMatrix: %d float32 values, want %dx%d", len(w.f32), rows, cols)
	}
	if len(xs) > matmatChunk {
		out := make([][]float32, 0, len(xs))
		for start := 0; start < len(xs); start += matmatChunk {
			end := start + matmatChunk
			if end > len(xs) {
				end = len(xs)
			}
			part, err := w.matmat(xs[start:end], rows, cols)
			if err != nil {
				return nil, err
			}
			out = append(out, part...)
		}
		return out, nil
	}
	n := len(xs)
	out := make([][]float32, n)
	for p, x := range xs {
		if len(x) != cols {
			return nil, fmt.Errorf("weightMatrix %dx%d: xs[%d] has %d values", rows, cols, p, len(x))
		}
		out[p] = make([]float32, rows)
	}
	if n == 0 || rows == 0 {
		return out, nil
	}
	xt := transposeBatch(xs, cols)
	mainCols := cols &^ 3
	rowRange := func(start, end int) {
		sums := make([]float64, 4*n)
		for r := start; r < end; r++ {
			for p := range sums {
				sums[p] = 0
			}
			matmatSegment(sums, n, 0, mainCols, w.f32[r*cols:(r+1)*cols], xt)
			matmatFinish(sums, n, r, out)
		}
	}
	workers := parallelWorkers(rows, rows*cols*n)
	if workers <= 1 {
		rowRange(0, rows)
		return out, nil
	}
	var wg sync.WaitGroup
	chunk := (rows + workers - 1) / workers
	for start := 0; start < rows; start += chunk {
		end := start + chunk
		if end > rows {
			end = rows
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			rowRange(start, end)
		}(start, end)
	}
	wg.Wait()
	return out, nil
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

// ffnWeightMatricesBatch is ffnWeightMatrices for a batch of positions
// sharing one gate/up/down (shared expert, or one routed expert serving
// every prefill position that chose it): each matrix is read/decoded
// once for the batch via matmat, results bit-identical per position.
func ffnWeightMatricesBatch(xs [][]float32, gate, up, down weightMatrix, hidden, inter int) ([][]float32, error) {
	g, err := gate.matmat(xs, inter, hidden)
	if err != nil {
		return nil, fmt.Errorf("ffn gate: %w", err)
	}
	u, err := up.matmat(xs, inter, hidden)
	if err != nil {
		return nil, fmt.Errorf("ffn up: %w", err)
	}
	mid := make([][]float32, len(xs))
	for p := range xs {
		mid[p] = make([]float32, inter)
		for i := range mid[p] {
			mid[p][i] = silu(g[p][i]) * u[p][i]
		}
	}
	out, err := down.matmat(mid, hidden, inter)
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
