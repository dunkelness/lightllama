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
	"sync/atomic"
	"time"
	"unsafe"
)

// quantMatrix is one quantized weight matrix, resident as raw GGML bytes.
type quantMatrix struct {
	typ  uint32
	data []byte // rows*cols values in GGML encoding, row-major
	rows int
	cols int
	// Routed expert slices have lower residency priority than the
	// deterministic trunk/head; CPU recomputes when GPU admission is full.
	gpuTransient bool
	// Nonzero only for immutable model ranges identified by their owner.
	gpuIdentity gpuWeightIdentity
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

// scalarChunkElems bounds one scalar decode chunk: large enough to
// amortise the SIMD dot call, small enough to stay in L1 next to x.
const scalarChunkElems = 256

// hostLittleEndian gates the zero-copy F32 view below. GGUF payloads
// are little-endian; on a big-endian host (or an unaligned expert
// slice) the decode-chunk path runs instead, same values either way.
var hostLittleEndian = func() bool {
	var i uint16 = 0xff
	return *(*byte)(unsafe.Pointer(&i)) == 0xff
}()

// f32RowView reinterprets an F32 row's bytes as []float32 when the
// host is little-endian and the row is 4-aligned. Read-only view of
// q.data; nil when the view is not valid.
func (q *quantMatrix) f32RowView(row int) []float32 {
	if q.typ != 0 || !hostLittleEndian || q.cols == 0 {
		return nil
	}
	ptr := unsafe.Pointer(&q.data[row*q.cols*4])
	if uintptr(ptr)%4 != 0 {
		return nil
	}
	return unsafe.Slice((*float32)(ptr), q.cols)
}

// decodeScalarChunk decodes len(dst) scalar values starting at element
// base of data into dst. Values are identical to scalarValue element
// for element (same arithmetic), so every consumer stays bit-identical
// to dequant+matvec.
func decodeScalarChunk(typ uint32, data []byte, base int, dst []float32) {
	switch typ {
	case 0: // F32
		data = data[base*4 : (base+len(dst))*4]
		for c := range dst {
			dst[c] = math.Float32frombits(uint32(data[4*c]) | uint32(data[4*c+1])<<8 |
				uint32(data[4*c+2])<<16 | uint32(data[4*c+3])<<24)
		}
	case 1: // F16
		data = data[base*2 : (base+len(dst))*2]
		for c := range dst {
			h := uint16(data[2*c]) | uint16(data[2*c+1])<<8
			if (h&0x7c00)-0x400 < 0x7800 {
				dst[c] = f16NormalToF32(h)
			} else {
				dst[c] = f16ToF32Slow(h)
			}
		}
	case 30: // BF16: two values per 32-bit load (low half first).
		data = data[base*2 : (base+len(dst))*2]
		c := 0
		for ; c+4 <= len(dst); c += 4 {
			w0 := binary.LittleEndian.Uint32(data[2*c:])
			w1 := binary.LittleEndian.Uint32(data[2*c+4:])
			dst[c] = math.Float32frombits(w0 << 16)
			dst[c+1] = math.Float32frombits(w0 & 0xffff0000)
			dst[c+2] = math.Float32frombits(w1 << 16)
			dst[c+3] = math.Float32frombits(w1 & 0xffff0000)
		}
		for ; c < len(dst); c++ {
			dst[c] = math.Float32frombits(uint32(uint16(data[2*c])|uint16(data[2*c+1])<<8) << 16)
		}
	default:
		for c := range dst {
			dst[c] = scalarValue(typ, data, base+c)
		}
	}
}

// scalarRowDot is rowDot for scalar types. The previous form dotted
// element-by-element in scalar Go (F16 2048x2048: ~20ms single-thread
// on the VM, 4x slower than Q4_K streaming): the f64 accumulator
// chains and per-element decode never vectorised. Now F32 dots
// straight over a zero-copy view of the row bytes, and F16/BF16/the
// rest decode one 256-value chunk into scratch and hand it to the
// same SIMD dotAcc kernel the block types use. Chunk starts are
// multiples of 4 and only the final chunk may have a tail, so the
// dotAcc grouping — and therefore the result bits — are unchanged.
func (q *quantMatrix) scalarRowDot(row int, x, scratch []float32) float32 {
	if view := q.f32RowView(row); view != nil {
		return dotAcc{}.add(view, x).sum()
	}
	chunk := len(scratch) &^ 3
	if chunk > scalarChunkElems {
		chunk = scalarChunkElems
	}
	if chunk == 0 {
		var buf [scalarChunkElems]float32
		scratch, chunk = buf[:], scalarChunkElems
	}
	base := row * q.cols
	var a dotAcc
	for c := 0; c < q.cols; c += chunk {
		n := chunk
		if c+n > q.cols {
			n = q.cols - c
		}
		decodeScalarChunk(q.typ, q.data, base+c, scratch[:n])
		a = a.add(scratch[:n], x[c:c+n])
	}
	return a.sum()
}

// fusedQuantType reports whether fusedBlockDot covers typ. These
// are the types whose scalar dequantizer is exactly
// w = d*float32(q+off)-m per 32-value group (Q4_0/Q4_1/Q5_0/Q5_1/
// Q8_0/Q8_1/Q4_K/Q5_K/Q6_K/Q8_K — the Q4_K_M and Qwen4-trunk mix),
// or an IQ grid row (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/
// IQ3_S — the Qwen4 routed-expert mix) via dot32GridArch.
// IQ4_NL/IQ4_XS/Q2_K/Q3_K keep dequant-to-scratch.
func fusedQuantType(typ uint32) bool {
	switch typ {
	case 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 29:
		return true
	}
	return false
}

// fusedBlockDot dots one quantized block with x (len == blockElems)
// without materialising dequantized weights: the arch kernel
// computes each w = d*float32(q+off)-m in registers with the scalar
// dequantizer's exact expression (including association: d1 =
// d*float32(sc), m1 = dmin*float32(mn) are formed here in Go, as in
// dequantQ4_KInto), rounds w*x to float32 and accumulates float64
// in dotAcc lane order. Result is bit-identical to
// decode-then-dotAcc.add (pinned in fused_quant_test.go), not an
// approximation. ok=false = type not covered; caller falls back.
// Caller gates on simdEnabled && fusedQuantAvailable().
func fusedBlockDot(typ uint32, block []byte, x []float32, a dotAcc) (dotAcc, bool) {
	f16 := func(off int) float32 {
		return f16ToF32(binary.LittleEndian.Uint16(block[off:]))
	}
	switch typ {
	case 2: // Q4_0: scale*(q-8)
		return dot32PackedNibArch(a, block[2:18], 0, f16(0), 0, -8, x), true
	case 3: // Q4_1: scale*q+min
		return dot32PackedNibArch(a, block[4:20], 0, f16(0), -f16(2), 0, x), true
	case 6: // Q5_0: scale*(q+16*hi-16)
		qh := binary.LittleEndian.Uint32(block[2:6])
		return dot32PackedNibArch(a, block[6:22], qh, f16(0), 0, -16, x), true
	case 7: // Q5_1: scale*(q+16*hi)+min
		qh := binary.LittleEndian.Uint32(block[4:8])
		return dot32PackedNibArch(a, block[8:24], qh, f16(0), -f16(2), 0, x), true
	case 8: // Q8_0: scale*int8
		return dot32I8Arch(a, block[2:34], f16(0), 0, 0, x), true
	case 9: // Q8_1: scale*int8
		return dot32I8Arch(a, block[4:36], f16(0), 0, 0, x), true
	case 12: // Q4_K
		d, dmin := f16(0), f16(2)
		scales := block[4:16]
		for g := 0; g < 4; g++ {
			sc, mn := getScaleMinK4(2*g, scales)
			d1, m1 := d*float32(sc), dmin*float32(mn)
			sc, mn = getScaleMinK4(2*g+1, scales)
			d2, m2 := d*float32(sc), dmin*float32(mn)
			qs := block[16+32*g:]
			a = dot32NibArch(a, qs, 0, d1, m1, 0, x[64*g:64*g+32])
			a = dot32NibArch(a, qs, 4, d2, m2, 0, x[64*g+32:64*g+64])
		}
		return a, true
	case 13: // Q5_K
		d, dmin := f16(0), f16(2)
		scales, qh := block[4:16], block[16:48]
		for g := 0; g < 4; g++ {
			sc, mn := getScaleMinK4(2*g, scales)
			d1, m1 := d*float32(sc), dmin*float32(mn)
			sc, mn = getScaleMinK4(2*g+1, scales)
			d2, m2 := d*float32(sc), dmin*float32(mn)
			qs := block[48+32*g:]
			a = dot32NibHiArch(a, qs, qh, 0, int32(2*g), 1, d1, d1, m1, m1, 0, x[64*g:64*g+32])
			a = dot32NibHiArch(a, qs, qh, 4, int32(2*g+1), 1, d2, d2, m2, m2, 0, x[64*g+32:64*g+64])
		}
		return a, true
	case 14: // Q6_K: ds*(q-32), ds splits every 16 values
		d := f16(208)
		for h := 0; h < 2; h++ {
			ql := block[64*h:]
			qh := block[128+32*h:]
			scales := block[192+8*h:]
			var ds [8]float32
			for k := range ds {
				ds[k] = d * float32(int8(scales[k]))
			}
			base := 128 * h
			a = dot32NibHiArch(a, ql[0:32], qh, 0, 0, 3, ds[0], ds[1], 0, 0, -32, x[base:base+32])
			a = dot32NibHiArch(a, ql[32:64], qh, 0, 2, 3, ds[2], ds[3], 0, 0, -32, x[base+32:base+64])
			a = dot32NibHiArch(a, ql[0:32], qh, 4, 4, 3, ds[4], ds[5], 0, 0, -32, x[base+64:base+96])
			a = dot32NibHiArch(a, ql[32:64], qh, 4, 6, 3, ds[6], ds[7], 0, 0, -32, x[base+96:base+128])
		}
		return a, true
	case 15: // Q8_K: f32 scale * int8[256]
		scale := math.Float32frombits(binary.LittleEndian.Uint32(block[:4]))
		for k := 0; k < 8; k++ {
			a = dot32I8Arch(a, block[4+32*k:], scale, 0, 0, x[32*k:32*k+32])
		}
		return a, true

	case 16: // IQ2_XXS
		d := f16(0)
		for g := 0; g < 8; g++ {
			aux := binary.LittleEndian.Uint32(block[6+8*g:])
			db := d * (0.5 + float32(aux>>28)) * 0.25
			var grids [4]uint64
			var signs uint32
			for lane := 0; lane < 4; lane++ {
				grids[lane] = iq2xxsGrid[block[2+8*g+lane]]
				signs |= uint32(ksignsIQ2XS[(aux>>(7*uint(lane)))&0x7f]) << (8 * uint(lane))
			}
			a = dot32GridArch(a, grids, signs,
				[4]float32{db, db, db, db}, [4]float32{}, 0, x[32*g:32*g+32])
		}
		return a, true
	case 17: // IQ2_XS
		d := f16(0)
		for g := 0; g < 8; g++ {
			var grids [4]uint64
			var signs uint32
			var scales [4]float32
			for lane := 0; lane < 4; lane++ {
				i := 4*g + lane
				word := binary.LittleEndian.Uint16(block[2+2*i:])
				local := (block[66+g] >> (4 * uint(lane/2))) & 0x0f
				scales[lane] = d * (0.5 + float32(local)) * 0.25
				grids[lane] = iq2xsGrid[word&0x1ff]
				signs |= uint32(ksignsIQ2XS[word>>9]) << (8 * uint(lane))
			}
			a = dot32GridArch(a, grids, signs, scales, [4]float32{}, 0, x[32*g:32*g+32])
		}
		return a, true
	case 18: // IQ3_XXS
		d := f16(0)
		for g := 0; g < 8; g++ {
			aux := binary.LittleEndian.Uint32(block[66+4*g:])
			db := d * (0.5 + float32(aux>>28)) * 0.5
			var grids [4]uint64
			var signs uint32
			for lane := 0; lane < 4; lane++ {
				i := 4*g + lane
				grids[lane] = uint64(iq3xxsGrid[block[2+2*i]]) |
					uint64(iq3xxsGrid[block[3+2*i]])<<32
				signs |= uint32(ksignsIQ2XS[(aux>>(7*uint(lane)))&0x7f]) << (8 * uint(lane))
			}
			a = dot32GridArch(a, grids, signs,
				[4]float32{db, db, db, db}, [4]float32{}, 0, x[32*g:32*g+32])
		}
		return a, true
	case 19: // IQ1_S
		d := f16(0)
		for g := 0; g < 8; g++ {
			high := binary.LittleEndian.Uint16(block[34+2*g:])
			scale := d * float32(2*int((high>>12)&0x07)+1)
			delta := float32(0.125)
			if high&0x8000 != 0 {
				delta = -0.125
			}
			var grids [4]uint64
			for lane := 0; lane < 4; lane++ {
				i := 4*g + lane
				index := int(block[2+i]) | int((high>>(3*uint(lane)))&0x07)<<8
				grids[lane] = iq1sGrid[index]
			}
			a = dot32GridArch(a, grids, 0,
				[4]float32{scale, scale, scale, scale},
				[4]float32{delta, delta, delta, delta}, 1, x[32*g:32*g+32])
		}
		return a, true
	case 21: // IQ3_S
		d := f16(0)
		for g := 0; g < 8; g++ {
			local := (block[106+g/2] >> (4 * uint(g%2))) & 0x0f
			db := d * float32(1+2*int(local))
			var grids [4]uint64
			var signs uint32
			for lane := 0; lane < 4; lane++ {
				i := 4*g + lane
				var rows [2]uint32
				for row := 0; row < 2; row++ {
					index := int(block[2+2*i+row]) |
						int((block[66+g]>>(2*uint(lane)+uint(row)))&0x01)<<8
					rows[row] = iq3sGrid[index]
				}
				grids[lane] = uint64(rows[0]) | uint64(rows[1])<<32
				signs |= uint32(block[74+i]) << (8 * uint(lane))
			}
			a = dot32GridArch(a, grids, signs,
				[4]float32{db, db, db, db}, [4]float32{}, 0, x[32*g:32*g+32])
		}
		return a, true
	case 22: // IQ2_S
		d := f16(0)
		for g := 0; g < 8; g++ {
			var grids [4]uint64
			var signs uint32
			var scales [4]float32
			for lane := 0; lane < 4; lane++ {
				i := 4*g + lane
				index := int(block[2+i]) |
					int((block[66+g]>>(2*uint(lane)))&0x03)<<8
				local := (block[74+g] >> (4 * uint(lane/2))) & 0x0f
				scales[lane] = d * (0.5 + float32(local)) * 0.25
				grids[lane] = iq2sGrid[index]
				signs |= uint32(block[34+i]) << (8 * uint(lane))
			}
			a = dot32GridArch(a, grids, signs, scales, [4]float32{}, 0, x[32*g:32*g+32])
		}
		return a, true
	case 29: // IQ1_M
		var words [4]uint16
		var dBits uint16
		for k := 0; k < 4; k++ {
			words[k] = binary.LittleEndian.Uint16(block[48+2*k:])
			dBits |= (words[k] >> 12) << (4 * uint(k))
		}
		d := f16ToF32(dBits)
		for g := 0; g < 8; g++ {
			var grids [4]uint64
			var scales, deltas [4]float32
			for lane := 0; lane < 4; lane++ {
				i := 4*g + lane
				high := block[32+i/2] >> (4 * uint(i%2))
				index := int(block[i]) | int(high&0x07)<<8
				local := (words[g/2] >> (6*uint(g%2) + 3*uint(lane/2))) & 0x07
				scales[lane] = d * float32(2*int(local)+1)
				deltas[lane] = 0.125
				if high&0x08 != 0 {
					deltas[lane] = -0.125
				}
				grids[lane] = iq1sGrid[index]
			}
			a = dot32GridArch(a, grids, 0, scales, deltas, 1, x[32*g:32*g+32])
		}
		return a, true
	}
	return a, false
}

// rowDot computes sum_c W[row,c]*x[c] streaming block by block.
// scratch (len >= blockElems) is reused across blocks and rows.
func (q *quantMatrix) rowDot(row int, x, scratch []float32) float32 {
	if q.scalar {
		return q.scalarRowDot(row, x, scratch)
	}
	info := q.info
	blocksPerRow := q.cols / info.blockElems
	rowBytes := blocksPerRow * info.blockBytes
	data := q.data[row*rowBytes : (row+1)*rowBytes]
	if simdEnabled && fusedQuantSupported(q.typ) {
		var a dotAcc
		for b := 0; b < blocksPerRow; b++ {
			a, _ = fusedBlockDot(q.typ,
				data[b*info.blockBytes:(b+1)*info.blockBytes],
				x[b*info.blockElems:(b+1)*info.blockElems], a)
		}
		return a.sum()
	}
	scratch = scratch[:info.blockElems]
	var a dotAcc
	for b := 0; b < blocksPerRow; b++ {
		q.decode(data[b*info.blockBytes:(b+1)*info.blockBytes], scratch)
		a = a.add(scratch, x[b*info.blockElems:(b+1)*info.blockElems])
	}
	return a.sum()
}

// rowPairDot dots two rows interleaved block by block. The dotAcc
// f64 accumulator chain is latency-bound (NEON VFMLA / AVX addpd
// latency per 4 columns, bit-identity forbids reassociating one
// row's sum), so a single row leaves the FP pipes idle between
// dependent adds; two independent rows hide that latency and the
// dequant latency behind each other. Each row's accumulation order
// is untouched: results are bit-identical to two rowDot calls.
func (q *quantMatrix) rowPairDot(r0, r1 int, x []float32, scratch0, scratch1 []float32) (float32, float32) {
	if q.scalar {
		v0, v1 := q.f32RowView(r0), q.f32RowView(r1)
		if v0 != nil && v1 != nil {
			var a0, a1 dotAcc
			for c := 0; c < q.cols; c += scalarChunkElems {
				n := scalarChunkElems
				if c+n > q.cols {
					n = q.cols - c
				}
				a0 = a0.add(v0[c:c+n], x[c:c+n])
				a1 = a1.add(v1[c:c+n], x[c:c+n])
			}
			return a0.sum(), a1.sum()
		}
		var a0, a1 dotAcc
		for c := 0; c < q.cols; c += scalarChunkElems {
			n := scalarChunkElems
			if c+n > q.cols {
				n = q.cols - c
			}
			decodeScalarChunk(q.typ, q.data, r0*q.cols+c, scratch0[:n])
			a0 = a0.add(scratch0[:n], x[c:c+n])
			decodeScalarChunk(q.typ, q.data, r1*q.cols+c, scratch1[:n])
			a1 = a1.add(scratch1[:n], x[c:c+n])
		}
		return a0.sum(), a1.sum()
	}
	info := q.info
	blocksPerRow := q.cols / info.blockElems
	rowBytes := blocksPerRow * info.blockBytes
	d0 := q.data[r0*rowBytes : (r0+1)*rowBytes]
	d1 := q.data[r1*rowBytes : (r1+1)*rowBytes]
	if simdEnabled && fusedQuantSupported(q.typ) {
		var a0, a1 dotAcc
		for b := 0; b < blocksPerRow; b++ {
			xs := x[b*info.blockElems : (b+1)*info.blockElems]
			a0, _ = fusedBlockDot(q.typ, d0[b*info.blockBytes:(b+1)*info.blockBytes], xs, a0)
			a1, _ = fusedBlockDot(q.typ, d1[b*info.blockBytes:(b+1)*info.blockBytes], xs, a1)
		}
		return a0.sum(), a1.sum()
	}
	s0 := scratch0[:info.blockElems]
	s1 := scratch1[:info.blockElems]
	var a0, a1 dotAcc
	for b := 0; b < blocksPerRow; b++ {
		xs := x[b*info.blockElems : (b+1)*info.blockElems]
		q.decode(d0[b*info.blockBytes:(b+1)*info.blockBytes], s0)
		a0 = a0.add(s0, xs)
		q.decode(d1[b*info.blockBytes:(b+1)*info.blockBytes], s1)
		a1 = a1.add(s1, xs)
	}
	return a0.sum(), a1.sum()
}

// rowRangeDot dots rows [start,end) into out, two rows at a time,
// reusing the worker's scratch pair across grabs.
func (q *quantMatrix) rowRangeDot(start, end int, x, out, scratch0, scratch1 []float32) {
	r := start
	for ; r+2 <= end; r += 2 {
		out[r], out[r+1] = q.rowPairDot(r, r+1, x, scratch0, scratch1)
	}
	if r < end {
		out[r] = q.rowDot(r, x, scratch0)
	}
}

// grabRows is the dynamic-scheduling quantum: ~16K elements per
// grab, so a fast P-core takes more grabs than a slow E-core
// (static equal chunks straggle on the slowest cluster on M1).
// At the old 64K quantum a 512x2048 expert gate had 16 grabs for
// 8 workers and a 256x2048 router exactly 8: one grab per worker,
// so the slowest (E) core set the barrier time for the whole
// matvec. 16K elements is still ~25us of kernel work per grab
// against a ~20ns atomic, so contention stays negligible while
// the tail shrinks 4x.
func grabRows(cols int) int {
	g := (1 << 14) / max(cols, 1)
	if g < 2 {
		g = 2
	}
	if g > 64 {
		g = 64
	}
	return g
}

// parallelRowRanges runs fn(worker,start,end) over [0,rows) on up
// to workers goroutines with dynamic row grabs. worker identifies
// the goroutine so callers keep scratch buffers per worker (not
// per grab). fn must write only its own range. Serial when
// workers<=1 (worker=0).
func parallelRowRanges(rows, cols, workers int, fn func(worker, start, end int)) {
	if workers <= 1 || rows <= 1 {
		fn(0, 0, rows)
		return
	}
	if workers > rows {
		workers = rows
	}
	grab := grabRows(cols)
	var next atomic.Int64
	work := func(w int) {
		for {
			start := int(next.Add(int64(grab))) - grab
			if start >= rows {
				return
			}
			end := start + grab
			if end > rows {
				end = rows
			}
			fn(w, start, end)
		}
	}
	// The calling goroutine is worker 0: decode issues hundreds of
	// matvecs per token, and spawning a goroutine only to park the
	// caller on wg.Wait is pure scheduler latency. Row results are
	// independent of which worker grabs them, so arithmetic is
	// unchanged.
	var wg sync.WaitGroup
	for w := 1; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			work(w)
		}(w)
	}
	work(0)
	wg.Wait()
}

// workersFor caps parallelWorkers by an explicit budget (<=0 = the
// global computeWorkers budget). Nested callers (8 routed experts
// computing concurrently) pass a small budget so pools do not
// multiply: 8 experts x 8 matvec workers on 8 cores was 64
// runnable goroutines thrashing caches.
func workersFor(rows, work, maxWorkers int) int {
	workers := parallelWorkers(rows, work)
	if maxWorkers > 0 && workers > maxWorkers {
		workers = maxWorkers
	}
	return workers
}

// scratchSet is one matvec call's per-worker dequant scratch:
// buf holds 2*scratchLen floats per worker, sc indexes it.
type scratchSet struct {
	buf []float32
	sc  [][2][]float32
}

// scratchPool recycles scratchSets across matvec calls. Sizes vary
// with worker count and block geometry, so getScratchSet grows the
// pooled set when needed and putScratchSet keeps it only if it is
// not absurdly large for the common case.
var scratchPool sync.Pool

func getScratchSet(workers, scratchLen int) *scratchSet {
	var set *scratchSet
	if v := scratchPool.Get(); v != nil {
		set = v.(*scratchSet)
	} else {
		set = &scratchSet{}
	}
	if need := workers * 2 * scratchLen; cap(set.buf) < need {
		set.buf = make([]float32, need)
	} else {
		set.buf = set.buf[:need]
	}
	if cap(set.sc) < workers {
		set.sc = make([][2][]float32, workers)
	} else {
		set.sc = set.sc[:workers]
	}
	return set
}

func putScratchSet(set *scratchSet) {
	if cap(set.buf) <= 1<<16 {
		scratchPool.Put(set)
	}
}

// matvec computes q @ x, parallel over rows like matvecParallel. Each
// worker owns one block-sized scratch; nothing rows*cols-sized is ever
// allocated. len(x) must be exactly cols: unlike the legacy matvec it
// does not silently truncate, because a short x here is a shape bug in
// the caller, not a partial dot product anyone wants.
func (q *quantMatrix) matvec(x []float32) ([]float32, error) {
	return q.matvecW(x, 0)
}

func (q *quantMatrix) matvecW(x []float32, maxWorkers int) ([]float32, error) {
	if len(x) != q.cols {
		return nil, fmt.Errorf("quantMatrix %s %dx%d: x has %d values", ggmlTypes[q.typ].name, q.rows, q.cols, len(x))
	}
	out := make([]float32, q.rows)
	if q.rows == 0 {
		return out, nil
	}
	start := time.Now()
	defer func() { recordCompute(time.Since(start), int64(q.rows)*int64(q.cols)) }()
	// Opt-in GPU dispatch (explicit LIGHTLLAMA_BACKEND=metal|cuda|
	// vulkan, resident buffers; gpu_dispatch.go). False = CPU below,
	// which recomputes in full, so fallback is always exact CPU math.
	if gpuTryMatVec(q, x, out) {
		return out, nil
	}
	q.matvecCPUInto(x, out, maxWorkers)
	return out, nil
}

// matvecCPUInto is also the recovery path for an entire failed
// grouped GPU operation: never use partially written GPU results.
func (q *quantMatrix) matvecCPUInto(x, out []float32, maxWorkers int) {
	workers := workersFor(q.rows, q.rows*q.cols, maxWorkers)
	scratchLen := max(q.info.blockElems, scalarChunkElems)
	// Scratch comes from a pool: decode issues ~800 matvecs/token
	// and the per-call scratch allocations were pure GC churn (the
	// output slice is the only allocation the caller owns).
	// Buffers are fully overwritten per block, so reuse changes no
	// arithmetic.
	nw := max(workers, 1)
	set := getScratchSet(nw, scratchLen)
	defer putScratchSet(set)
	for i := 0; i < nw; i++ {
		set.sc[i][0] = set.buf[i*2*scratchLen : (i*2+1)*scratchLen]
		set.sc[i][1] = set.buf[(i*2+1)*scratchLen : (i*2+2)*scratchLen]
	}
	sc := set.sc
	parallelRowRanges(q.rows, q.cols, workers, func(w, s, e int) {
		q.rowRangeDot(s, e, x, out, sc[w][0], sc[w][1])
	})
}

// transposeBatch lays xs out column-major ([cols][n]) so the matmat
// inner loop walks one column's n values contiguously instead of
// striding across n separate vectors. Cost is cols*n copies, trivial
// next to the rows*cols*n dot products it feeds.
func transposeBatch(xs [][]float32, cols int) []float32 {
	return transposeBatchStride(xs, cols, len(xs))
}

// transposeBatchStride is transposeBatch with a padded column stride:
// positions >= len(xs) stay zero. Padding the batch to a multiple of
// 4 (matmatPad) keeps every matmatAxpy call on the SIMD path — the
// scalar tail for n%4 positions otherwise runs per weight column
// (n=23: 3 scalar positions against 20 vectorised, ~13% of the work
// at scalar speed). Padded sums accumulate w*0 and are discarded by
// matmatFinishStride; real positions see identical arithmetic.
func transposeBatchStride(xs [][]float32, cols, stride int) []float32 {
	xt := make([]float32, cols*stride)
	// Tiled by columns: the naive order writes xt with stride-sized
	// jumps for every element (one cache line per write at stride
	// 32); a 32-column tile keeps both sides cache-resident.
	const tile = 32
	for c0 := 0; c0 < cols; c0 += tile {
		c1 := c0 + tile
		if c1 > cols {
			c1 = cols
		}
		for p, x := range xs {
			for c := c0; c < c1 && c < len(x); c++ {
				xt[c*stride+p] = x[c]
			}
		}
	}
	return xt
}

// matmatPad rounds a batch size up to a multiple of 4 for SIMD axpy.
// Small batches keep their exact size: padding n=5 to 8 would add
// 60% work to save a 1-wide tail, padding n=23 to 24 adds 4%.
func matmatPad(n int) int {
	if n >= 8 {
		return (n + 3) &^ 3
	}
	return n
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
		// Vectorised across positions p (dot_simd.go); each acc[p]
		// still accumulates columns ascending, bit-identical.
		matmatAxpy(acc, wv, xc)
	}
}

// matmatRowBlock is how many weight rows share one pass over the
// transposed batch. Row-at-a-time matmat re-reads xt (cols*n floats,
// 256 KiB at 2048x32) from L2/L3 for every row; blocking 4 rows keeps
// each xt column in L1 while it is applied to all 4 rows' sums.
// Accumulation order per (row, position) is untouched — columns still
// ascend into the same [4][n] sums — so results stay bit-identical.
const matmatRowBlock = 4

// matmatSegmentMulti is matmatSegment for a block of rows sharing xt:
// ws[r] is row r's decoded segment (same columns for every r),
// sums[r] its [4][n] accumulators. Only the first len(ws) rows run;
// callers pass ws/sums trimmed to the block's row count.
func matmatSegmentMulti(sums [][]float64, n, col0, mainCols int, ws [][]float32, xt []float32) {
	for c := range ws[0] {
		col := col0 + c
		k := 0
		if col < mainCols {
			k = col & 3
		}
		xc := xt[col*n : (col+1)*n]
		off := k * n
		for r, w := range ws {
			matmatAxpy(sums[r][off:off+n], w[c], xc)
		}
	}
}

// matmatFinish combines the [4][n] sums into out[p][r] in dotAcc order.
func matmatFinish(sums []float64, n, r int, out [][]float32) {
	matmatFinishStride(sums, n, n, r, out)
}

// matmatFinishStride is matmatFinish for padded sums ([4][stride],
// only the first n positions are real).
func matmatFinishStride(sums []float64, stride, n, r int, out [][]float32) {
	s0, s1 := sums[0:stride], sums[stride:2*stride]
	s2, s3 := sums[2*stride:3*stride], sums[3*stride:4*stride]
	for p := 0; p < n; p++ {
		out[p][r] = float32((s0[p] + s1[p]) + (s2[p] + s3[p]))
	}
}

func (q *quantMatrix) matmat(xs [][]float32) ([][]float32, error) {
	return q.matmatW(xs, 0)
}

func (q *quantMatrix) matmatW(xs [][]float32, maxWorkers int) ([][]float32, error) {
    if len(xs)>1 && speedEnvEnabled("LIGHTLLAMA_METAL_PREFILL_MULTI") {
        if d:=gpuDispatcherFor();d!=nil {
            started:=time.Now()
            if out,ok:=d.tryMulti(q,xs);ok {recordCompute(time.Since(started),int64(q.rows)*int64(q.cols)*int64(len(xs)));return out,nil}
        }
    }
	// Decode is a batch of one (hcMix/qsaStep/moeStep all route
	// through their Batch forms): matmatAxpy over n<4 positions has
	// main=n&^3=0, i.e. scalar Go with a function call per weight
	// element and no NEON/AVX at all — measured 8-17x slower than
	// matvec on Qwen4 shapes in the VM. Repeated matvec re-decodes
	// each block n times but dots with SIMD; it wins for n<4 and is
	// bit-identical by the matmat contract.
	// With the fused AVX2 quant dot the crossover moves up: matmat
	// has a ~60ms floor on 2048x2048 (one axpy call per weight
	// column per row) while fused matvec is ~4ms/position, so
	// repeated matvec wins to n=14 and matmat from n=16 (VM,
	// Q4_K/Q5_0/Q8_0; IQ types without fused keep the n<4 rule —
	// their matmat already wins at n=8).
	matvecBelow := 4
	if simdEnabled && fusedQuantSupported(q.typ) && fusedQuantSupported(12) {
		matvecBelow = 16
	}
	if len(xs) < matvecBelow {
		out := make([][]float32, len(xs))
		for i, x := range xs {
			v, err := q.matvecW(x, maxWorkers)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	}
	if len(xs) > matmatChunk {
		out := make([][]float32, 0, len(xs))
		for start := 0; start < len(xs); start += matmatChunk {
			end := start + matmatChunk
			if end > len(xs) {
				end = len(xs)
			}
			part, err := q.matmatW(xs[start:end], maxWorkers)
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
	start := time.Now()
	defer func() { recordCompute(time.Since(start), int64(q.rows)*int64(q.cols)*int64(n)) }()
	stride := matmatPad(n)
	xt := transposeBatchStride(xs, q.cols, stride)
	info := q.info
	blocksPerRow := q.cols / info.blockElems
	rowBytes := blocksPerRow * info.blockBytes
	mainCols := q.cols &^ 3
	workers := workersFor(q.rows, q.rows*q.cols*n, maxWorkers)
	segLen := info.blockElems
	if q.scalar {
		segLen = q.cols // scalar rows decode whole, segment = row
	}
	type matmatBufs struct {
		scratches [][]float32
		sums      [][]float64
	}
	bufs := make([]matmatBufs, max(workers, 1))
	for i := range bufs {
		bufs[i].scratches = make([][]float32, matmatRowBlock)
		bufs[i].sums = make([][]float64, matmatRowBlock)
		for r := range bufs[i].scratches {
			bufs[i].scratches[r] = make([]float32, segLen)
			bufs[i].sums[r] = make([]float64, 4*stride)
		}
	}
	rowRange := func(worker, start, end int) {
		scratches := bufs[worker].scratches
		sums := bufs[worker].sums
		for rs := start; rs < end; rs += matmatRowBlock {
			rows := matmatRowBlock
			if rs+rows > end {
				rows = end - rs
			}
			for r := 0; r < rows; r++ {
				clear(sums[r])
			}
			if q.scalar {
				for r := 0; r < rows; r++ {
					_ = q.rowInto(rs+r, scratches[r])
				}
				matmatSegmentMulti(sums[:rows], stride, 0, mainCols, scratches[:rows], xt)
			} else {
				for b := 0; b < blocksPerRow; b++ {
					for r := 0; r < rows; r++ {
						data := q.data[(rs+r)*rowBytes+b*info.blockBytes:]
						q.decode(data[:info.blockBytes], scratches[r])
					}
					matmatSegmentMulti(sums[:rows], stride, b*info.blockElems, mainCols, scratches[:rows], xt)
				}
			}
			for r := 0; r < rows; r++ {
				matmatFinishStride(sums[r], stride, n, rs+r, out)
			}
		}
	}
	parallelRowRanges(q.rows, q.cols*n, workers, rowRange)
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
		dst = dst[:q.cols]
		if view := q.f32RowView(row); view != nil {
			copy(dst, view)
		} else {
			decodeScalarChunk(q.typ, q.data, row*q.cols, dst)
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
	trunk *gpuTrunkWeight // optional GPU-only identity with exact host fallback
	f32  []float32
	q    *quantMatrix
	rows int
	cols int
}

func (w weightMatrix) present() bool { return w.q != nil || w.f32 != nil || w.trunk != nil }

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
	return w.matvecW(x, rows, cols, 0)
}

func (w weightMatrix) matvecW(x []float32, rows, cols, maxWorkers int) ([]float32, error) {
	if w.trunk!=nil {
		if w.rows!=rows || w.cols!=cols || len(x)!=cols {return nil,fmt.Errorf("resident trunk projection shape mismatch")}
		if out,ok:=w.trunk.d.runTrunkVec(w,x);ok {return out,nil}
		gpuTrunkFallbacks.Add(1)
		host,err:=w.trunk.load();if err!=nil{return nil,err}
		return host.matvecW(x,rows,cols,maxWorkers)
	}
	if w.q != nil {
		if w.q.rows != rows || w.q.cols != cols {
			return nil, fmt.Errorf("weightMatrix %s stored %dx%d, caller wants %dx%d",
				ggmlTypes[w.q.typ].name, w.q.rows, w.q.cols, rows, cols)
		}
		return w.q.matvecW(x, maxWorkers)
	}
	if w.f32 == nil {
		return nil, fmt.Errorf("weightMatrix: absent matrix used as %dx%d", rows, cols)
	}
	if len(w.f32) < rows*cols {
		return nil, fmt.Errorf("weightMatrix: %d float32 values, want %dx%d", len(w.f32), rows, cols)
	}
	start := time.Now()
	defer func() { recordCompute(time.Since(start), int64(rows)*int64(cols)) }()
	return matvecParallelW(w.f32, x, rows, cols, maxWorkers), nil
}

// matmat is matvec for a batch of input vectors (prefill positions):
// out[p] = w @ xs[p], bit-identical to calling matvec per position in
// either resident form. The quantized form decodes each block once for
// the whole batch (quantMatrix.matmat); the float32 form walks each
// weight row once against the transposed batch instead of re-reading
// the matrix per position.
func (w weightMatrix) matmat(xs [][]float32, rows, cols int) ([][]float32, error) {
	return w.matmatW(xs, rows, cols, 0)
}

func (w weightMatrix) matmatW(xs [][]float32, rows, cols, maxWorkers int) ([][]float32, error) {
	if w.trunk!=nil {
		if len(xs)==1 {out,err:=w.matvecW(xs[0],rows,cols,maxWorkers);if err!=nil{return nil,err};return [][]float32{out},nil}
		if w.rows!=rows || w.cols!=cols {return nil,fmt.Errorf("resident trunk projection shape mismatch")}
		if out,ok:=w.trunk.d.runTrunkMulti(w,xs);ok{return out,nil}
		gpuTrunkFallbacks.Add(1)
		host,err:=w.trunk.load();if err!=nil{return nil,err}
		return host.matmatW(xs,rows,cols,maxWorkers)
	}
	if w.q != nil {
		if w.q.rows != rows || w.q.cols != cols {
			return nil, fmt.Errorf("weightMatrix %s stored %dx%d, caller wants %dx%d",
				ggmlTypes[w.q.typ].name, w.q.rows, w.q.cols, rows, cols)
		}
		return w.q.matmatW(xs, maxWorkers)
	}
	if len(xs) < 4 { // scalar-axpy trap, see quantMatrix.matmatW
		out := make([][]float32, len(xs))
		for i, x := range xs {
			if len(x) != cols {
				return nil, fmt.Errorf("weightMatrix %dx%d: xs[%d] has %d values", rows, cols, i, len(x))
			}
			v, err := w.matvecW(x, rows, cols, maxWorkers)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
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
			part, err := w.matmatW(xs[start:end], rows, cols, maxWorkers)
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
	start := time.Now()
	defer func() { recordCompute(time.Since(start), int64(rows)*int64(cols)*int64(n)) }()
	stride := matmatPad(n)
	xt := transposeBatchStride(xs, cols, stride)
	mainCols := cols &^ 3
	workers := workersFor(rows, rows*cols*n, maxWorkers)
	type f32Bufs struct {
		sums [][]float64
		ws   [][]float32
	}
	bufs := make([]f32Bufs, max(workers, 1))
	for i := range bufs {
		bufs[i].sums = make([][]float64, matmatRowBlock)
		bufs[i].ws = make([][]float32, matmatRowBlock)
		for r := range bufs[i].sums {
			bufs[i].sums[r] = make([]float64, 4*stride)
		}
	}
	rowRange := func(worker, start, end int) {
		sums := bufs[worker].sums
		ws := bufs[worker].ws
		for rs := start; rs < end; rs += matmatRowBlock {
			rows := matmatRowBlock
			if rs+rows > end {
				rows = end - rs
			}
			for r := 0; r < rows; r++ {
				clear(sums[r])
				ws[r] = w.f32[(rs+r)*cols : (rs+r+1)*cols]
			}
			matmatSegmentMulti(sums[:rows], stride, 0, mainCols, ws[:rows], xt)
			for r := 0; r < rows; r++ {
				matmatFinishStride(sums[r], stride, n, rs+r, out)
			}
		}
	}
	parallelRowRanges(rows, cols*n, workers, rowRange)
	return out, nil
}

// ffnWeightMatrices is ffn() over weightMatrix gate/up/down:
// silu(gate@x) * (up@x) then down@mid, same arithmetic order as ffn.
func ffnWeightMatrices(x []float32, gate, up, down weightMatrix, hidden, inter int) ([]float32, error) {
	return ffnWeightMatricesW(x, gate, up, down, hidden, inter, 0)
}

func ffnWeightMatricesW(x []float32, gate, up, down weightMatrix, hidden, inter, maxWorkers int) ([]float32, error) {
	if gate.trunk!=nil || up.trunk!=nil || down.trunk!=nil {
		if gate.trunk!=nil && up.trunk!=nil && down.trunk!=nil && len(x)==hidden &&
			gate.rows==inter && gate.cols==hidden && up.rows==inter && up.cols==hidden && down.rows==hidden && down.cols==inter {
			if out,ok:=gate.trunk.d.runTrunkFFN(gate,up,down,x);ok {return out,nil}
		}
		for _,w:=range []*weightMatrix{&gate,&up,&down} {
			if w.trunk!=nil {
				gpuTrunkFallbacks.Add(1)
				host,err:=w.trunk.load();if err!=nil{return nil,err};*w=host
			}
		}
	}
	if gate.q != nil && up.q != nil && down.q != nil &&
		len(x) == hidden && gate.q.rows == inter && gate.q.cols == hidden &&
		up.q.rows == inter && up.q.cols == hidden && down.q.rows == hidden && down.q.cols == inter {
		if out, ok := gpuTryFFN(gate.q, up.q, down.q, x); ok {
			return out, nil
		}
	}
	g, err := gate.matvecW(x, inter, hidden, maxWorkers)
	if err != nil {
		return nil, fmt.Errorf("ffn gate: %w", err)
	}
	u, err := up.matvecW(x, inter, hidden, maxWorkers)
	if err != nil {
		return nil, fmt.Errorf("ffn up: %w", err)
	}
	for i := range g {
		g[i] = silu(g[i]) * u[i]
	}
	out, err := down.matvecW(g, hidden, inter, maxWorkers)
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
	return ffnWeightMatricesBatchW(xs, gate, up, down, hidden, inter, 0)
}

func ffnWeightMatricesBatchW(xs [][]float32, gate, up, down weightMatrix, hidden, inter, maxWorkers int) ([][]float32, error) {
	// Qwen4 decode uses the batch form even for a single position.
	// Route that case through the fused resident Metal FFN, rather
	// than dispatching three independent matvecs and a CPU SiLU.
	if len(xs) == 1 {
		out, err := ffnWeightMatricesW(xs[0], gate, up, down, hidden, inter, maxWorkers)
		if err != nil { return nil, err }
		return [][]float32{out}, nil
	}
	if gate.trunk!=nil && up.trunk!=nil && down.trunk!=nil && gate.rows==inter && gate.cols==hidden &&
		up.rows==inter && up.cols==hidden && down.rows==hidden && down.cols==inter {
		if out,ok:=gate.trunk.d.runTrunkMultiFFN(gate,up,down,xs);ok{return out,nil}
	}
	if gate.q!=nil && up.q!=nil && down.q!=nil && gate.q.rows==inter && gate.q.cols==hidden &&
		up.q.rows==inter && up.q.cols==hidden && down.q.rows==hidden && down.q.cols==inter {
		if d:=gpuDispatcherFor();d!=nil {if out,ok:=d.tryMultiFFN(gate.q,up.q,down.q,xs);ok{return out,nil}}
	}
	g, err := gate.matmatW(xs, inter, hidden, maxWorkers)
	if err != nil {
		return nil, fmt.Errorf("ffn gate: %w", err)
	}
	u, err := up.matmatW(xs, inter, hidden, maxWorkers)
	if err != nil {
		return nil, fmt.Errorf("ffn up: %w", err)
	}
	for p := range g {
		for i := range g[p] {
			g[p][i] = silu(g[p][i]) * u[p][i]
		}
	}
	out, err := down.matmatW(g, hidden, inter, maxWorkers)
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
