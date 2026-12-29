package gpu

// CPU reference implementation of the GPU kernel semantics.
//
// This is NOT GPU execution and must never be reported as such. It
// exists so that (a) Select always has an honest fallback, and
// (b) a hardware run can diff every GPU op against a known-good
// oracle. Accumulation is float32 sequential per row, matching the
// shaders' float32 arithmetic up to reduction order (hardware tests
// must use a tolerance, not bit equality).
//
// The GGML block decoders below are written from the format layout
// independently of cmd/lightllama's dequantizers; a test in
// cmd/lightllama cross-checks the two on random blocks.

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/dunkelness/lightllama/internal/iqgrid"
)

// Reference is the CPU Backend.
type Reference struct{}

func NewReference() *Reference { return &Reference{} }

func (r *Reference) Kind() Kind                { return KindCPU }
func (r *Reference) Available() (bool, string) { return true, "CPU reference (not GPU execution)" }
func (r *Reference) Close() error              { return nil }

// f16ToF32 decodes an IEEE half, mirroring the shader helper.
func f16ToF32(h uint16) float32 {
	sign := float32(1)
	if h&0x8000 != 0 {
		sign = -1
	}
	exp := int(h>>10) & 0x1f
	frac := float32(h & 0x3ff)
	switch {
	case exp == 0:
		return sign * frac * (1.0 / 16777216.0) // subnormal: frac * 2^-24
	case exp == 31:
		if frac == 0 {
			return sign * float32(math.Inf(1))
		}
		return float32(math.NaN())
	default:
		return sign * (1 + frac/1024) * float32(math.Ldexp(1, exp-15))
	}
}

func scaleMinK4(j int, scales []byte) (sc, mn uint8) {
	if j < 4 {
		return scales[j] & 63, scales[j+4] & 63
	}
	return (scales[j+4] & 0x0f) | ((scales[j-4] >> 6) << 4),
		(scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
}

// dequantBlock decodes one GGML block into out (len >= block elems).
func dequantBlock(typ uint32, block []byte, out []float32) {
	switch typ {
	case TypeF32:
		out[0] = math.Float32frombits(binary.LittleEndian.Uint32(block))
	case TypeF16:
		out[0] = f16ToF32(binary.LittleEndian.Uint16(block))
	case TypeBF16:
		out[0]=math.Float32frombits(uint32(binary.LittleEndian.Uint16(block))<<16)
	case TypeQ4_0, TypeIQ4_NL:
		d := f16ToF32(binary.LittleEndian.Uint16(block))
		codebook := [16]int8{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
		for i := 0; i < 32; i++ {
			code := (block[2+i%16] >> uint(4*(i/16))) & 15
			if typ == TypeIQ4_NL {
				out[i] = d * float32(codebook[code])
			} else {
				out[i] = d * float32(int(code)-8)
			}
		}
	case TypeQ8_0:
		d := f16ToF32(binary.LittleEndian.Uint16(block))
		for i := 0; i < 32; i++ {
			out[i] = d * float32(int8(block[2+i]))
		}
	case TypeQ4_K:
		d := f16ToF32(binary.LittleEndian.Uint16(block))
		dmin := f16ToF32(binary.LittleEndian.Uint16(block[2:]))
		scales, qs := block[4:16], block[16:144]
		for i := 0; i < 256; i++ {
			g, w := i/64, i%64
			var sub int
			var nib uint8
			if w < 32 {
				sub, nib = 2*g, qs[g*32+w]&0x0f
			} else {
				sub, nib = 2*g+1, qs[g*32+w-32]>>4
			}
			sc, mn := scaleMinK4(sub, scales)
			out[i] = d*float32(sc)*float32(nib) - dmin*float32(mn)
		}
    case TypeQ5_K:
        d:=f16ToF32(binary.LittleEndian.Uint16(block))
        dmin:=f16ToF32(binary.LittleEndian.Uint16(block[2:]))
        for i:=0;i<256;i++ {
            g,j:=i/64,i%64
            sub:=2*g+j/32
            nib:=(block[48+32*g+j%32]>>uint(4*(j/32)))&15
            high:=(block[16+j%32]>>uint(sub))&1
            sc,mn:=scaleMinK4(sub,block[4:16])
            out[i]=d*float32(sc)*float32(nib|high<<4)-dmin*float32(mn)
        }
	case TypeIQ1_S:
		d := f16ToF32(binary.LittleEndian.Uint16(block))
		for pos := 0; pos < 256; pos++ {
			g, lane, j := pos/32, (pos/8)%4, pos%8
			hi := binary.LittleEndian.Uint16(block[34+2*g:])
			idx := int(block[2+pos/8]) | int((hi>>uint(3*lane))&7)<<8
			delta := float32(0.125)
			if hi&0x8000 != 0 {
				delta = -delta
			}
			code := int8(iqgrid.IQ1S[idx] >> uint(8*j))
			out[pos] = (d * float32(2*int((hi>>12)&7)+1)) * (float32(code)+delta)
		}
	case TypeIQ3_S:
		d := f16ToF32(binary.LittleEndian.Uint16(block))
		for pos := 0; pos < 256; pos++ {
			g, i, j := pos/32, pos/8, pos%8
			local := (block[106+g/2] >> uint(4*(g%2))) & 15
			idx := int(block[2+pos/4]) | int((block[66+g]>>uint((pos/4)%8))&1)<<8
			w := (d * float32(1+2*int(local))) * float32(uint8(iqgrid.IQ3S[idx]>>uint(8*(j%4))))
			if block[74+i]&(1<<uint(j)) != 0 {
				w = -w
			}
			out[pos] = w
		}

    case TypeIQ2_XXS,TypeIQ2_XS,TypeIQ2_S,TypeIQ3_XXS:
        d:=f16ToF32(binary.LittleEndian.Uint16(block))
        for pos:=0;pos<256;pos++ {
            g,i,lane,j:=pos/32,pos/8,(pos/8)%4,pos%8
            var scale float32
            var code, signs uint8
            switch typ {
            case TypeIQ2_XXS:
                aux:=binary.LittleEndian.Uint32(block[6+8*g:])
                scale=d*(0.5+float32(aux>>28))*0.25
                code=uint8(iqgrid.IQ2XXS[block[2+8*g+lane]]>>uint(8*j))
                signs=iqgrid.SignsIQ2XS[(aux>>uint(7*lane))&127]
            case TypeIQ2_XS:
                word:=binary.LittleEndian.Uint16(block[2+2*i:])
                scale=d*(0.5+float32((block[66+g]>>uint(4*(lane/2)))&15))*0.25
                code=uint8(iqgrid.IQ2XS[word&511]>>uint(8*j))
                signs=iqgrid.SignsIQ2XS[word>>9]
            case TypeIQ2_S:
                index:=int(block[2+i])|int((block[66+g]>>uint(2*lane))&3)<<8
                scale=d*(0.5+float32((block[74+g]>>uint(4*(lane/2)))&15))*0.25
                code=uint8(iqgrid.IQ2S[index]>>uint(8*j))
                signs=block[34+i]
            case TypeIQ3_XXS:
                aux:=binary.LittleEndian.Uint32(block[66+4*g:])
                scale=d*(0.5+float32(aux>>28))*0.5
                code=uint8(iqgrid.IQ3XXS[block[2+2*i+j/4]]>>uint(8*(j%4)))
                signs=iqgrid.SignsIQ2XS[(aux>>uint(7*lane))&127]
            }
            w:=scale*float32(code)
            if signs&(1<<uint(j))!=0 {w=-w}
            out[pos]=w
        }
    case TypeIQ1_M:
        var words [4]uint16
        var dbits uint16
        for n:=range words {words[n]=binary.LittleEndian.Uint16(block[48+n*2:]);dbits|=(words[n]>>12)<<uint(4*n)}
        d:=f16ToF32(dbits)
        for pos:=0;pos<256;pos++ {
            g,i,lane,j:=pos/32,pos/8,(pos/8)%4,pos%8
            high:=block[32+i/2]>>uint(4*(i%2))
            index:=int(block[i])|int(high&7)<<8
            local:=(words[g/2]>>uint(6*(g%2)+3*(lane/2)))&7
            scale:=d*float32(2*local+1)
            delta:=float32(0.125);if high&8!=0 {delta=-delta}
            out[pos]=scale*(float32(int8(iqgrid.IQ1S[index]>>uint(8*j)))+delta)
        }
    case TypeIQ4_XS:
        d:=f16ToF32(binary.LittleEndian.Uint16(block))
        hi:=binary.LittleEndian.Uint16(block[2:])
        codebook:=[16]int8{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}
        for pos:=0;pos<256;pos++ {
            g,j:=pos/32,pos%32
            local:=int((block[4+g/2]>>uint(4*(g%2)))&15)|int((hi>>uint(2*g))&3)<<4
            code:=(block[8+16*g+j%16]>>uint(4*(j/16)))&15
            out[pos]=d*float32(local-32)*float32(codebook[code])
        }
	case TypeQ6_K:
		ql, qh, scales := block[0:128], block[128:192], block[192:208]
		d := f16ToF32(binary.LittleEndian.Uint16(block[208:]))
		for i := 0; i < 256; i++ {
			half, rem := i/128, i%128
			quad, l := rem/32, rem%32
			qlIdx := half*64 + (quad%2)*32 + l
			qhByte := qh[half*32+l]
			var q int
			switch quad {
			case 0:
				q = int(ql[qlIdx]&0x0f) | (int(qhByte&0x03) << 4)
			case 1:
				q = int(ql[qlIdx]&0x0f) | (int((qhByte>>2)&0x03) << 4)
			case 2:
				q = int(ql[qlIdx]>>4) | (int((qhByte>>4)&0x03) << 4)
			case 3:
				q = int(ql[qlIdx]>>4) | (int((qhByte>>6)&0x03) << 4)
			}
			scale := int8(scales[half*8+l/16+quad*2])
			out[i] = d * float32(scale) * float32(q-32)
		}
	}
}

func (r *Reference) MatVecQ(_ context.Context, typ uint32, weights []byte, rows, cols int, x, out []float32) error {
	p, err := MatVecShape(typ, len(weights), rows, cols, len(x), len(out))
	if err != nil {
		return err
	}
	elems, blockBytes, _ := blockGeometry(typ)
	scratch := make([]float32, elems)
	for row := 0; row < rows; row++ {
		var acc float32
		base := row * int(p.RowStrideBytes)
		for blk := 0; blk < int(p.BlocksPerRow); blk++ {
			dequantBlock(typ, weights[base+blk*blockBytes:], scratch)
			for i := 0; i < elems; i++ {
				acc += scratch[i] * x[blk*elems+i]
			}
		}
		out[row] = acc
	}
	return nil
}

func (r *Reference) RMSNorm(_ context.Context, x, weight []float32, eps float32, out []float32) error {
	if len(weight) != len(x) || len(out) != len(x) || len(x) == 0 {
		return fmt.Errorf("gpu: rmsnorm x=%d weight=%d out=%d", len(x), len(weight), len(out))
	}
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i := range x {
		out[i] = x[i] * inv * weight[i]
	}
	return nil
}

func (r *Reference) Softmax(_ context.Context, x []float32, scale float32, out []float32) error {
	if len(out) != len(x) || len(x) == 0 {
		return fmt.Errorf("gpu: softmax x=%d out=%d", len(x), len(out))
	}
	max := x[0] * scale
	for _, v := range x[1:] {
		if s := v * scale; s > max {
			max = s
		}
	}
	var sum float32
	for i, v := range x {
		out[i] = float32(math.Exp(float64(v*scale - max)))
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return nil
}

func (r *Reference) SiLUMul(_ context.Context, gate, up, out []float32) error {
	if len(up) != len(gate) || len(out) != len(gate) {
		return fmt.Errorf("gpu: silu_mul gate=%d up=%d out=%d", len(gate), len(up), len(out))
	}
	for i := range gate {
		g := gate[i]
		out[i] = g / (1 + float32(math.Exp(float64(-g)))) * up[i]
	}
	return nil
}

// ResidentSupported: the reference keeps an owned copy of the weights
// (upload semantics identical to a device buffer: the caller may
// reuse its slice). It is still CPU execution, never reported as GPU.
func (r *Reference) ResidentSupported() bool { return true }

func (r *Reference) UploadMatVecQ(typ uint32, weights []byte, rows, cols int) (ResidentMatrix, error) {
	if _, err := MatVecShape(typ, len(weights), rows, cols, cols, rows); err != nil {
		return nil, err
	}
	cp := make([]byte, len(weights))
	copy(cp, weights)
	return &referenceResident{typ: typ, weights: cp, rows: rows, cols: cols}, nil
}

type referenceResident struct {
	typ     uint32
	weights []byte
	rows    int
	cols    int
	closed  bool
}

func (m *referenceResident) Bytes() int { return len(m.weights) }

func (m *referenceResident) MatVecQ(ctx context.Context, x, out []float32) error {
	if m.closed {
		return fmt.Errorf("gpu: resident matrix already closed")
	}
	return NewReference().MatVecQ(ctx, m.typ, m.weights, m.rows, m.cols, x, out)
}

func (m *referenceResident) Close() error {
	m.closed = true
	m.weights = nil
	return nil
}
