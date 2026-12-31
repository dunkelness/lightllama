package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"testing"
)

// quantTestData builds deterministic encoded bytes for typ with sane
// (finite, small) scale fields, so equivalence checks compare real
// arithmetic instead of NaN propagation. Payload bytes are seeded-random.
func quantTestData(typ uint32, rows, cols int, seed int64) []byte {
	info := ggmlTypes[typ]
	n := rows * (cols / info.blockElems) * info.blockBytes
	data := make([]byte, n)
	rng := rand.New(rand.NewSource(seed*1000 + int64(typ)))
	for i := range data {
		data[i] = byte(rng.Intn(256))
	}
	putF16 := func(off int, bits uint16) {
		binary.LittleEndian.PutUint16(data[off:], bits)
	}
	if isScalarType(typ) {
		// Clamp exponents so F16/BF16/F64 payloads stay finite.
		for i := 0; i < rows*cols; i++ {
			switch typ {
			case 1: // F16
				v := binary.LittleEndian.Uint16(data[i*2:])
				if (v>>10)&0x1f == 0x1f {
					putF16(i*2, v&0x83ff|0x3c00)
				}
			case 30: // BF16
				v := binary.LittleEndian.Uint16(data[i*2:])
				if (v>>7)&0xff == 0xff {
					putF16(i*2, v&0x807f|0x3f80)
				}
			case 0: // F32: rebuild from a small value
				binary.LittleEndian.PutUint32(data[i*4:],
					math.Float32bits(float32(rng.Intn(200)-100)/64))
			case 28: // F64
				binary.LittleEndian.PutUint64(data[i*8:],
					math.Float64bits(float64(rng.Intn(200)-100)/64))
			}
		}
		return data
	}
	blocks := n / info.blockBytes
	for b := 0; b < blocks; b++ {
		blk := data[b*info.blockBytes:]
		d := uint16(0x3000 + (b%5)*0x0400) // 0.125 .. 0.5 in fp16 steps
		switch typ {
		case 10: // Q2_K: d, dmin at tail
			putF16(b*info.blockBytes+80, d)
			putF16(b*info.blockBytes+82, 0x2c00)
		case 11: // Q3_K: d at tail
			putF16(b*info.blockBytes+108, d)
		case 14: // Q6_K: d at tail
			putF16(b*info.blockBytes+208, d)
		case 15: // Q8_K: fp32 scale
			binary.LittleEndian.PutUint32(blk, math.Float32bits(0.03125))
		case 29: // IQ1_M: d split across top nibbles of scale words
			for k := 0; k < 4; k++ {
				off := b*info.blockBytes + 48 + 2*k
				w := binary.LittleEndian.Uint16(data[off:])
				nib := (uint16(0x3400) >> (4 * uint(k))) & 0x0f
				putF16(off, w&0x0fff|nib<<12)
			}
		default: // d at block head; min/sum second where present
			putF16(b*info.blockBytes, d)
			switch typ {
			case 3, 7: // Q4_1/Q5_1 min
				putF16(b*info.blockBytes+2, 0x2c00)
			case 9: // Q8_1 sum field: must not leak into values
				putF16(b*info.blockBytes+2, 0)
			case 12, 13: // Q4_K/Q5_K dmin
				putF16(b*info.blockBytes+2, 0x2c00)
			}
		}
	}
	return data
}

func quantTestX(cols int, seed float64) []float32 {
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(0.7*math.Sin(seed+float64(i)*0.31) + 0.3*math.Cos(seed*2+float64(i)*0.07))
	}
	return x
}

func assertExact(t *testing.T, what string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s[%d]=%v (bits %08x), want %v (bits %08x): not bit-identical",
				what, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

// Every GGML type: quantized streaming matvec must be bit-identical to
// dequantize-whole-tensor + matvec, in both serial and parallel shapes.
func TestQuantMatvecBitIdenticalAllTypes(t *testing.T) {
	for typ, info := range ggmlTypes {
		for _, shape := range [][2]int{{3, 256}, {129, 512}} {
			rows, cols := shape[0], shape[1]
			if isScalarType(typ) && shape[0] == 3 {
				cols = 100 // scalar rows need no block alignment
			}
			data := quantTestData(typ, rows, cols, 7)
			q, err := newQuantMatrix(typ, data, rows, cols)
			if err != nil {
				t.Fatalf("%s %dx%d: %v", info.name, rows, cols, err)
			}
			x := quantTestX(cols, 1.5)
			got, err := q.matvec(x)
			if err != nil {
				t.Fatalf("%s: %v", info.name, err)
			}
			vals, err := dequantTensor(TensorInfo{Name: "w", Dims: []uint64{uint64(cols), uint64(rows)}, Type: typ}, data)
			if err != nil {
				t.Fatalf("%s dequant: %v", info.name, err)
			}
			assertExact(t, fmt.Sprintf("%s %dx%d vs matvecParallel", info.name, rows, cols),
				got, matvecParallel(vals, x, rows, cols))
			assertExact(t, fmt.Sprintf("%s %dx%d vs matvec", info.name, rows, cols),
				got, matvec(vals, x, rows, cols))
			if q.residentBytes() != len(data) || q.f32Bytes() != rows*cols*4 {
				t.Fatalf("%s resident=%d f32=%d", info.name, q.residentBytes(), q.f32Bytes())
			}
		}
	}
}

// The Into decoders write every element (poisoned scratch) and match the
// allocating wrappers exactly, with zero allocations.
func TestBlockDequantInto(t *testing.T) {
	for typ, info := range ggmlTypes {
		if isScalarType(typ) {
			continue
		}
		data := quantTestData(typ, 1, info.blockElems, 3)
		into, ok := blockDequantizerInto(typ)
		if !ok {
			t.Fatalf("%s: no Into decoder", info.name)
		}
		scratch := make([]float32, info.blockElems)
		for i := range scratch {
			scratch[i] = float32(math.NaN())
		}
		into(data, scratch)
		wrap, _ := blockDequantizer(typ)
		assertExact(t, info.name+" Into", scratch, wrap(data))
		if allocs := testing.AllocsPerRun(20, func() { into(data, scratch) }); allocs != 0 {
			t.Fatalf("%s Into allocates %v/run, want 0", info.name, allocs)
		}
	}
}

func TestQuantMatrixErrors(t *testing.T) {
	if _, err := newQuantMatrix(99, nil, 1, 256); err == nil {
		t.Fatal("unknown type accepted")
	}
	if _, err := newQuantMatrix(12, make([]byte, 144), 1, 100); err == nil {
		t.Fatal("unaligned cols accepted for Q4_K")
	}
	if _, err := newQuantMatrix(12, make([]byte, 100), 1, 256); err == nil {
		t.Fatal("truncated data accepted")
	}
	if _, err := newQuantMatrix(12, make([]byte, 288), 1, 256); err == nil {
		t.Fatal("padded data accepted")
	}
	q, err := newQuantMatrix(19, quantTestData(19, 2, 256, 1), 2, 256)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := q.matvec(make([]float32, 255)); err == nil {
		t.Fatal("short x accepted")
	}
	if err := q.rowInto(2, make([]float32, 256)); err == nil {
		t.Fatal("row out of range accepted")
	}
	var absent weightMatrix
	if _, err := absent.matvec(make([]float32, 4), 4, 4); err == nil {
		t.Fatal("absent weightMatrix accepted")
	}
	wm := weightMatrix{q: q, rows: 2, cols: 256}
	if _, err := wm.matvec(make([]float32, 256), 3, 256); err == nil {
		t.Fatal("shape mismatch accepted")
	}
}

func TestQuantRowInto(t *testing.T) {
	for _, typ := range []uint32{19, 16, 1, 12} { // IQ1_S, IQ2_XXS, F16, Q4_K
		rows, cols := 5, 512
		data := quantTestData(typ, rows, cols, 11)
		q, err := newQuantMatrix(typ, data, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		vals, err := dequantTensor(TensorInfo{Dims: []uint64{uint64(cols), uint64(rows)}, Type: typ}, data)
		if err != nil {
			t.Fatal(err)
		}
		dst := make([]float32, cols)
		if err := q.rowInto(3, dst); err != nil {
			t.Fatal(err)
		}
		assertExact(t, ggmlTypes[typ].name+" row3", dst, vals[3*cols:4*cols])
	}
}

// Memory bound: matvec over a 4096x2048 Q4_K matrix allocates O(rows),
// while dequantize-then-matvec allocates the full float32 tensor.
func TestQuantMatvecMemoryBounded(t *testing.T) {
	rows, cols := 4096, 2048
	data := quantTestData(12, rows, cols, 5)
	q, err := newQuantMatrix(12, data, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	x := quantTestX(cols, 0.5)
	allocOf := func(fn func()) uint64 {
		runtime.GC()
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		fn()
		runtime.ReadMemStats(&after)
		return after.TotalAlloc - before.TotalAlloc
	}
	var got []float32
	quantAlloc := allocOf(func() {
		var err error
		got, err = q.matvec(x)
		if err != nil {
			t.Fatal(err)
		}
	})
	var want []float32
	dequantAlloc := allocOf(func() {
		vals, err := dequantTensor(TensorInfo{Dims: []uint64{uint64(cols), uint64(rows)}, Type: 12}, data)
		if err != nil {
			t.Fatal(err)
		}
		want = matvecParallel(vals, x, rows, cols)
	})
	assertExact(t, "4096x2048 Q4_K", got, want)
	t.Logf("Q4_K 4096x2048: resident=%d B, quant matvec alloc=%d B, dequant+matvec alloc=%d B (f32 tensor=%d B)",
		q.residentBytes(), quantAlloc, dequantAlloc, q.f32Bytes())
	if quantAlloc > 1<<20 {
		t.Fatalf("quant matvec allocated %d B, want < 1 MiB (out=%d B)", quantAlloc, rows*4)
	}
	if dequantAlloc < uint64(q.f32Bytes()) {
		t.Fatalf("dequant+matvec allocated %d B, want >= f32 tensor %d B", dequantAlloc, q.f32Bytes())
	}
}

// Expert slices stay quantized end to end and match the float32 FFN.
func TestExpertWeightsFromSlicesQuantized(t *testing.T) {
	hidden, inter := 256, 256
	names := []string{"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"}
	tensors := make([]TensorInfo, 3)
	slices := make([][]byte, 3)
	vals := make([][]float32, 3)
	for i := range tensors {
		tensors[i] = TensorInfo{Name: names[i], Dims: []uint64{256, 256, 8}, Type: 19} // IQ1_S
		slices[i] = quantTestData(19, inter, hidden, int64(20+i))
		v, err := dequantTensor(TensorInfo{Dims: []uint64{256, 256}, Type: 19}, slices[i])
		if err != nil {
			t.Fatal(err)
		}
		vals[i] = v
	}
	w, err := expertWeightsFromSlices(tensors, slices, hidden, inter)
	if err != nil {
		t.Fatal(err)
	}
	if !w.quantized() || !w.shapesOK() {
		t.Fatalf("expert not quantized/shaped: %+v", w)
	}
	resident := w.QGate.residentBytes() + w.QUp.residentBytes() + w.QDown.residentBytes()
	if want := 3 * 256 * 50; resident != want {
		t.Fatalf("expert resident=%d B, want %d B (f32 would be %d B)", resident, want, 3*hidden*inter*4)
	}
	x := quantTestX(hidden, 2.5)
	got, err := w.run(x)
	if err != nil {
		t.Fatal(err)
	}
	assertExact(t, "IQ1_S expert FFN", got, ffn(x, vals[0], vals[1], vals[2], hidden, inter))
}

// Quantized chunked lm-head matches dequantized logits exactly.
func TestChunkedLMHeadQuantized(t *testing.T) {
	vocab, hidden, chunk := 300, 512, 64
	data := quantTestData(12, vocab, hidden, 9) // Q4_K head
	rowBytes := hidden / 256 * 144
	fetchRaw := func(start, count int) ([]byte, error) {
		return data[start*rowBytes : (start+count)*rowBytes], nil
	}
	h := quantTestX(hidden, 3.5)
	got, err := chunkedLMHeadQuantized(h, vocab, hidden, chunk, 12, fetchRaw)
	if err != nil {
		t.Fatal(err)
	}
	vals, err := dequantTensor(TensorInfo{Dims: []uint64{uint64(hidden), uint64(vocab)}, Type: 12}, data)
	if err != nil {
		t.Fatal(err)
	}
	assertExact(t, "quantized lm-head", got, matvecParallel(vals, h, vocab, hidden))
	bad := func(start, count int) ([]byte, error) { return data[:10], nil }
	if _, err := chunkedLMHeadQuantized(h, vocab, hidden, chunk, 12, bad); err == nil {
		t.Fatal("truncated head chunk accepted")
	}
}

// Resident layer matrices load as raw GGML bytes through getRaw and the
// forward pass is bit-identical to the float32-assembled model.
func TestArchResidentQuantizedLayer(t *testing.T) {
	const hidden, vocab, inter = 256, 4, 256
	info := &GGUFInfo{Metadata: map[string]string{
		"general.architecture":                   "qwen3",
		"qwen3.block_count":                      "1",
		"qwen3.attention.head_count":             "1",
		"qwen3.attention.head_count_kv":          "1",
		"qwen3.attention.key_length":             "256",
		"qwen3.rope.freq_base":                   "10000",
		"qwen3.attention.layer_norm_rms_epsilon": "1e-06",
	}}
	embd := seqVals(vocab*hidden, 1)
	matNames := []string{"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
		"blk.0.attn_output.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"}
	raw := map[string][]byte{}
	tensors := map[string][]float32{"token_embd.weight": embd, "output_norm.weight": ones(hidden),
		"blk.0.attn_norm.weight": ones(hidden), "blk.0.ffn_norm.weight": ones(hidden)}
	info.Tensors = append(info.Tensors,
		TensorInfo{Name: "token_embd.weight", Dims: []uint64{hidden, vocab}, Type: 0},
		TensorInfo{Name: "blk.0.attn_norm.weight", Dims: []uint64{hidden}, Type: 0},
		TensorInfo{Name: "blk.0.ffn_norm.weight", Dims: []uint64{hidden}, Type: 0},
		TensorInfo{Name: "output_norm.weight", Dims: []uint64{hidden}, Type: 0})
	for i, name := range matNames {
		info.Tensors = append(info.Tensors, TensorInfo{Name: name, Dims: []uint64{hidden, hidden}, Type: 12})
		raw[name] = quantTestData(12, hidden, hidden, int64(30+i))
		vals, err := dequantTensor(TensorInfo{Dims: []uint64{hidden, hidden}, Type: 12}, raw[name])
		if err != nil {
			t.Fatal(err)
		}
		tensors[name] = vals
	}
	cfg, err := parseArchConfig(info)
	if err != nil {
		t.Fatal(err)
	}
	get := func(name string) ([]float32, error) {
		vals, ok := tensors[name]
		if !ok {
			return nil, fmt.Errorf("tensor %s not in map", name)
		}
		return vals, nil
	}
	getRaw := func(name string) (TensorInfo, []byte, error) {
		data, ok := raw[name]
		if !ok {
			return TensorInfo{}, nil, fmt.Errorf("tensor %s not raw", name)
		}
		return TensorInfo{Name: name, Dims: []uint64{hidden, hidden}, Type: 12}, data, nil
	}
	embedRow := func(token int) ([]float32, error) {
		return append([]float32(nil), embd[token*hidden:(token+1)*hidden]...), nil
	}
	lmHead := func(h []float32) ([]float32, error) {
		return matvecParallel(embd, h, vocab, hidden), nil
	}
	qm, err := assembleArch(info, cfg, get, getRaw, nil, embedRow, lmHead)
	if err != nil {
		t.Fatal(err)
	}
	fm, err := archModelFromTensors(info, tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	qStep, err := qm.Forward(1, 0, qm.NewKV())
	if err != nil {
		t.Fatal(err)
	}
	fStep, err := fm.Forward(1, 0, fm.NewKV())
	if err != nil {
		t.Fatal(err)
	}
	assertExact(t, "quantized-resident layer logits", qStep.Logits, fStep.Logits)
	l := qm.Layers[0]
	if l.Wq.q == nil || l.Gate.q == nil || l.Down.q == nil {
		t.Fatal("layer matrices not quantized-resident")
	}
	if got, want := l.Wq.residentBytes(), hidden/256*hidden*144; got != want {
		t.Fatalf("Wq resident=%d B, want %d B (f32=%d B)", got, want, hidden*hidden*4)
	}
	l.unload()
	if l.Wq.present() || l.Gate.present() {
		t.Fatal("unload left matrices resident")
	}
	// Reload after unload goes through getRaw again.
	if _, err := qm.Forward(2, 0, qm.NewKV()); err != nil {
		t.Fatal(err)
	}
	if qm.Layers[0].Wq.q == nil {
		t.Fatal("reload after unload not quantized")
	}
}

// --- benchmarks -------------------------------------------------------------
// 2048x2048 projection (a mid-size layer matrix). Three shapes of work:
// quantized-resident streaming, dequantize-whole-tensor + matvec (the old
// per-token cost when weights were not kept), and resident float32 matvec
// (the old RAM cost, fastest compute). ReportAllocs shows the memory side.

var benchSink []float32

func BenchmarkQuantMatvec2048(b *testing.B) {
	for _, typ := range []uint32{12, 19, 16, 23, 8, 1} { // Q4_K IQ1_S IQ2_XXS IQ4_XS Q8_0 F16
		b.Run(ggmlTypes[typ].name, func(b *testing.B) {
			data := quantTestData(typ, 2048, 2048, 4)
			q, err := newQuantMatrix(typ, data, 2048, 2048)
			if err != nil {
				b.Fatal(err)
			}
			x := quantTestX(2048, 1)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				benchSink, err = q.matvec(x)
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkDequantPlusMatvec2048(b *testing.B) {
	for _, typ := range []uint32{12, 19, 16, 23, 8, 1} {
		b.Run(ggmlTypes[typ].name, func(b *testing.B) {
			data := quantTestData(typ, 2048, 2048, 4)
			x := quantTestX(2048, 1)
			tn := TensorInfo{Dims: []uint64{2048, 2048}, Type: typ}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				vals, err := dequantTensor(tn, data)
				if err != nil {
					b.Fatal(err)
				}
				benchSink = matvecParallel(vals, x, 2048, 2048)
			}
		})
	}
}

func BenchmarkMatvecF32Resident2048(b *testing.B) {
	data := quantTestData(12, 2048, 2048, 4)
	vals, err := dequantTensor(TensorInfo{Dims: []uint64{2048, 2048}, Type: 12}, data)
	if err != nil {
		b.Fatal(err)
	}
	x := quantTestX(2048, 1)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		benchSink = matvecParallel(vals, x, 2048, 2048)
	}
}

// f16ToF32 must agree with the arithmetic definition on all 65536
// inputs (NaN compared by class, everything else bit-exact).
func TestF16ToF32Exhaustive(t *testing.T) {
	for h := 0; h < 65536; h++ {
		got := f16ToF32(uint16(h))
		sign := float64(1)
		if h>>15 != 0 {
			sign = -1
		}
		exp := (h >> 10) & 0x1f
		frac := float64(h & 0x3ff)
		var want float64
		switch {
		case exp == 0:
			want = sign * math.Ldexp(frac/1024, -14)
		case exp == 0x1f && frac != 0:
			want = math.NaN()
		case exp == 0x1f:
			want = sign * math.Inf(1)
		default:
			want = sign * math.Ldexp(1+frac/1024, exp-15)
		}
		if math.IsNaN(want) {
			if !math.IsNaN(float64(got)) {
				t.Fatalf("f16 %04x = %v, want NaN", h, got)
			}
			continue
		}
		if got != float32(want) || math.Signbit(float64(got)) != math.Signbit(want) {
			t.Fatalf("f16 %04x = %v (bits %08x), want %v", h, got, math.Float32bits(got), want)
		}
	}
}

// VM benchmarks (not M1) for kernels.go router / RoPE table and the
// small-matvec parallel path.
var moeRouteSink []ExpertChoice

func BenchmarkMoERoute256Top8(b *testing.B) {
	logits := make([]float32, 256)
	rng := rand.New(rand.NewSource(7))
	for i := range logits {
		logits[i] = rng.Float32()*4 - 2
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		moeRouteSink = moeRoute(logits, routerConfig{Renorm: true}, 8)
	}
}

func BenchmarkRopeTableHitParallel(b *testing.B) {
	_ = ropeTable(128, 42, 10000)
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			if t := ropeTable(128, 42, 10000); len(t) != 128 {
				b.Fatal(len(t))
			}
		}
	})
}

func BenchmarkQuantMatvec512x2048(b *testing.B) {
	data := quantTestData(8, 512, 2048, 4) // Q8_0 expert-gate shape
	q, err := newQuantMatrix(8, data, 512, 2048)
	if err != nil {
		b.Fatal(err)
	}
	x := quantTestX(2048, 1)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		benchSink, err = q.matvec(x)
		if err != nil {
			b.Fatal(err)
		}
	}
}

// Exact top-k: ties break by expert index, weights are the renormed
// softmax probabilities of the selected experts only.
func TestMoERouteTopKTiesExact(t *testing.T) {
	logits := []float32{1, 3, 3, 2, 3, -1, 2}
	got := moeRoute(logits, routerConfig{Renorm: true}, 4)
	want := []int{1, 2, 4, 3}
	if len(got) != len(want) {
		t.Fatal(got)
	}
	var sum float32
	for i, e := range want {
		if got[i].Expert != e {
			t.Fatalf("got %v want experts %v", got, want)
		}
		sum += got[i].Weight
	}
	if math.Abs(float64(sum-1)) > 1e-6 {
		t.Fatalf("renorm sum=%v", sum)
	}
	if got[0].Weight != got[1].Weight || got[1].Weight != got[2].Weight {
		t.Fatalf("equal logits, unequal weights: %v", got)
	}
	// Large k keeps the full-sort path exact too.
	all := moeRoute(logits, routerConfig{Renorm: true}, 7)
	if len(all) != 7 || all[6].Expert != 5 {
		t.Fatal(all)
	}
}
