package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync/atomic"
	"testing"
	"time"
)

// Dense-giant prefill: layerForwardBatch (matmat projections) must be
// bit-identical to token-by-token Forward, across the 32-position
// chunk boundary, for the Glimmer shape (gated attention, post norms,
// SWA/NoPE pattern), a plain dense model, and MoE + gated shared
// expert (grouped expert batch). Prompt 40 > archPrefillChunk on
// purpose: chunk 2 attention must see chunk 1 KV exactly as sequential.

func prefillEquivPrompt() []int {
	prompt := make([]int, 40)
	for i := range prompt {
		prompt[i] = (i*7 + 1) % 6
	}
	return prompt
}

func assertPrefillMatchesSequential(t *testing.T, build func() *archModel) {
	t.Helper()
	prompt := prefillEquivPrompt()

	seq := build()
	seqKV := seq.NewKV()
	var seqStep archStep
	var err error
	for pos, token := range prompt {
		seqStep, err = seq.Forward(token, pos, seqKV)
		if err != nil {
			t.Fatalf("sequential pos %d: %v", pos, err)
		}
	}

	batch := build()
	batchKV := batch.NewKV()
	batchStep, err := batch.prefillBatch(prompt, batchKV, false, time.Now())
	if err != nil {
		t.Fatalf("prefillBatch: %v", err)
	}
	assertExact(t, "logits", batchStep.Logits, seqStep.Logits)
	assertExact(t, "hidden", batchStep.Hidden, seqStep.Hidden)
	for l := range seqKV {
		if batchKV[l].Len() != seqKV[l].Len() {
			t.Fatalf("layer %d kv len batch=%d seq=%d", l, batchKV[l].Len(), seqKV[l].Len())
		}
	}
	for l := range seqStep.Choices {
		if len(batchStep.Choices[l]) != len(seqStep.Choices[l]) {
			t.Fatalf("layer %d choices batch=%v seq=%v", l, batchStep.Choices[l], seqStep.Choices[l])
		}
		for i := range seqStep.Choices[l] {
			if batchStep.Choices[l][i] != seqStep.Choices[l][i] {
				t.Fatalf("layer %d choice %d batch=%v seq=%v", l, i, batchStep.Choices[l][i], seqStep.Choices[l][i])
			}
		}
	}
}

func TestDensePrefillBatchGlimmerMatchesSequential(t *testing.T) {
	assertPrefillMatchesSequential(t, func() *archModel {
		f := glimmerFixture()
		m, err := archModelFromTensors(f.info, f.tensors, nil)
		if err != nil {
			t.Fatal(err)
		}
		return m
	})
}

func TestDensePrefillBatchQwenMatchesSequential(t *testing.T) {
	assertPrefillMatchesSequential(t, func() *archModel {
		f := denseQwenFixture()
		m, err := archModelFromTensors(f.info, f.tensors, nil)
		if err != nil {
			t.Fatal(err)
		}
		return m
	})
}

func TestDensePrefillBatchMoEMatchesSequential(t *testing.T) {
	router := []float32{2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0.1, 0, 0, 0, 0, 0}
	assertPrefillMatchesSequential(t, func() *archModel {
		f := moeFixture("qwen3moe", moeMeta("qwen3moe", nil), router, nil,
			[]float32{0.5, 0, 0, 0}, []uint64{4})
		var fetched []int
		m, err := archModelFromTensors(f.info, f.tensors, moeExpertSource(&fetched))
		if err != nil {
			t.Fatal(err)
		}
		return m
	})
}

// matmat chunking (n > matmatChunk) must stay bit-identical to
// repeated matvec, quantized (IQ2_XXS, the Glimmer type) and float32.
func TestMatmatChunkedBitIdentical(t *testing.T) {
	rows, cols, n := 64, 512, 70
	xs := make([][]float32, n)
	for p := range xs {
		xs[p] = quantTestX(cols, float64(p)+0.5)
	}
	q, err := newQuantMatrix(16, quantTestData(16, rows, cols, 7), rows, cols) // IQ2_XXS
	if err != nil {
		t.Fatal(err)
	}
	got, err := q.matmat(xs)
	if err != nil {
		t.Fatal(err)
	}
	for p := range xs {
		want, err := q.matvec(xs[p])
		if err != nil {
			t.Fatal(err)
		}
		assertExact(t, "iq2 matmat chunked", got[p], want)
	}
	wm := weightMatrix{f32: seqVals(rows*cols, 3), rows: rows, cols: cols}
	gotF, err := wm.matmat(xs, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	for p := range xs {
		want, err := wm.matvec(xs[p], rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		assertExact(t, "f32 matmat chunked", gotF[p], want)
	}
}

// Next-layer prefetch gating: only the remote/quantized path, only
// >8 layers, only under the byte bound, kill switch respected; and a
// started prefetch really loads the next layer.
func TestLayerPrefetchGating(t *testing.T) {
	mk := func() (*archModel, *archLayer) {
		m := &archModel{getRaw: func(name string) (TensorInfo, []byte, error) {
			return TensorInfo{}, nil, nil
		}}
		for i := 0; i < 10; i++ {
			m.Layers = append(m.Layers, &archLayer{})
		}
		cur := m.Layers[0]
		cur.loaded = true
		vec := make([]float32, 16)
		cur.pending = []pendingTensor{{name: "x", dst: &vec, want: 16}}
		return m, cur
	}

	m, cur := mk()
	ch := m.startLayerPrefetch(1, cur)
	if ch == nil {
		t.Fatal("prefetch not started on remote path")
	}
	if err := <-ch; err != nil {
		t.Fatal(err)
	}
	if !m.Layers[1].loaded {
		t.Fatal("prefetched layer not loaded")
	}
	if ch := m.startLayerPrefetch(1, cur); ch != nil {
		t.Fatal("prefetch restarted for already-loaded layer")
	}

	m2, cur2 := mk()
	m2.getRaw = nil // in-memory float32 path: never prefetch
	if ch := m2.startLayerPrefetch(1, cur2); ch != nil {
		t.Fatal("prefetch on float32 path")
	}

	m3, cur3 := mk()
	t.Setenv("LIGHTLLAMA_LAYER_PREFETCH", "0")
	if ch := m3.startLayerPrefetch(1, cur3); ch != nil {
		t.Fatal("prefetch despite kill switch")
	}
	t.Setenv("LIGHTLLAMA_LAYER_PREFETCH", "1")
	t.Setenv("LIGHTLLAMA_LAYER_PREFETCH_MAX_MB", "0")
	if ch := m3.startLayerPrefetch(1, cur3); ch != nil {
		t.Fatal("prefetch despite zero byte bound")
	}
}

// Functional prefetch: a remote-shaped (getRaw) 10-layer model with a
// slow raw getter, so next-layer loads genuinely overlap compute.
// Results must match the prefetch-off model bit for bit (run with
// -race: the prefetch goroutine writes layer i+1 while layer i reads).
func TestLayerPrefetchForwardMatchesNoPrefetch(t *testing.T) {
	build := func() *archModel {
		f := deepDenseFixture()
		cfg, err := parseArchConfig(f.info)
		if err != nil {
			t.Fatal(err)
		}
		idx := tensorIndex(f.info)
		get := func(name string) ([]float32, error) {
			vals, ok := f.tensors[name]
			if !ok {
				return nil, fmt.Errorf("tensor %s not in fixture", name)
			}
			return append([]float32(nil), vals...), nil
		}
		getRaw := func(name string) (TensorInfo, []byte, error) {
			vals, ok := f.tensors[name]
			if !ok {
				return TensorInfo{}, nil, fmt.Errorf("tensor %s not in fixture", name)
			}
			time.Sleep(2 * time.Millisecond) // CDN/SSD latency shape
			data := make([]byte, len(vals)*4)
			for i, v := range vals {
				binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
			}
			ti := idx[name]
			ti.Type = 0
			return ti, data, nil
		}
		embd := f.tensors["token_embd.weight"]
		embedRow := func(token int) ([]float32, error) {
			return append([]float32(nil), embd[token*4:(token+1)*4]...), nil
		}
		lmHead := func(h []float32) ([]float32, error) {
			return matvecParallel(embd, h, 6, 4), nil
		}
		m, err := assembleArch(f.info, cfg, get, getRaw, nil, embedRow, lmHead)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	prompt := prefillEquivPrompt()

	t.Setenv("LIGHTLLAMA_LAYER_PREFETCH", "0")
	off := build()
	offStep, err := off.prefillBatch(prompt, off.NewKV(), false, time.Now())
	if err != nil {
		t.Fatal(err)
	}

	t.Setenv("LIGHTLLAMA_LAYER_PREFETCH", "1")
	on := build()
	onKV := on.NewKV()
	onStep, err := on.prefillBatch(prompt, onKV, false, time.Now())
	if err != nil {
		t.Fatal(err)
	}
	assertExact(t, "prefetch prefill logits", onStep.Logits, offStep.Logits)
	// Decode steps exercise forward()'s prefetch path too.
	for pos := len(prompt); pos < len(prompt)+3; pos++ {
		onStep, err = on.Forward(1, pos, onKV)
		if err != nil {
			t.Fatal(err)
		}
	}
	offKV := off.NewKV()
	if _, err := off.prefillBatch(prompt, offKV, false, time.Now()); err != nil {
		t.Fatal(err)
	}
	var offDecode archStep
	for pos := len(prompt); pos < len(prompt)+3; pos++ {
		offDecode, err = off.Forward(1, pos, offKV)
		if err != nil {
			t.Fatal(err)
		}
	}
	assertExact(t, "prefetch decode logits", onStep.Logits, offDecode.Logits)
}

// Parallel subrange fetch: assembly order, short-read and error
// propagation, and the small-fetch / workers=1 single-call paths.
func TestFetchRangeParallel(t *testing.T) {
	const total = 10<<20 + 12345 // adaptive subranges, last short
	src := make([]byte, total)
	for i := range src {
		src[i] = byte(i * 31)
	}
	var calls atomic.Int64
	fetch := func(start, length int64) ([]byte, error) {
		calls.Add(1)
		return append([]byte(nil), src[start:start+length]...), nil
	}
	got, err := fetchRangeParallel(fetch, 0, total)
	if err != nil {
		t.Fatal(err)
	}
	wantCalls := int64((total + rangeChunkSize(total, rangeParallelWorkers()) - 1) /
		rangeChunkSize(total, rangeParallelWorkers()))
	if len(got) != total || calls.Load() != wantCalls {
		t.Fatalf("len=%d calls=%d, want %d/%d", len(got), calls.Load(), total, wantCalls)
	}
	for i := range src {
		if got[i] != src[i] {
			t.Fatalf("byte %d: %d want %d", i, got[i], src[i])
		}
	}
	// Offset start assembles the right window.
	got, err = fetchRangeParallel(fetch, 100, total-100)
	if err != nil || got[0] != src[100] || got[len(got)-1] != src[total-1] {
		t.Fatalf("offset fetch err=%v", err)
	}
	// Small fetch: single call.
	calls.Store(0)
	if _, err := fetchRangeParallel(fetch, 0, 1024); err != nil || calls.Load() != 1 {
		t.Fatalf("small fetch calls=%d err=%v", calls.Load(), err)
	}
	// Workers=1: single call even when large.
	t.Setenv("LIGHTLLAMA_RANGE_PARALLEL", "1")
	calls.Store(0)
	if _, err := fetchRangeParallel(fetch, 0, total); err != nil || calls.Load() != 1 {
		t.Fatalf("workers=1 calls=%d err=%v", calls.Load(), err)
	}
	t.Setenv("LIGHTLLAMA_RANGE_PARALLEL", "8")
	// Subrange error fails the whole fetch.
	boom := func(start, length int64) ([]byte, error) {
		if start > 0 {
			return nil, fmt.Errorf("boom")
		}
		return make([]byte, length), nil
	}
	if _, err := fetchRangeParallel(boom, 0, total); err == nil {
		t.Fatal("subrange error swallowed")
	}
	// A short subrange read with no error is a proven EOF
	// (fetchRangeInto's contract): the result truncates there,
	// like the single-call path. Regression: DeepSeek-V4.1-Flash
	// shard 1/5 is a 5,782,365-byte header-only file, so its
	// second 4MiB header Range ends mid-subrange; rejecting the
	// short read made inspect/prewarm/native-run fail outright.
	// Subranges past EOF erroring (416) or never running is moot.
	const fileLen = 5_782_365
	eofFetch := func(start, length int64) ([]byte, error) {
		if start >= fileLen {
			return nil, fmt.Errorf("CDN did not honor HTTP Range; status=416")
		}
		if start+length > fileLen {
			return append([]byte(nil), src[start:fileLen]...), nil
		}
		return append([]byte(nil), src[start:start+length]...), nil
	}
	got, err = fetchRangeParallel(eofFetch, 4<<20, 4<<20)
	if err != nil {
		t.Fatalf("EOF-short parallel fetch: %v", err)
	}
	if want := int64(fileLen - (4 << 20)); int64(len(got)) != want {
		t.Fatalf("EOF-short len=%d, want %d", len(got), want)
	}
	for i := range got {
		if got[i] != src[(4<<20)+i] {
			t.Fatalf("EOF-short byte %d: %d want %d", i, got[i], src[(4<<20)+i])
		}
	}
	// An error before EOF still fails the whole fetch.
	boomBeforeEOF := func(start, length int64) ([]byte, error) {
		if start == 0 {
			return nil, fmt.Errorf("boom")
		}
		return eofFetch(start, length)
	}
	if _, err := fetchRangeParallel(boomBeforeEOF, 0, total); err == nil {
		t.Fatal("error before EOF swallowed")
	}
}
