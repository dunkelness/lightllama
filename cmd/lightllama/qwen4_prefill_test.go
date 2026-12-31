package main

// Fase6 speed tests: quantized matmat bit-identity, MoE expert
// grouping, and qwen4exp layer-major prefill equivalence with
// token-by-token Forward (logits, residual, choices, and every piece
// of sequential state), plus trunk-load / lm-head / expert-fetch
// counts proving the batch actually removes the repeated work.

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"sync/atomic"
	"testing"
	"time"
)

// Every GGML type: matmat over n positions must be bit-identical to
// matvec per position (block decoded once, same accumulation order).
func TestQuantMatmatBitIdenticalAllTypes(t *testing.T) {
	for typ, info := range ggmlTypes {
		rows, cols := 37, 256
		if isScalarType(typ) {
			cols = 100 // scalar rows need no block alignment
		}
		data := quantTestData(typ, rows, cols, 11)
		q, err := newQuantMatrix(typ, data, rows, cols)
		if err != nil {
			t.Fatalf("%s: %v", info.name, err)
		}
		xs := make([][]float32, 5)
		for p := range xs {
			xs[p] = quantTestX(cols, 0.5+float64(p))
		}
		got, err := q.matmat(xs)
		if err != nil {
			t.Fatalf("%s matmat: %v", info.name, err)
		}
		for p := range xs {
			want, err := q.matvec(xs[p])
			if err != nil {
				t.Fatalf("%s matvec: %v", info.name, err)
			}
			assertExact(t, fmt.Sprintf("%s matmat pos %d", info.name, p), got[p], want)
		}
		// weightMatrix dispatch, quantized and float32 forms.
		wm := weightMatrix{q: q, rows: rows, cols: cols}
		gotW, err := wm.matmat(xs, rows, cols)
		if err != nil {
			t.Fatalf("%s weightMatrix matmat: %v", info.name, err)
		}
		assertExact(t, info.name+" weightMatrix matmat", gotW[3], got[3])
	}
	// Float32 form vs matvecParallel per position.
	rows, cols := 41, 96
	w := make([]float32, rows*cols)
	for i := range w {
		w[i] = float32(0.2 * math.Sin(float64(i)*0.37))
	}
	xs := [][]float32{quantTestX(cols, 1), quantTestX(cols, 2), quantTestX(cols, 3)}
	got, err := weightMatrix{f32: w, rows: rows, cols: cols}.matmat(xs, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	for p := range xs {
		assertExact(t, fmt.Sprintf("f32 matmat pos %d", p), got[p], matvecParallel(w, xs[p], rows, cols))
	}
	f32wm := weightMatrix{f32: w, rows: rows, cols: cols}
	if _, err := f32wm.matmat([][]float32{{1, 2}}, rows, cols); err == nil {
		t.Fatal("short xs accepted by f32 matmat")
	}
}

// Grouped MoE batch: each distinct expert fetched once for the whole
// chunk, outputs/choices bit-identical to per-position routing.
func TestMoEForwardLogitsBatchGroupsExperts(t *testing.T) {
	const hidden, inter, nExpert, topK, n = 16, 8, 6, 2, 9
	xs := make([][]float32, n)
	logitsAll := make([][]float32, n)
	for p := range xs {
		xs[p] = quantTestX(hidden, float64(p)+0.25)
		logitsAll[p] = quantTestX(nExpert, float64(p)*1.7)
	}
	var calls atomic.Int64
	src := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		calls.Add(1)
		mk := func(seed float64, size int) []float32 {
			vals := make([]float32, size)
			for i := range vals {
				vals[i] = float32(0.15 * math.Sin(seed+float64(i)*0.43))
			}
			return vals
		}
		base := float64(layer*100 + expert*10)
		return expertFFNWeights{
			Gate: mk(base+1, inter*hidden), Up: mk(base+2, inter*hidden),
			Down: mk(base+3, hidden*inter), Hidden: hidden, Inter: inter,
		}, fetchStats{Bytes: 96, Slices: 3, CacheHits: 3}, nil
	}
	cfg := routerConfig{Mode: "softmax", Renorm: true, Scale: 1}
	got, gotChoices, gotStats, err := moeForwardLogitsBatch(xs, logitsAll, topK, 3, cfg, src)
	if err != nil {
		t.Fatal(err)
	}
	distinct := map[int]bool{}
	for _, choices := range gotChoices {
		for _, c := range choices {
			distinct[c.Expert] = true
		}
	}
	if calls.Load() != int64(len(distinct)) {
		t.Fatalf("expert fetches=%d, want distinct=%d (not %d position-choices)",
			calls.Load(), len(distinct), n*topK)
	}
	if gotStats.Slices != 3*len(distinct) {
		t.Fatalf("stats slices=%d, want %d", gotStats.Slices, 3*len(distinct))
	}
	for p := range xs {
		want, wantChoices, _, err := moeForwardLogits(xs[p], logitsAll[p], topK, 3, cfg, src)
		if err != nil {
			t.Fatal(err)
		}
		assertExact(t, fmt.Sprintf("moe batch pos %d", p), got[p], want)
		if fmt.Sprint(gotChoices[p]) != fmt.Sprint(wantChoices) {
			t.Fatalf("choices pos %d batch=%v seq=%v", p, gotChoices[p], wantChoices)
		}
	}
	t.Logf("positions=%d topk=%d distinct experts=%d fetches batch=%d vs seq=%d",
		n, topK, len(distinct), len(distinct), n*topK)
}

// countingQwen4 wraps a synthetic model's sources with call counters.
type countingQwen4 struct {
	m                    *qwen4Model
	gets, rawGets, heads atomic.Int64
	expertCalls          atomic.Int64
}

func countQwen4(m *qwen4Model) *countingQwen4 {
	c := &countingQwen4{m: m}
	origGet, origHead, origExperts := m.src.get, m.src.lmHead, m.src.experts
	m.src.get = func(name string) ([]float32, error) {
		c.gets.Add(1)
		return origGet(name)
	}
	if m.src.getRaw != nil {
		origRaw := m.src.getRaw
		m.src.getRaw = func(name string) (TensorInfo, []byte, error) {
			c.rawGets.Add(1)
			return origRaw(name)
		}
	}
	m.src.lmHead = func(h []float32) ([]float32, error) {
		c.heads.Add(1)
		return origHead(h)
	}
	m.src.experts = func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		c.expertCalls.Add(1)
		return origExperts(layer, expert)
	}
	return c
}

func assertQwen4StateEqual(t *testing.T, got, want *qwen4State) {
	t.Helper()
	if got.Pos != want.Pos || !slices.Equal(got.Prev, want.Prev) {
		t.Fatalf("state pos/prev batch=%d/%v seq=%d/%v", got.Pos, got.Prev, want.Pos, want.Prev)
	}
	for layer := range want.SSM {
		if want.SSM[layer] != nil {
			assertExact(t, fmt.Sprintf("layer %d ssm delta", layer), got.SSM[layer].Delta, want.SSM[layer].Delta)
			assertExact(t, fmt.Sprintf("layer %d ssm conv", layer), got.SSM[layer].Conv, want.SSM[layer].Conv)
			if got.SSM[layer].Steps != want.SSM[layer].Steps {
				t.Fatalf("layer %d ssm steps batch=%d seq=%d", layer, got.SSM[layer].Steps, want.SSM[layer].Steps)
			}
		}
		if want.QSA[layer] != nil {
			g, w := got.QSA[layer], want.QSA[layer]
			if !slices.Equal(g.Pos, w.Pos) || len(g.K) != len(w.K) || len(g.IdxRaw) != len(w.IdxRaw) {
				t.Fatalf("layer %d qsa cache lens batch pos=%v k=%d idx=%d seq pos=%v k=%d idx=%d",
					layer, g.Pos, len(g.K), len(g.IdxRaw), w.Pos, len(w.K), len(w.IdxRaw))
			}
			for i := range w.K {
				assertExact(t, fmt.Sprintf("layer %d qsa K[%d]", layer, i), g.K[i], w.K[i])
				assertExact(t, fmt.Sprintf("layer %d qsa V[%d]", layer, i), g.V[i], w.V[i])
				assertExact(t, fmt.Sprintf("layer %d qsa IdxRaw[%d]", layer, i), g.IdxRaw[i], w.IdxRaw[i])
			}
		}
	}
	if want.PLE != nil {
		for i := range want.PLE.History {
			assertExact(t, fmt.Sprintf("ple history[%d]", i), got.PLE.History[i], want.PLE.History[i])
		}
	}
}

// Layer-major prefill must be bit-identical to token-by-token Forward
// (SSM+PLE layer 0, QSA-with-selection layer 1, EOS inside the prompt
// for the PLE window cut), while loading the trunk once, running the
// lm-head once, and fetching each distinct expert once per layer.
func TestQwen4PrefillBatchMatchesSequential(t *testing.T) {
	prompt := []int{1, 2, 15, 3, 4, 5, 6, 7, 8} // 15 = synthetic PLE EOS
	for _, raw := range []bool{false, true} {
		name := "f32"
		if raw {
			name = "quantized-resident"
		}
		t.Run(name, func(t *testing.T) {
			info := qwen4SyntheticInfo()
			mk := func() *countingQwen4 {
				if raw {
					var rawCalls atomic.Int64
					return countQwen4(qwen4SyntheticModelRaw(t, info, &rawCalls))
				}
				return countQwen4(qwen4SyntheticModel(t, info))
			}
			seq := mk()
			seqState := seq.m.NewState()
			var seqStep qwen4Step
			var err error
			for _, tok := range prompt {
				seqStep, err = seq.m.Forward(tok, seqState)
				if err != nil {
					t.Fatal(err)
				}
			}
			batch := mk()
			batchState := batch.m.NewState()
			batchStep, err := batch.m.prefillBatch(prompt, batchState, false, time.Now())
			if err != nil {
				t.Fatal(err)
			}
			assertExact(t, "logits", batchStep.Logits, seqStep.Logits)
			assertExact(t, "residual", batchStep.Residual, seqStep.Residual)
			assertExact(t, "mixed", batchStep.Mixed, seqStep.Mixed)
			if fmt.Sprint(batchStep.Choices) != fmt.Sprint(seqStep.Choices) {
				t.Fatalf("choices batch=%v seq=%v", batchStep.Choices, seqStep.Choices)
			}
			assertQwen4StateEqual(t, batchState, seqState)
			if batch.heads.Load() != 1 || seq.heads.Load() != int64(len(prompt)) {
				t.Fatalf("lm-head calls batch=%d seq=%d, want 1 vs %d",
					batch.heads.Load(), seq.heads.Load(), len(prompt))
			}
			seqLoads := seq.gets.Load() + seq.rawGets.Load()
			batchLoads := batch.gets.Load() + batch.rawGets.Load()
			if batchLoads*2 >= seqLoads {
				t.Fatalf("trunk loads batch=%d seq=%d, want batch << seq", batchLoads, seqLoads)
			}
			// 2 layers x at most 2 distinct experts; sequential fetches
			// top-1 at every position of every layer.
			if batch.expertCalls.Load() > 4 || seq.expertCalls.Load() != int64(2*len(prompt)) {
				t.Fatalf("expert fetches batch=%d seq=%d, want <=4 vs %d",
					batch.expertCalls.Load(), seq.expertCalls.Load(), 2*len(prompt))
			}
			t.Logf("prompt=%d trunk loads batch=%d seq=%d, lm-head batch=%d seq=%d, expert fetches batch=%d seq=%d, fetch slices batch_prefill=%d seq_last_token=%d",
				len(prompt), batchLoads, seqLoads, batch.heads.Load(), seq.heads.Load(),
				batch.expertCalls.Load(), seq.expertCalls.Load(), batchStep.Stats.Slices, seqStep.Stats.Slices)
		})
	}
}

// Chunk boundaries (prompt longer than one chunk) must not change
// results or state: chunks reload the trunk but state carries over.
func TestQwen4PrefillBatchChunkBoundary(t *testing.T) {
	t.Setenv("LIGHTLLAMA_PLE_PREFILL_OVERLAP", "1")
	t.Setenv("LIGHTLLAMA_PLE_OVERLAP", "1")
	old := qwen4PrefillChunkSize
	qwen4PrefillChunkSize = 4
	t.Cleanup(func() { qwen4PrefillChunkSize = old })
	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	info := qwen4SyntheticInfo()
	seqModel := qwen4SyntheticModel(t, info)
	seqState := seqModel.NewState()
	var seqStep qwen4Step
	var err error
	for _, tok := range prompt {
		if seqStep, err = seqModel.Forward(tok, seqState); err != nil {
			t.Fatal(err)
		}
	}
	batchModel := qwen4SyntheticModel(t, info)
	batchState := batchModel.NewState()
	batchStep, err := batchModel.prefillBatch(prompt, batchState, false, time.Now())
	if err != nil {
		t.Fatal(err)
	}
	assertExact(t, "chunked logits", batchStep.Logits, seqStep.Logits)
	assertQwen4StateEqual(t, batchState, seqState)
}

// Generate with batching on/off must produce the same greedy tokens,
// and batched prefill must serve fewer expert slices.
func TestQwen4GenerateBatchVsSequentialSameTokens(t *testing.T) {
	prompt := []int{1, 2, 3, 4, 5, 6, 7}
	run := func(batch string) ([]int, fetchStats) {
		t.Setenv("LIGHTLLAMA_PREFILL_BATCH", batch)
		m := qwen4SyntheticModel(t, qwen4SyntheticInfo())
		out, stats, err := m.Generate(prompt, 5,
			SamplerConfig{Temperature: 0, RepeatPenalty: 1}, []int{-1},
			rand.New(rand.NewSource(42)))
		if err != nil {
			t.Fatal(err)
		}
		return out, stats
	}
	batched, batchStats := run("1")
	sequential, seqStats := run("0")
	if fmt.Sprint(batched) != fmt.Sprint(sequential) {
		t.Fatalf("generated batch=%v sequential=%v", batched, sequential)
	}
	if batchStats.Slices >= seqStats.Slices {
		t.Fatalf("expert slices batch=%d seq=%d, want batch < seq", batchStats.Slices, seqStats.Slices)
	}
	t.Logf("generated=%v expert slices batch=%d seq=%d", batched, batchStats.Slices, seqStats.Slices)
}

// Matmat vs repeated matvec on a real-model-shaped projection
// (2048x2048, 23-token chat prefill): the quantized block decode is
// paid once per chunk instead of once per position.
func BenchmarkQuantMatmatVsMatvec(b *testing.B) {
	for _, typ := range []uint32{19, 12} { // IQ1_S (Qwen4 experts/trunk), Q4_K
		rows, cols, n := 2048, 2048, 23
		q, err := newQuantMatrix(typ, quantTestData(typ, rows, cols, 5), rows, cols)
		if err != nil {
			b.Fatal(err)
		}
		xs := make([][]float32, n)
		for p := range xs {
			xs[p] = quantTestX(cols, float64(p)+0.5)
		}
		name := ggmlTypes[typ].name
		b.Run(name+"/matvec_x23", func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				for _, x := range xs {
					if _, err := q.matvec(x); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
		b.Run(name+"/matmat_23", func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, err := q.matmat(xs); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestQwen4PromptCheckpointReusesDivergentHistory(t *testing.T) {
	t.Setenv("LIGHTLLAMA_PROMPT_CACHE", "1")
	t.Setenv("LIGHTLLAMA_PROMPT_CHECKPOINT", "1")
	t.Setenv("LIGHTLLAMA_PROMPT_CHECKPOINT_MB", "128")
	t.Setenv("LIGHTLLAMA_PREFILL_BATCH", "1")
	t.Setenv("LIGHTLLAMA_SPECULATIVE", "off")
	m := qwen4SyntheticModel(t, qwen4SyntheticInfo())
	prompt := []int{1, 2, 3, 4, 5, 6, 7}
	cfg := SamplerConfig{Temperature: 0, RepeatPenalty: 1}
	if _, _, err := m.Generate(prompt, 4, cfg, []int{-1}, rand.New(rand.NewSource(42))); err != nil {
		t.Fatal(err)
	}
	if m.cachedPromptSnap == nil || !hasPrefixIDs(prompt, m.cachedPromptIDs) {
		t.Fatal("missing prompt rollback checkpoint")
	}
	next := append(append([]int(nil), prompt...), 3, 4, 2)
	// Force divergence after the stable prompt, regardless of the
	// synthetic model's sampled continuation.
	if hasPrefixIDs(next, m.cachedIDs) {
		next[len(prompt)] = (next[len(prompt)] + 1) % m.Cfg.Vocab
	}
	got, stats, err := m.Generate(next, 3, cfg, []int{-1}, rand.New(rand.NewSource(42)))
	if err != nil { t.Fatal(err) }
	fresh := qwen4SyntheticModel(t, qwen4SyntheticInfo())
	want, full, err := fresh.Generate(next, 3, cfg, []int{-1}, rand.New(rand.NewSource(42)))
	if err != nil { t.Fatal(err) }
	if fmt.Sprint(got) != fmt.Sprint(want) { t.Fatalf("rewind=%v full=%v", got, want) }
	t.Logf("checkpoint expert slices=%d full=%d", stats.Slices, full.Slices)
}

func TestQwen4PLEPrefillOverlapIdentity(t *testing.T) {
	t.Setenv("LIGHTLLAMA_PLE_OVERLAP", "1")
	prompt := []int{1, 2, 15, 3, 4, 5, 6, 7}
	run := func(mode string) (qwen4Step, *qwen4State) {
		t.Setenv("LIGHTLLAMA_PLE_PREFILL_OVERLAP", mode)
		m := qwen4SyntheticModel(t, qwen4SyntheticInfo())
		st := m.NewState()
		step, err := m.prefillBatch(prompt, st, false, time.Now())
		if err != nil { t.Fatal(err) }
		return step, st
	}
	base, baseState := run("0")
	fast, fastState := run("1")
	assertExact(t, "PLE overlap logits", fast.Logits, base.Logits)
	assertExact(t, "PLE overlap residual", fast.Residual, base.Residual)
	if fmt.Sprint(fast.Choices) != fmt.Sprint(base.Choices) { t.Fatal("PLE overlap changed routing") }
	assertQwen4StateEqual(t, fastState, baseState)
}

func TestQwen4ExactRowsPrefillIdentity(t *testing.T){
 prompt:=[]int{1,2,1,2,1,2,1,2,1,2,1,2}
 run:=func(mode string)(qwen4Step,*qwen4State){
  t.Setenv("LIGHTLLAMA_PREFILL_EXACT_ROWS",mode)
  m:=qwen4SyntheticModel(t,qwen4SyntheticInfo());st:=m.NewState()
  step,e:=m.prefillBatch(prompt,st,false,time.Now());if e!=nil{t.Fatal(e)}
  return step,st
 }
 a,sa:=run("0");b,sb:=run("1")
 assertExact(t,"dedup logits",b.Logits,a.Logits)
 assertExact(t,"dedup residual",b.Residual,a.Residual)
 if fmt.Sprint(a.Choices)!=fmt.Sprint(b.Choices){t.Fatal("router mismatch")}
 assertQwen4StateEqual(t,sb,sa)
}
func TestQwen4PrefillChunkTuner(t *testing.T){
 var p prefillChunkTuner
 if p.choose(64,true,0)!=64{t.Fatal(p)}
 p.observe(64,time.Second,512)
 p.observe(64,time.Second,512)
 if p.choose(64,true,0)!=96{t.Fatal(p)}
 p.observe(96,1200*time.Millisecond,512)
 p.observe(96,1200*time.Millisecond,512)
 if p.choose(64,true,0)!=128{t.Fatal(p)}
 p.observe(128,4*time.Second,512)
 p.observe(128,4*time.Second,512)
 if p.choose(64,true,0)!=96{t.Fatal("did not roll back",p)}
 if p.choose(16,true,1)!=16{t.Fatal("did not honor pressure",p)}
}


// A completed compressed QSA block is immutable until rollback. Compare
// identical full and incremental states after a rejected suffix, including
// a branch that changes the final incomplete block.
func TestQwen4QSAPooledCacheAndRollback(t *testing.T) {
 t.Setenv("LIGHTLLAMA_QSA_POOLED_CACHE","1")
 m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 st:=m.NewState()
 prompt:=[]int{1,2,3,4,5,6,7,8,9}
 if _,err:=m.prefillBatch(prompt,st,false,time.Now());err!=nil{t.Fatal(err)}
 var cached bool
 for _,qs:=range st.QSA{if qs!=nil && len(qs.IdxPooled)>0{cached=true}}
 if !cached{t.Fatal("test prompt did not exercise pooled index cache")}
 snap:=m.snapshotState(st,nil)
 if _,err:=m.prefillBatch([]int{10,11,12},st,false,time.Now());err!=nil{t.Fatal(err)}
 m.restoreState(st,snap)
 got,err:=m.prefillBatch([]int{5,3,1},st,false,time.Now());if err!=nil{t.Fatal(err)}
 t.Setenv("LIGHTLLAMA_QSA_POOLED_CACHE","0")
 base:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 wantState:=base.NewState()
 want,err:=base.prefillBatch(append(append([]int(nil),prompt...),5,3,1),wantState,false,time.Now());if err!=nil{t.Fatal(err)}
 assertExact(t,"pooled rollback logits",got.Logits,want.Logits)
 assertQwen4StateEqual(t,st,wantState)
}

func TestQwen4PrefillDiscardIncompleteTrial(t *testing.T){
 var p prefillChunkTuner
 p.choose(64,true,0)
 p.observe(64,time.Second,512);p.observe(64,time.Second,512)
 p.observe(96,time.Second,512)
 p.finish()
 if p.size!=64 || p.samples!=0 || p.sampleNS!=0 || p.trying{t.Fatal(p)}
}

func TestQwen4TokenRouteHintPrefillAndDecodeExact(t *testing.T) {
 prompt:=[]int{1,2,3,1,2,3,1,2,3}
 t.Setenv("LIGHTLLAMA_TOKEN_ROUTE_HINT","0")
 a:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 as:=a.NewState()
 before,err:=a.prefillBatch(prompt,as,false,time.Now());if err!=nil{t.Fatal(err)}
 t.Setenv("LIGHTLLAMA_TOKEN_ROUTE_HINT","1")
 t.Setenv("LIGHTLLAMA_TOKEN_ROUTE_CDN","0")
 b:=qwen4SyntheticModel(t,qwen4SyntheticInfo());bs:=b.NewState()
 learned:=tokenRouteLearned.Load()
 after,err:=b.prefillBatch(prompt,bs,false,time.Now());if err!=nil{t.Fatal(err)}
 if tokenRouteLearned.Load()<=learned{t.Fatal("no prefill training")}
 assertExact(t,"hint prefill",after.Logits,before.Logits)
 assertQwen4StateEqual(t,as,bs)
 for _,tok:=range []int{1,2,3} {
  t.Setenv("LIGHTLLAMA_TOKEN_ROUTE_HINT","0")
  x,err:=a.Forward(tok,as);if err!=nil{t.Fatal(err)}
  t.Setenv("LIGHTLLAMA_TOKEN_ROUTE_HINT","1")
  y,err:=b.Forward(tok,bs);if err!=nil{t.Fatal(err)}
  assertExact(t,"hint decode",x.Logits,y.Logits)
  assertQwen4StateEqual(t,as,bs)
 }
}

func BenchmarkGroupedRMSNorm(b *testing.B) {
 x,w:=make([]float32,8192),make([]float32,8192)
 for i:=range x {x[i]=float32(i%17)*.2;w[i]=.9}
 b.Run("direct",func(b *testing.B){b.ReportAllocs();for i:=0;i<b.N;i++{_ = groupedRMSNorm(x,w,2048,4,1e-5)}})
 b.Run("legacy",func(b *testing.B){b.ReportAllocs();for i:=0;i<b.N;i++{out:=make([]float32,len(x));for s:=0;s<4;s++{copy(out[s*2048:(s+1)*2048],rmsNorm(x[s*2048:(s+1)*2048],w[s*2048:(s+1)*2048],1e-5))}}})
}
