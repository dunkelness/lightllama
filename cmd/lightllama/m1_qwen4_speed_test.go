package main

// Qwen4 decode-shape benchmarks (M1 16GB audit): decode runs every
// HC/QSA/router/shared/routed projection as a batch of ONE position
// (hcMix -> hcMixBatch, qsaStep -> qsaBatch, moeStep -> moeBatch),
// so matmat with n=1 is the decode hot path, not a prefill corner.
// Shapes are the real Qwen4-35B-A3B UD-IQ1_S geometry (hidden 2048,
// hcDim 8192, expert inter 512, router 256 experts).

import (
	"fmt"
	"sync"
	"testing"
)

func benchQwen4Matrix(b *testing.B, rows, cols int) *quantMatrix {
	b.Helper()
	q, err := newQuantMatrix(19, quantTestData(19, rows, cols, 4), rows, cols) // IQ1_S
	if err != nil {
		b.Fatal(err)
	}
	return q
}

// matmat_1 is what decode paid before the n==1 -> matvec delegation:
// matmatAxpy over a single position is scalar Go (main = 1&^3 = 0),
// one function call per weight element, no NEON/AVX at all.
func BenchmarkQwen4DecodeMatmat1VsMatvec(b *testing.B) {
	for _, shape := range []struct {
		name       string
		rows, cols int
	}{
		{"expert_gate_512x2048", 512, 2048},
		{"hc_down_260x8192", 260, 8192},
		{"router_256x2048", 256, 2048},
		{"head_chunk_1024x2048", 1024, 2048},
	} {
		q := benchQwen4Matrix(b, shape.rows, shape.cols)
		x := quantTestX(shape.cols, 1)
		b.Run(shape.name+"/matvec", func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				benchSink, _ = q.matvec(x)
			}
		})
		b.Run(shape.name+"/matmat_1", func(b *testing.B) {
			xs := [][]float32{x}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				out, _ := q.matmat(xs)
				benchSink = out[0]
			}
		})
		b.Run(shape.name+"/matmat_2", func(b *testing.B) {
			xs := [][]float32{x, quantTestX(shape.cols, 2)}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				out, _ := q.matmat(xs)
				benchSink = out[0]
			}
		})
		b.Run(shape.name+"/matmat_3", func(b *testing.B) {
			xs := [][]float32{x, quantTestX(shape.cols, 2), quantTestX(shape.cols, 3)}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				out, _ := q.matmat(xs)
				benchSink = out[0]
			}
		})
	}
}

// Eight routed experts (top-8) computing concurrently, as
// moeForwardLogitsBatch drives them: each expert FFN must not also
// spawn a full GOMAXPROCS matvec pool (8 experts x 8 workers on an
// 8-core M1 = 64 runnable goroutines for 8 cores).
func BenchmarkQwen4RoutedExpertsConcurrent(b *testing.B) {
	const experts, hidden, inter = 8, 2048, 512
	mk := func(rows, cols int) *weightMatrix {
		q := benchQwen4Matrix(b, rows, cols)
		return &weightMatrix{q: q, rows: rows, cols: cols}
	}
	ws := make([]expertFFNWeights, experts)
	for i := range ws {
		ws[i] = expertFFNWeights{
			QGate: mk(inter, hidden), QUp: mk(inter, hidden), QDown: mk(hidden, inter),
			Hidden: hidden, Inter: inter,
		}
	}
	x := quantTestX(hidden, 1)
	b.Run(fmt.Sprintf("experts_%d_concurrent", experts), func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			var wg sync.WaitGroup
			outs := make([][][]float32, experts)
			for e := 0; e < experts; e++ {
				wg.Add(1)
				go func(e int) {
					defer wg.Done()
					outs[e], _ = ws[e].runBatch([][]float32{x})
				}(e)
			}
			wg.Wait()
			benchSink = outs[0][0]
		}
	})
}

func TestRAMCacheDefaultsMB(t *testing.T) {
	cases := []struct {
		goos, goarch string
		mem          int64
		want         ramCacheDefaults
	}{
		{"darwin", "arm64", 16 << 30, ramCacheDefaults{1408, 768, 2048}},
		{"darwin", "arm64", 32 << 30, ramCacheDefaults{1536, 1536, 3072}},
		{"darwin", "arm64", 8 << 30, ramCacheDefaults{512, 256, 512}},
		{"darwin", "arm64", 0, ramCacheDefaults{128, 128, 0}},
		{"darwin", "amd64", 16 << 30, ramCacheDefaults{1408, 768, 2048}},
		{"linux", "amd64", 64 << 30, ramCacheDefaults{1536, 1536, 3072}},
		{"linux", "arm64", 8 << 30, ramCacheDefaults{512, 256, 512}},
		{"linux", "amd64", 0, ramCacheDefaults{128, 128, 0}},
		{"linux", "amd64", 4 << 30, ramCacheDefaults{128, 128, 0}},
		{"windows", "amd64", 64 << 30, ramCacheDefaults{128, 128, 0}},
	}
	for _, c := range cases {
		if got := ramCacheDefaultsMB(c.goos, c.goarch, c.mem); got != c.want {
			t.Fatalf("%s/%s mem=%d: got %+v want %+v", c.goos, c.goarch, c.mem, got, c.want)
		}
	}
}

func TestComputeWorkersEnv(t *testing.T) {
	t.Setenv("LIGHTLLAMA_WORKERS", "4")
	if got := computeWorkers(); got != 4 {
		t.Fatalf("workers=%d want 4", got)
	}
	t.Setenv("LIGHTLLAMA_WORKERS", "bogus")
	if got := computeWorkers(); got < 1 {
		t.Fatalf("workers=%d want >=1", got)
	}
}

func TestNgramDraft(t *testing.T) {
	hist := []int{5, 6, 7, 8, 9, 5, 6, 7}
	if got := ngramDraft(hist, 4); fmt.Sprint(got) != "[8 9]" {
		t.Fatalf("draft=%v want [8 9]", got)
	}
	if got := ngramDraft([]int{1, 2, 3}, 4); got != nil {
		t.Fatalf("short draft=%v want nil", got)
	}
	if got := ngramDraft([]int{1, 2, 3, 4, 5, 6}, 4); got != nil {
		t.Fatalf("no-repeat draft=%v want nil", got)
	}
}

// matmat n=1..3 (decode + prefill remainders) must stay bit-identical
// to matvec under dynamic scheduling and row interleaving.
func TestMatmatSmallNBitIdenticalDynamic(t *testing.T) {
	t.Setenv("LIGHTLLAMA_WORKERS", "4")
	q := benchQwen4MatrixT(t, 37, 512)
	xs := [][]float32{quantTestX(512, 1), quantTestX(512, 2), quantTestX(512, 3)}
	for n := 1; n <= 3; n++ {
		out, err := q.matmat(xs[:n])
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < n; i++ {
			want, err := q.matvec(xs[i])
			if err != nil {
				t.Fatal(err)
			}
			assertExact(t, fmt.Sprintf("matmat n=%d pos=%d", n, i), out[i], want)
		}
	}
}

func benchQwen4MatrixT(t *testing.T, rows, cols int) *quantMatrix {
	t.Helper()
	q, err := newQuantMatrix(19, quantTestData(19, rows, cols, 4), rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	return q
}

// Prompt-prefix reuse must produce exactly the tokens a full
// re-prefill produces.
func TestQwen4PromptCacheExact(t *testing.T) {
	greedy := SamplerConfig{Temperature: 0, RepeatPenalty: 1}
	t.Setenv("LIGHTLLAMA_PROMPT_CACHE", "1")
	m := qwen4SyntheticModel(t, qwen4SyntheticInfo())
	out1, _, err := m.Generate([]int{1, 2}, 4, greedy, []int{15}, nil)
	if err != nil {
		t.Fatal(err)
	}
	prompt2 := append(append([]int{1, 2}, out1...), 3)
	before := phaseStatsSnapshot()
	out2, _, err := m.Generate(prompt2, 4, greedy, []int{15}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if d := diffPhase(before, phaseStatsSnapshot()); d.PromptCacheHits != 1 || d.PromptCacheReusedToks == 0 {
		t.Fatalf("prompt cache delta=%+v, want 1 hit with reused tokens", d)
	}
	t.Setenv("LIGHTLLAMA_PROMPT_CACHE", "0")
	fresh := qwen4SyntheticModel(t, qwen4SyntheticInfo())
	want, _, err := fresh.Generate(prompt2, 4, greedy, []int{15}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(out2) != fmt.Sprint(want) {
		t.Fatalf("prompt-cache out=%v, full re-prefill=%v", out2, want)
	}
}

// Speculative n-gram (greedy) must produce exactly the greedy
// sequence; with temperature>0 it must never engage.
func TestQwen4SpeculativeExact(t *testing.T) {
	prompt := []int{1, 2, 3, 1, 2, 3, 1, 2}
	greedy := SamplerConfig{Temperature: 0, RepeatPenalty: 1}
	t.Setenv("LIGHTLLAMA_SPECULATIVE", "off")
	t.Setenv("LIGHTLLAMA_PROMPT_CACHE", "0")
	m1 := qwen4SyntheticModel(t, qwen4SyntheticInfo())
	want, _, err := m1.Generate(prompt, 12, greedy, []int{15}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("LIGHTLLAMA_SPECULATIVE", "ngram")
	m2 := qwen4SyntheticModel(t, qwen4SyntheticInfo())
	got, _, err := m2.Generate(prompt, 12, greedy, []int{15}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("speculative=%v greedy=%v", got, want)
	}
}

func TestQwen4ExpertPlannerIgnoresPLEMisses(t *testing.T) {
    c:=newExpertFetchCache(fetchCacheConfig{Dir:t.TempDir(),BudgetBytes:1<<20,MemBudgetBytes:1<<20})
    get:=func(key string) {
        t.Helper()
        if _,_,err:=c.Get(key,4,func()([]byte,error){return []byte{1,2,3,4},nil});err!=nil {t.Fatal(err)}
    }
    get("blk.0.ffn_gate_exps.weight:expert2")
    get("blk.0.ffn_gate_exps.weight:expert2")
    for i:=0;i<32;i++ {get(fmt.Sprintf("per_layer_token_embd.weight:rows:%d",i))}
    c.mu.Lock();h,m:=c.expertDemandHits,c.expertDemandMisses;c.mu.Unlock()
    if h!=1 || m!=1 {t.Fatalf("expert hits=%d misses=%d; PLE must not affect them",h,m)}
    var p warmIndexPlanState
    if p.fast(0,0,1,0) {t.Fatal("cold planner cannot start warm")}
    for i:=1;i<=64;i++ {p.fast(int64(i*20),0,1,0)}
    if !p.active || !p.fast(1300,0,1,0) {t.Fatal("warm expert cache did not activate cheap plan")}
    if p.fast(1300,0,0,0) {t.Fatal("periodic full pricing must still run")}
    if p.fast(1300,30,1,0) || p.active {t.Fatal("expert miss burst must restore full pricing")}
}

func TestQwen4PLEPageExactAndFallback(t *testing.T) {
    var calls [][2]int
    all:=make([]byte,35*3)
    for i:=range all {all[i]=byte(i)}
    load:=func(start,count int)([]byte,error) {
        calls=append(calls,[2]int{start,count})
        if start<0 || start+count>35 {return nil,fmt.Errorf("out of range")}
        return all[start*3:(start+count)*3],nil
    }
    cold:=func(int,int)bool{return false}
    for _,row:=range []int{0,7,15,16,34} {
        got,err:=fetchPLEPagedRow(row,16,35,3,cold,load)
        if err!=nil || fmt.Sprint(got)!=fmt.Sprint(all[row*3:(row+1)*3]) {t.Fatalf("row=%d got=%v err=%v",row,got,err)}
    }
    want:=[][2]int{{0,16},{0,16},{0,16},{16,16},{32,3}}
    if fmt.Sprint(calls)!=fmt.Sprint(want) {t.Fatalf("calls=%v want=%v",calls,want)}
    calls=nil
    got,err:=fetchPLEPagedRow(7,16,35,3,func(start,count int)bool{return start==7&&count==1},load)
    if err!=nil || fmt.Sprint(got)!=fmt.Sprint(all[21:24]) || fmt.Sprint(calls)!="[[7 1]]" {t.Fatalf("legacy hit: %v %v %v",got,err,calls)}
    calls=nil
    got,err=fetchPLEPagedRow(7,16,35,3,cold,func(start,count int)([]byte,error){
        if count>1 {return nil,fmt.Errorf("simulated page failure")}
        return load(start,count)
    })
    if err!=nil || fmt.Sprint(got)!=fmt.Sprint(all[21:24]) || fmt.Sprint(calls)!="[[7 1]]" {t.Fatalf("fallback: %v %v %v",got,err,calls)}
}

func TestQwen4NgramDraftKnown(t *testing.T) {
    // The most recent occurrence has wrong continuation (9); older match
    // starts with the authoritative token (4), avoiding a wasted draft.
    hist:=[]int{1,2,3,4,5,6,1,2,3,9,8,1,2,3}
    if got:=ngramDraftKnown(hist,4,4);len(got)<2 || got[0]!=4 || got[1]!=5 {t.Fatalf("draft=%v",got)}
    if got:=ngramDraftKnown(hist,4,99);got!=nil {t.Fatalf("wrong first token draft=%v",got)}
    if got:=ngramDraftKnown(hist,1,4);got!=nil {t.Fatalf("one-token draft=%v",got)}
}
