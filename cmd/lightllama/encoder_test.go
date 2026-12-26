package main

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"
)

// Encoder fixtures: hidden=4, heads=2 (head_dim=2), inter=8, layers=2,
// vocab=12 WordPiece tokens. Light by design: these run next to the
// giant-MoE work without competing with it.

var encoderVocab = []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]",
	"hello", "world", "##s", ".", "cafe", "hola", "mundo", ","}

func encoderFixture(arch, pooling string) *archFixture {
	meta := map[string]string{
		arch + ".block_count":               "2",
		arch + ".embedding_length":          "4",
		arch + ".feed_forward_length":       "8",
		arch + ".attention.head_count":      "2",
		arch + ".context_length":            "16",
		arch + ".attention.causal":          "false",
		arch + ".pooling_type":              pooling,
		"tokenizer.ggml.model":              "bert",
		"tokenizer.ggml.unknown_token_id":   "1",
		"tokenizer.ggml.cls_token_id":       "2",
		"tokenizer.ggml.seperator_token_id": "3",
		"tokenizer.ggml.token_type_count":   "2",
	}
	if arch == "bert" {
		meta[arch+".attention.layer_norm_epsilon"] = "1e-12"
	} else {
		meta[arch+".attention.layer_norm_epsilon"] = "1e-05"
		meta[arch+".rope.freq_base"] = "1000"
	}
	f := newArchFixture(arch, meta)
	f.info.TokenizerTokens = append([]string(nil), encoderVocab...)
	f.info.TokenizerTypes = []int32{3, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1}
	f.addSeq("token_embd.weight", []uint64{4, 12}, 1)
	f.addSeq("token_types.weight", []uint64{4, 2}, 2)
	if arch == "bert" {
		f.addSeq("position_embd.weight", []uint64{4, 16}, 3)
	}
	f.addSeq("token_embd_norm.weight", []uint64{4}, 4)
	f.addSeq("token_embd_norm.bias", []uint64{4}, 5)
	for l := 0; l < 2; l++ {
		p := "blk." + string(rune('0'+l)) + "."
		s := float64(l*20 + 10)
		f.addSeq(p+"attn_q.weight", []uint64{4, 4}, s+1)
		f.addSeq(p+"attn_k.weight", []uint64{4, 4}, s+2)
		f.addSeq(p+"attn_v.weight", []uint64{4, 4}, s+3)
		f.addSeq(p+"attn_output.weight", []uint64{4, 4}, s+4)
		if arch == "bert" {
			f.addSeq(p+"attn_q.bias", []uint64{4}, s+5)
			f.addSeq(p+"attn_k.bias", []uint64{4}, s+6)
			f.addSeq(p+"attn_v.bias", []uint64{4}, s+7)
			f.addSeq(p+"attn_output.bias", []uint64{4}, s+8)
		}
		f.addSeq(p+"attn_output_norm.weight", []uint64{4}, s+9)
		f.addSeq(p+"attn_output_norm.bias", []uint64{4}, s+10)
		f.addSeq(p+"ffn_up.weight", []uint64{4, 8}, s+11)
		if arch == "nomic-bert" {
			f.addSeq(p+"ffn_gate.weight", []uint64{4, 8}, s+12)
		} else {
			f.addSeq(p+"ffn_up.bias", []uint64{8}, s+12)
		}
		f.addSeq(p+"ffn_down.weight", []uint64{8, 4}, s+13)
		if arch == "bert" {
			f.addSeq(p+"ffn_down.bias", []uint64{4}, s+14)
		}
		f.addSeq(p+"layer_output_norm.weight", []uint64{4}, s+15)
		f.addSeq(p+"layer_output_norm.bias", []uint64{4}, s+16)
	}
	return f
}

func encoderSession(t *testing.T, f *archFixture) *nativeSession {
	t.Helper()
	enc, err := encoderFromTensors(f.info, f.tensors)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizerFromGGUF(f.info)
	if err != nil {
		t.Fatal(err)
	}
	return &nativeSession{m: Model{Name: "test-encoder"}, info: f.info, tok: tok, encoder: enc}
}

// Independent reference forward, written from the bert/nomic-bert spec
// with plain loops: token+type(+position) embeddings, embedding
// LayerNorm, post-norm layers, bidirectional attention (RoPE for
// nomic), GELU (bert) / SwiGLU (nomic) FFN.
func refEncoderForward(f *archFixture, arch string, ids []int) [][]float32 {
	T := f.tensors
	const H, heads, hd, inter = 4, 2, 2, 8
	eps := 1e-12
	if arch == "nomic-bert" {
		eps = 1e-5
	}
	ln := func(x, w, b []float32) []float32 {
		var mean float64
		for _, v := range x {
			mean += float64(v)
		}
		mean /= float64(len(x))
		var variance float64
		for _, v := range x {
			d := float64(v) - mean
			variance += d * d
		}
		variance /= float64(len(x))
		inv := 1 / math.Sqrt(variance+eps)
		out := make([]float32, len(x))
		for i, v := range x {
			bv := float64(0)
			if b != nil {
				bv = float64(b[i])
			}
			out[i] = float32((float64(v)-mean)*inv*float64(w[i]) + bv)
		}
		return out
	}
	mv := func(w, x, bias []float32, rows, cols int) []float32 {
		out := make([]float32, rows)
		for r := 0; r < rows; r++ {
			var s float64
			for c := 0; c < cols; c++ {
				s += float64(w[r*cols+c]) * float64(x[c])
			}
			if bias != nil {
				s += float64(bias[r])
			}
			out[r] = float32(s)
		}
		return out
	}
	states := make([][]float32, len(ids))
	for pos, id := range ids {
		x := append([]float32(nil), T["token_embd.weight"][id*H:(id+1)*H]...)
		for i := range x {
			x[i] += T["token_types.weight"][i] // type row 0
		}
		if arch == "bert" {
			for i := range x {
				x[i] += T["position_embd.weight"][pos*H+i]
			}
		}
		states[pos] = ln(x, T["token_embd_norm.weight"], T["token_embd_norm.bias"])
	}
	for l := 0; l < 2; l++ {
		p := "blk." + string(rune('0'+l)) + "."
		n := len(ids)
		qs := make([][]float32, n)
		ks := make([][]float32, n)
		vs := make([][]float32, n)
		for i := range states {
			qs[i] = mv(T[p+"attn_q.weight"], states[i], T[p+"attn_q.bias"], H, H)
			ks[i] = mv(T[p+"attn_k.weight"], states[i], T[p+"attn_k.bias"], H, H)
			vs[i] = mv(T[p+"attn_v.weight"], states[i], T[p+"attn_v.bias"], H, H)
			if arch == "nomic-bert" {
				// NeoX half-split RoPE, head_dim=2: pair (0,1) per
				// head, angle = pos * base^0 = pos.
				for _, qk := range [][]float32{qs[i], ks[i]} {
					for h := 0; h < heads; h++ {
						a, b := qk[h*hd], qk[h*hd+1]
						c, s := float32(math.Cos(float64(i))), float32(math.Sin(float64(i)))
						qk[h*hd] = a*c - b*s
						qk[h*hd+1] = a*s + b*c
					}
				}
			}
		}
		attn := make([][]float32, n)
		for i := 0; i < n; i++ {
			attn[i] = make([]float32, H)
			for h := 0; h < heads; h++ {
				scores := make([]float64, n)
				maxv := math.Inf(-1)
				for j := 0; j < n; j++ {
					var s float64
					for d := 0; d < hd; d++ {
						s += float64(qs[i][h*hd+d]) * float64(ks[j][h*hd+d])
					}
					scores[j] = s / math.Sqrt(hd)
					if scores[j] > maxv {
						maxv = scores[j]
					}
				}
				var sum float64
				for j := range scores {
					scores[j] = math.Exp(scores[j] - maxv)
					sum += scores[j]
				}
				for j := 0; j < n; j++ {
					w := scores[j] / sum
					for d := 0; d < hd; d++ {
						attn[i][h*hd+d] += float32(w * float64(vs[j][h*hd+d]))
					}
				}
			}
		}
		for i := range states {
			out := mv(T[p+"attn_output.weight"], attn[i], T[p+"attn_output.bias"], H, H)
			for j := range out {
				out[j] += states[i][j]
			}
			states[i] = ln(out, T[p+"attn_output_norm.weight"], T[p+"attn_output_norm.bias"])
		}
		for i := range states {
			up := mv(T[p+"ffn_up.weight"], states[i], T[p+"ffn_up.bias"], inter, H)
			mid := make([]float32, inter)
			if arch == "nomic-bert" {
				gate := mv(T[p+"ffn_gate.weight"], states[i], nil, inter, H)
				for j := range mid {
					mid[j] = float32(float64(gate[j])/(1+math.Exp(-float64(gate[j])))) * up[j]
				}
			} else {
				for j := range mid {
					mid[j] = float32(0.5 * float64(up[j]) * (1 + math.Erf(float64(up[j])/math.Sqrt2)))
				}
			}
			down := mv(T[p+"ffn_down.weight"], mid, T[p+"ffn_down.bias"], H, inter)
			for j := range down {
				down[j] += states[i][j]
			}
			states[i] = ln(down, T[p+"layer_output_norm.weight"], T[p+"layer_output_norm.bias"])
		}
	}
	return states
}

func TestEncoderForwardMatchesReference(t *testing.T) {
	ids := []int{2, 4, 5, 3} // [CLS] hello world [SEP]
	for _, arch := range []string{"bert", "nomic-bert"} {
		f := encoderFixture(arch, "1")
		s := encoderSession(t, f)
		got, err := s.encoder.forward(context.Background(), ids)
		if err != nil {
			t.Fatalf("%s: %v", arch, err)
		}
		want := refEncoderForward(f, arch, ids)
		for i := range want {
			for j := range want[i] {
				if math.Abs(float64(got[i][j]-want[i][j])) > 1e-5 {
					t.Fatalf("%s state[%d][%d]=%v want %v", arch, i, j, got[i][j], want[i][j])
				}
			}
		}
	}
}

func TestEncoderSessionEmbedMeanClsBidirectional(t *testing.T) {
	// Mean pooling (nomic): session vector = pooled reference states,
	// WordPiece ids [CLS] hello world [SEP], unit norm, deterministic.
	f := encoderFixture("nomic-bert", "1")
	s := encoderSession(t, f)
	vecs, info, err := s.embedInputs(context.Background(), []string{"Hello world"}, true, 0)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode != "model-mean" || info.Dims != 4 || info.PromptTokens != 4 {
		t.Fatalf("info=%+v", info)
	}
	want := poolStates(refEncoderForward(f, "nomic-bert", []int{2, 4, 5, 3}), "mean")
	for i := range want {
		if math.Abs(vecs[0][i]-want[i]) > 1e-5 {
			t.Fatalf("mean vec %v want %v", vecs[0], want)
		}
	}
	again, _, err := s.embedInputs(context.Background(), []string{"Hello world"}, true, 0)
	if err != nil || again[0][0] != vecs[0][0] {
		t.Fatalf("not deterministic: %v %v", again, err)
	}
	// CLS pooling (bert) must be bidirectional: changing the suffix
	// changes the [CLS] vector. A causal trunk would return the
	// identical position-0 vector for both inputs.
	cls := encoderSession(t, encoderFixture("bert", "2"))
	pair, info, err := cls.embedInputs(context.Background(), []string{"hello world", "hello hola"}, true, 0)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode != "model-cls" {
		t.Fatalf("info=%+v", info)
	}
	same := true
	for i := range pair[0] {
		if pair[0][i] != pair[1][i] {
			same = false
		}
	}
	if same {
		t.Fatalf("cls vectors identical for different suffixes (not bidirectional): %v", pair[0])
	}
}

func TestEncoderFusedQKVMatchesSplit(t *testing.T) {
	split := encoderFixture("bert", "1")
	fused := encoderFixture("bert", "1")
	// Rebuild the fused fixture's table/tensors: drop q/k/v, add qkv.
	fused.info.Tensors = nil
	for _, tn := range split.info.Tensors {
		if strings.Contains(tn.Name, "attn_q.") || strings.Contains(tn.Name, "attn_k.") ||
			strings.Contains(tn.Name, "attn_v.") {
			continue
		}
		fused.info.Tensors = append(fused.info.Tensors, tn)
	}
	for l := 0; l < 2; l++ {
		p := "blk." + string(rune('0'+l)) + "."
		var w, b []float32
		for _, part := range []string{"attn_q", "attn_k", "attn_v"} {
			w = append(w, split.tensors[p+part+".weight"]...)
			b = append(b, split.tensors[p+part+".bias"]...)
			delete(fused.tensors, p+part+".weight")
			delete(fused.tensors, p+part+".bias")
		}
		fused.add(p+"attn_qkv.weight", []uint64{4, 12}, w)
		fused.add(p+"attn_qkv.bias", []uint64{12}, b)
	}
	ids := []int{2, 4, 5, 3}
	a, err := encoderSession(t, split).encoder.forward(context.Background(), ids)
	if err != nil {
		t.Fatal(err)
	}
	b, err := encoderSession(t, fused).encoder.forward(context.Background(), ids)
	if err != nil {
		t.Fatal(err)
	}
	for i := range a {
		for j := range a[i] {
			if a[i][j] != b[i][j] {
				t.Fatalf("fused vs split state[%d][%d] %v != %v", i, j, b[i][j], a[i][j])
			}
		}
	}
}

func TestEncoderBlockersAndInventory(t *testing.T) {
	// pooling_type=rank: assembles, embed refused as unavailable.
	rank := encoderSession(t, encoderFixture("bert", "4"))
	if _, _, err := rank.embedInputs(context.Background(), []string{"hello"}, true, 0); !errors.Is(err, errEmbedUnavailable) {
		t.Fatalf("rank: err=%v", err)
	}
	// Dense head after pooling: refused, not pooled past.
	f := encoderFixture("nomic-bert", "1")
	f.addSeq("dense_2.weight", []uint64{4, 4}, 99)
	head := encoderSession(t, f)
	if _, _, err := head.embedInputs(context.Background(), []string{"hello"}, true, 0); !errors.Is(err, errEmbedUnavailable) {
		t.Fatalf("dense head: err=%v", err)
	}
	// Closed inventory: an unknown tensor fails assembly naming it.
	f = encoderFixture("bert", "1")
	f.addSeq("blk.0.attn_norm.weight", []uint64{4}, 98)
	if _, err := encoderFromTensors(f.info, f.tensors); err == nil ||
		!strings.Contains(err.Error(), "attn_norm") {
		t.Fatalf("unknown tensor: err=%v", err)
	}
	// bert without position table / nomic with one / bert with gate.
	f = encoderFixture("bert", "1")
	delete(f.tensors, "position_embd.weight")
	f.info.Tensors = f.info.Tensors[:0]
	for name := range f.tensors {
		_ = name
	}
	// rebuild table from a fresh fixture minus position_embd
	fresh := encoderFixture("bert", "1")
	for _, tn := range fresh.info.Tensors {
		if tn.Name != "position_embd.weight" {
			f.info.Tensors = append(f.info.Tensors, tn)
		}
	}
	if _, err := encoderFromTensors(f.info, f.tensors); err == nil ||
		!strings.Contains(err.Error(), "position_embd") {
		t.Fatalf("bert no position: err=%v", err)
	}
	f = encoderFixture("nomic-bert", "1")
	f.addSeq("position_embd.weight", []uint64{4, 16}, 97)
	if _, err := encoderFromTensors(f.info, f.tensors); err == nil ||
		!strings.Contains(err.Error(), "position_embd") {
		t.Fatalf("nomic with position: err=%v", err)
	}
	f = encoderFixture("bert", "1")
	f.addSeq("blk.0.ffn_gate.weight", []uint64{4, 8}, 96)
	if _, err := encoderFromTensors(f.info, f.tensors); err == nil ||
		!strings.Contains(err.Error(), "ffn_gate") {
		t.Fatalf("bert with gate: err=%v", err)
	}
	// Other encoder archs are refused by name, not approximated.
	f = encoderFixture("bert", "1")
	f.info.Metadata["general.architecture"] = "jina-bert-v2"
	if _, err := parseEncoderConfig(f.info); err == nil {
		t.Fatal("jina-bert-v2 accepted")
	}
}

func TestEncoderTruncateKeepsSEP(t *testing.T) {
	t.Setenv("LIGHTLLAMA_EMBED_MAX_TOKENS", "4")
	s := encoderSession(t, encoderFixture("bert", "3")) // last pooling
	vecs, info, err := s.embedInputs(context.Background(),
		[]string{"hello world hola mundo hello world"}, true, 0)
	if err != nil {
		t.Fatal(err)
	}
	if info.PromptTokens != 4 {
		t.Fatalf("prompt tokens %d", info.PromptTokens)
	}
	// Truncated sequence is [CLS] hello world [SEP]: last pooling
	// over it must equal the explicit forward of those ids.
	states, err := s.encoder.forward(context.Background(), []int{2, 4, 5, 3})
	if err != nil {
		t.Fatal(err)
	}
	want := poolStates(states, "last")
	for i := range want {
		if vecs[0][i] != want[i] {
			t.Fatalf("truncated vec %v want %v (SEP not preserved?)", vecs[0], want)
		}
	}
	if _, _, err := s.embedInputs(context.Background(),
		[]string{"hello world hola mundo"}, false, 0); !errors.Is(err, errEmbedTooLong) {
		t.Fatalf("truncate=false: err=%v", err)
	}
}

func TestWordPieceTokenizer(t *testing.T) {
	f := encoderFixture("bert", "1")
	tok, err := tokenizerFromGGUF(f.info)
	if err != nil {
		t.Fatal(err)
	}
	if tok.CLS != 2 || tok.SEP != 3 || tok.UNK != 1 {
		t.Fatalf("anchors cls=%d sep=%d unk=%d", tok.CLS, tok.SEP, tok.UNK)
	}
	for text, want := range map[string][]int{
		"Hello worlds.": {4, 5, 6, 7}, // lower fallback + ##s + punct
		"café":          {8},          // accent strip fallback
		"hola, mundo":   {9, 11, 10},
		"zqx":           {1}, // whole word [UNK]
		"hello   world": {4, 5},
	} {
		got, err := tok.Encode(text, EncodeOptions{})
		if err != nil {
			t.Fatalf("%q: %v", text, err)
		}
		if len(got) != len(want) {
			t.Fatalf("%q ids %v want %v", text, got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%q ids %v want %v", text, got, want)
			}
		}
	}
	if dec, err := tok.Decode([]int{4, 5, 6, 7}, false); err != nil || dec != "hello worlds ." {
		t.Fatalf("decode %q %v", dec, err)
	}
	// Cased vocab: exact form wins over the lowercase fallback.
	cased := &GGUFInfo{
		Metadata:        map[string]string{"tokenizer.ggml.model": "bert"},
		TokenizerTokens: []string{"[UNK]", "Hello", "hello"},
		TokenizerTypes:  []int32{2, 1, 1},
	}
	ct, err := tokenizerFromGGUF(cased)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := ct.Encode("Hello", EncodeOptions{}); len(got) != 1 || got[0] != 1 {
		t.Fatalf("cased Hello ids %v", got)
	}
	if got, _ := ct.Encode("HELLO", EncodeOptions{}); len(got) != 1 || got[0] != 2 {
		t.Fatalf("cased HELLO ids %v", got)
	}
}

func TestDeriveCapabilitiesEncoder(t *testing.T) {
	cliTestEnv(t)
	m := Model{Name: "acme/nomic-embed:model.gguf", Repo: "acme/nomic-embed", File: "model.gguf"}
	f := encoderFixture("nomic-bert", "1")
	set, err := mergeShardInfos(m, []*GGUFInfo{f.info})
	if err != nil {
		t.Fatal(err)
	}
	caps := strings.Join(deriveCapabilities(m, set), ",")
	if !strings.Contains(caps, "embedding") {
		t.Fatalf("caps %s: no embedding", caps)
	}
	for _, bad := range []string{"completion", "native-run", "chat", "tools"} {
		if strings.Contains(caps, bad) {
			t.Fatalf("caps %s: encoder claims %s", caps, bad)
		}
	}
}
