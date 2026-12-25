package main

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

// Synthetic fixtures only: F32 tensors (type 0, 4 B/elem) so every byte
// expectation below is exact hand arithmetic, no model download.

func planTensor(name string, dims ...uint64) TensorInfo {
	return TensorInfo{Name: name, Dims: dims, Type: 0}
}

func planInfo(arch string, meta map[string]string, tensors ...TensorInfo) *GGUFInfo {
	m := map[string]string{"general.architecture": arch}
	for k, v := range meta {
		m[k] = v
	}
	return &GGUFInfo{Metadata: m, MetadataArrays: map[string]ggufArray{}, Tensors: tensors}
}

// denseLayer: hidden 8, kv rows 4, ffn 16. Bytes: norms 32+32, q 256,
// k 128, v 128, out 256, gate/up/down 512 each = 2368.
func denseLayerTensors(layer int) []TensorInfo {
	p := fmt.Sprintf("blk.%d.", layer)
	return []TensorInfo{
		planTensor(p+"attn_norm.weight", 8),
		planTensor(p+"attn_q.weight", 8, 8),
		planTensor(p+"attn_k.weight", 8, 4),
		planTensor(p+"attn_v.weight", 8, 4),
		planTensor(p+"attn_output.weight", 8, 8),
		planTensor(p+"ffn_norm.weight", 8),
		planTensor(p+"ffn_gate.weight", 8, 16),
		planTensor(p+"ffn_up.weight", 8, 16),
		planTensor(p+"ffn_down.weight", 16, 8),
	}
}

func denseInfo(layers int, meta map[string]string) *GGUFInfo {
	tensors := []TensorInfo{
		planTensor("token_embd.weight", 8, 16), // 512 B, row 32 B
		planTensor("output_norm.weight", 8),    // 32 B
		planTensor("output.weight", 8, 16),     // 512 B
	}
	for i := 0; i < layers; i++ {
		tensors = append(tensors, denseLayerTensors(i)...)
	}
	if meta == nil {
		meta = map[string]string{}
	}
	if _, ok := meta["llama.block_count"]; !ok {
		meta["llama.block_count"] = fmt.Sprint(layers)
	}
	return planInfo("llama", meta, tensors...)
}

func TestClassifyAnalyzeTensor(t *testing.T) {
	cases := []struct {
		name  string
		class string
		layer int
	}{
		{"token_embd.weight", tensorClassEmbed, -1},
		{"per_layer_token_embd.weight", tensorClassEmbed, -1},
		{"output.weight", tensorClassLMHead, -1},
		{"lm_head.weight", tensorClassLMHead, -1},
		{"output_norm.weight", tensorClassNorm, -1},
		{"blk.3.attn_norm.weight", tensorClassNorm, 3},
		{"blk.3.attn_q_norm.weight", tensorClassNorm, 3},
		{"blk.3.attn_kv_a_norm.weight", tensorClassNorm, 3},
		{"blk.3.attn_q.weight", tensorClassAttention, 3},
		{"blk.3.attn_compressor_kv.weight", tensorClassAttention, 3},
		{"blk.3.attn_sinks.weight", tensorClassAttention, 3},
		{"blk.3.attn_kv_a_mqa.weight", tensorClassMLA, 3},
		{"blk.3.attn_kv_b.weight", tensorClassMLA, 3},
		{"blk.3.attn_q_a.weight", tensorClassMLA, 3},
		{"blk.3.attn_q_b.weight", tensorClassMLA, 3},
		{"blk.3.attn_kv.weight", tensorClassMLA, 3},
		{"blk.3.ssm_conv1d.weight", tensorClassSSM, 3},
		{"blk.3.ssm_a", tensorClassSSM, 3},
		{"blk.3.ffn_gate.weight", tensorClassFFNDense, 3},
		{"blk.3.ffn_gate_exps.weight", tensorClassExpertRoute, 3},
		{"blk.3.ffn_gate_up_exps.weight", tensorClassExpertRoute, 3},
		{"blk.3.ffn_gate.7.weight", tensorClassExpertRoute, 3},
		{"blk.3.ffn_gate_shexp.weight", tensorClassExpertShare, 3},
		{"blk.3.ffn_gate_inp.weight", tensorClassRouter, 3},
		{"blk.3.ffn_gate_inp_shexp.weight", tensorClassRouter, 3},
		{"blk.3.exp_probs_b.bias", tensorClassRouter, 3},
		{"blk.3.indexer.q_proj.weight", tensorClassIndexer, 3},
		{"blk.3.ple_key.weight", tensorClassPLE, 3},
		{"blk.3.engram_kv.weight", tensorClassPLE, 3},
		{"blk.3.hc_attn_fn.weight", tensorClassHyperConn, 3},
		{"output_hc_down.weight", tensorClassHyperConn, -1},
		{"blk.3.exotic.weight", tensorClassOther, 3},
	}
	for _, c := range cases {
		class, layer, _ := classifyAnalyzeTensor(c.name)
		if class != c.class || layer != c.layer {
			t.Errorf("%s: got (%s,%d) want (%s,%d)", c.name, class, layer, c.class, c.layer)
		}
	}
	if _, _, id := classifyAnalyzeTensor("blk.3.ffn_gate.7.weight"); id != 7 {
		t.Errorf("per-expert id = %d, want 7", id)
	}
}

func TestAnalyzePlanDense(t *testing.T) {
	info := denseInfo(2, map[string]string{"llama.context_length": "4096"})
	p := buildAnalyzePlanFromTensors(info, analyzePlanOptions{
		ModelName: "dense:test", RAMBytes: 1 << 30, CacheBudgetBytes: 32 << 30,
		FallbackKnown: true, FallbackEligible: true,
	})
	// total = embed 512 + head 512 + norm 32 + 2*2368 = 5792
	if p.TotalBytes != 5792 || p.DeterministicBytes != 4768 || p.RoutedExpertBytes != 0 {
		t.Fatalf("bytes total=%d det=%d routed=%d", p.TotalBytes, p.DeterministicBytes, p.RoutedExpertBytes)
	}
	// active = deterministic + embed row 32 + full head 512
	if p.ActiveBytesPerToken != 5312 || p.ResidentBytes != 4768 || p.StreamedBytes != 1024 {
		t.Fatalf("active=%d resident=%d streamed=%d", p.ActiveBytesPerToken, p.ResidentBytes, p.StreamedBytes)
	}
	if p.Kind != "dense" || p.Layers != 2 || p.Hidden != 8 || p.Vocab != 16 || p.TiedLMHead {
		t.Fatalf("kind=%s layers=%d hidden=%d vocab=%d tied=%v", p.Kind, p.Layers, p.Hidden, p.Vocab, p.TiedLMHead)
	}
	if len(p.LayerPlans) != 2 || p.LayerPlans[0].Bytes != 2368 || p.LayerPlans[0].Kind != "attn+dense" {
		t.Fatalf("layer plans %+v", p.LayerPlans)
	}
	// KV exact from shapes: (4+4) values * 2 B * 2 layers = 32 B/token
	if p.KV.Mode != "gqa" || p.KV.BytesPerToken != 32 || p.KV.BytesAtContext != 32*8192 ||
		p.KV.BytesAtModelContext != 32*4096 {
		t.Fatalf("kv %+v", p.KV)
	}
	if p.PrewarmBytes != 4768+512 {
		t.Fatalf("prewarm=%d", p.PrewarmBytes)
	}
	if p.Strategy != "native-resident" || !p.RAM.Fits {
		t.Fatalf("strategy=%s fits=%v reasons=%v", p.Strategy, p.RAM.Fits, p.Reasons)
	}
	// JSON + text are integrable renderings of the same plan.
	b, err := json.Marshal(p)
	if err != nil || !strings.Contains(string(b), `"strategy":"native-resident"`) ||
		!strings.Contains(string(b), `"layers_detail"`) {
		t.Fatalf("json err=%v body=%s", err, b)
	}
	if txt := formatAnalyzePlan(p); !strings.Contains(txt, "plan strategy=native-resident") ||
		!strings.Contains(txt, "plan kv mode=gqa") {
		t.Fatalf("text:\n%s", txt)
	}
}

func TestAnalyzePlanDenseTightRAMStrategies(t *testing.T) {
	info := denseInfo(2, nil)
	// Trunk 4768 + KV@8192 262144 cannot fit 64 KiB RAM.
	base := analyzePlanOptions{ModelName: "dense:test", RAMBytes: 64 << 10, FallbackKnown: true}
	p := buildAnalyzePlanFromTensors(info, base)
	if p.Strategy != "native-stream-tight" || p.RAM.Fits || p.RAM.LayerStreamBytes <= 0 {
		t.Fatalf("tight: strategy=%s fits=%v layer_stream=%d", p.Strategy, p.RAM.Fits, p.RAM.LayerStreamBytes)
	}
	base.FallbackEligible = true
	if p := buildAnalyzePlanFromTensors(info, base); p.Strategy != "fallback" {
		t.Fatalf("tight+fallback: strategy=%s", p.Strategy)
	}
	// KV budget warning: max context for 16 KiB budget at 32 B/token = 512.
	if p.KV.MaxContextForBudget != 512 {
		t.Fatalf("max ctx=%d want 512", p.KV.MaxContextForBudget)
	}
	found := false
	for _, w := range p.Warnings {
		if strings.Contains(w, "cap context") {
			found = true
		}
	}
	if !found {
		t.Fatalf("warnings=%v", p.Warnings)
	}
}

// moeLayer: attention trunk + router + shared expert + routed experts.
// attn part of denseLayer without ffn: 32+256+128+128+256+32 = 832.
// router [8,4]=128, shared 3*512=1536, routed 3 * [8,16,4]=2048 -> 6144.
func moeLayerTensors(layer int) []TensorInfo {
	p := fmt.Sprintf("blk.%d.", layer)
	return []TensorInfo{
		planTensor(p+"attn_norm.weight", 8),
		planTensor(p+"attn_q.weight", 8, 8),
		planTensor(p+"attn_k.weight", 8, 4),
		planTensor(p+"attn_v.weight", 8, 4),
		planTensor(p+"attn_output.weight", 8, 8),
		planTensor(p+"ffn_norm.weight", 8),
		planTensor(p+"ffn_gate_inp.weight", 8, 4),
		planTensor(p+"ffn_gate_shexp.weight", 8, 16),
		planTensor(p+"ffn_up_shexp.weight", 8, 16),
		planTensor(p+"ffn_down_shexp.weight", 16, 8),
		planTensor(p+"ffn_gate_exps.weight", 8, 16, 4),
		planTensor(p+"ffn_up_exps.weight", 8, 16, 4),
		planTensor(p+"ffn_down_exps.weight", 16, 8, 4),
	}
}

func moeInfo(meta map[string]string) *GGUFInfo {
	tensors := []TensorInfo{
		planTensor("token_embd.weight", 8, 16),
		planTensor("output_norm.weight", 8),
		planTensor("output.weight", 8, 16),
	}
	tensors = append(tensors, denseLayerTensors(0)...) // leading dense
	tensors = append(tensors, moeLayerTensors(1)...)
	tensors = append(tensors, moeLayerTensors(2)...)
	m := map[string]string{
		"qwen3moe.block_count": "3", "qwen3moe.expert_count": "4",
		"qwen3moe.expert_used_count": "2", "qwen3moe.expert_shared_count": "1",
	}
	for k, v := range meta {
		m[k] = v
	}
	return planInfo("qwen3moe", m, tensors...)
}

func TestAnalyzePlanMoEMixed(t *testing.T) {
	p := buildAnalyzePlanFromTensors(moeInfo(nil), analyzePlanOptions{
		ModelName: "moe:test", RAMBytes: 1 << 30, // no cache budget -> stream
	})
	if p.Kind != "mixed" || p.ExpertLayers != 2 || p.DenseLayers != 1 ||
		p.ExpertCount != 4 || p.ExpertTopK != 2 || p.SharedExperts != 1 {
		t.Fatalf("kind=%s expert_layers=%d dense=%d experts=%d topk=%d shared=%d",
			p.Kind, p.ExpertLayers, p.DenseLayers, p.ExpertCount, p.ExpertTopK, p.SharedExperts)
	}
	if p.RoutedExpertBytes != 2*6144 || p.PerExpertBytes != 1536 {
		t.Fatalf("routed=%d per_expert=%d", p.RoutedExpertBytes, p.PerExpertBytes)
	}
	// deterministic = norm 32 + dense layer 2368 + 2*(832+128+1536) = 7392
	if p.DeterministicBytes != 7392 || p.ResidentBytes != 7392 {
		t.Fatalf("det=%d resident=%d", p.DeterministicBytes, p.ResidentBytes)
	}
	// active = det + embed row 32 + head 512 + 2 layers * top2/4 * 6144
	if want := int64(7392 + 32 + 512 + 2*3072); p.ActiveBytesPerToken != want {
		t.Fatalf("active=%d want %d", p.ActiveBytesPerToken, want)
	}
	if p.StreamedBytes != 2*6144+512+512 {
		t.Fatalf("streamed=%d", p.StreamedBytes)
	}
	if p.LayerPlans[1].Kind != "attn+moe" || p.LayerPlans[1].PerExpertBytes != 1536 ||
		p.LayerPlans[1].ActiveBytesPerToken != 832+128+1536+3072 {
		t.Fatalf("moe layer %+v", p.LayerPlans[1])
	}
	if p.Strategy != "native-stream" {
		t.Fatalf("strategy=%s reasons=%v", p.Strategy, p.Reasons)
	}
	// Same model, everything fits RAM+cache -> native-resident.
	p2 := buildAnalyzePlanFromTensors(moeInfo(nil), analyzePlanOptions{
		RAMBytes: 1 << 30, CacheBudgetBytes: 32 << 30})
	if p2.Strategy != "native-resident" || !p2.RAM.RoutedFitsCache {
		t.Fatalf("resident strategy=%s", p2.Strategy)
	}
}

func TestAnalyzePlanPrewarmStrategyAndMissingTopK(t *testing.T) {
	// Huge shared expert (F16 [8192,131072] = 2 GiB deterministic) makes
	// the router-independent set worth prewarming; shapes only, no alloc.
	info := moeInfo(nil)
	info.Tensors = append(info.Tensors, TensorInfo{
		Name: "blk.1.ffn_gate_shexp.weight", Dims: []uint64{8192, 131072}, Type: 1})
	// Note: duplicate name is fine for the pure planner (it sums tensors).
	p := buildAnalyzePlanFromTensors(info, analyzePlanOptions{RAMBytes: 16 << 30})
	if p.Strategy != "prewarm+native-stream" || p.PrewarmBytes < 2<<30 {
		t.Fatalf("strategy=%s prewarm=%d reasons=%v", p.Strategy, p.PrewarmBytes, p.Reasons)
	}
	// Missing expert_used_count: 1-expert lower bound + warning, no guess.
	info2 := moeInfo(map[string]string{"qwen3moe.expert_used_count": "0"})
	p2 := buildAnalyzePlanFromTensors(info2, analyzePlanOptions{RAMBytes: 1 << 30})
	if want := int64(7392 + 32 + 512 + 2*1536); p2.ActiveBytesPerToken != want {
		t.Fatalf("missing topk active=%d want %d", p2.ActiveBytesPerToken, want)
	}
	found := false
	for _, w := range p2.Warnings {
		if strings.Contains(w, "expert_used_count missing") {
			found = true
		}
	}
	if !found {
		t.Fatalf("warnings=%v", p2.Warnings)
	}
}

func TestAnalyzePlanMLAAndSSMHybrid(t *testing.T) {
	tensors := []TensorInfo{
		planTensor("token_embd.weight", 8, 16),
		planTensor("output_norm.weight", 8),
		planTensor("output.weight", 8, 16),
		// layer 0: SSM + MoE
		planTensor("blk.0.attn_norm.weight", 8),
		planTensor("blk.0.ssm_conv1d.weight", 4, 24),
		planTensor("blk.0.ssm_out.weight", 16, 8),
		planTensor("blk.0.ffn_gate_inp.weight", 8, 4),
		planTensor("blk.0.ffn_gate_exps.weight", 8, 16, 4),
		planTensor("blk.0.ffn_up_exps.weight", 8, 16, 4),
		planTensor("blk.0.ffn_down_exps.weight", 16, 8, 4),
		// layer 1: MLA (latent width 6) + dense FFN
		planTensor("blk.1.attn_norm.weight", 8),
		planTensor("blk.1.attn_q_a.weight", 8, 4),
		planTensor("blk.1.attn_kv_a_mqa.weight", 8, 6),
		planTensor("blk.1.attn_kv_b.weight", 4, 16),
		planTensor("blk.1.attn_q_b.weight", 4, 16),
		planTensor("blk.1.attn_output.weight", 8, 8),
		planTensor("blk.1.ffn_gate.weight", 8, 16),
		planTensor("blk.1.ffn_up.weight", 8, 16),
		planTensor("blk.1.ffn_down.weight", 16, 8),
	}
	info := planInfo("hybrid", map[string]string{
		"hybrid.block_count": "2", "hybrid.expert_count": "4",
		"hybrid.expert_used_count": "1", "hybrid.ssm.state_size": "4",
		"hybrid.ssm.time_step_rank": "2",
	}, tensors...)
	p := buildAnalyzePlanFromTensors(info, analyzePlanOptions{RAMBytes: 1 << 30})
	if p.SSMLayers != 1 || p.MLALayers != 1 || p.LayerPlans[0].Kind != "ssm+moe" ||
		p.LayerPlans[1].Kind != "mla+dense" {
		t.Fatalf("ssm=%d mla=%d kinds=%s/%s", p.SSMLayers, p.MLALayers,
			p.LayerPlans[0].Kind, p.LayerPlans[1].Kind)
	}
	// KV: only the MLA layer caches, latent 6 values * 2 B = 12 B/token;
	// SSM state is constant: 1 layer * 2 heads * 4^2 * 4 B = 128 B.
	if p.KV.Mode != "hybrid" || p.KV.BytesPerToken != 12 || p.KV.SSMStateBytes != 128 ||
		p.KV.AttentionLayers != 1 || p.KV.SSMLayers != 1 {
		t.Fatalf("kv %+v", p.KV)
	}
}

func TestAnalyzePlanSlidingWindowKV(t *testing.T) {
	info := denseInfo(4, map[string]string{"llama.attention.sliding_window": "100"})
	info.MetadataArrays["llama.attention.sliding_window_pattern"] =
		ggufArray{ElemType: 4, Uints: []uint64{1, 1, 1, 0}}
	p := buildAnalyzePlanFromTensors(info, analyzePlanOptions{
		RAMBytes: 83200, ContextTokens: 1000}) // KV budget = RAM/4 = 20800
	// per layer 16 B/token; uncapped 64; @1000 = 16*1000 + 48*100 = 20800
	if p.KV.BytesPerToken != 64 || p.KV.BytesAtContext != 20800 ||
		p.KV.SlidingLayers != 3 || p.KV.AttentionLayers != 4 {
		t.Fatalf("kv %+v", p.KV)
	}
	if p.KV.MaxContextForBudget != 1000 {
		t.Fatalf("max ctx=%d want 1000", p.KV.MaxContextForBudget)
	}
	if got := maxContextForKV(16, 48, 100, 3200); got != 50 { // region 1
		t.Fatalf("maxContextForKV region1=%d want 50", got)
	}
	if got := maxContextForKV(0, 48, 100, 1<<20); got != 1<<30 { // KV stops growing
		t.Fatalf("maxContextForKV sliding-only=%d", got)
	}
}

func TestAnalyzePlanTiedUnknownAndOther(t *testing.T) {
	info := planInfo("llama", map[string]string{"llama.block_count": "1"},
		planTensor("token_embd.weight", 8, 16),
		planTensor("output_norm.weight", 8),
		planTensor("blk.0.attn_q.weight", 8, 8),
		planTensor("blk.0.attn_k.weight", 8, 4),
		planTensor("blk.0.attn_v.weight", 8, 4),
		TensorInfo{Name: "blk.0.exotic.weight", Dims: []uint64{8, 64}, Type: 0},
		TensorInfo{Name: "blk.0.mystery.weight", Dims: []uint64{8, 8}, Type: 99},
	)
	p := buildAnalyzePlanFromTensors(info, analyzePlanOptions{RAMBytes: 1 << 30})
	if !p.TiedLMHead || p.LMHeadBytes != 512 || p.EmbedBytes != 512 {
		t.Fatalf("tied=%v head=%d embed=%d", p.TiedLMHead, p.LMHeadBytes, p.EmbedBytes)
	}
	// active = det (32+256+128+128+2048) + embed row 32 + tied head 512
	if want := int64(2592 + 32 + 512); p.ActiveBytesPerToken != want {
		t.Fatalf("active=%d want %d", p.ActiveBytesPerToken, want)
	}
	if p.UnknownTypeTensors != 1 {
		t.Fatalf("unknown=%d", p.UnknownTypeTensors)
	}
	joined := strings.Join(p.Warnings, " | ")
	if !strings.Contains(joined, "unknown GGML") || !strings.Contains(joined, "unclassified") {
		t.Fatalf("warnings=%v", p.Warnings)
	}
}

func TestAnalyzePlanMTPAndPerExpertLayout(t *testing.T) {
	tensors := []TensorInfo{
		planTensor("token_embd.weight", 8, 16),
		planTensor("output_norm.weight", 8),
		planTensor("output.weight", 8, 16),
	}
	tensors = append(tensors, denseLayerTensors(0)...)
	tensors = append(tensors, denseLayerTensors(1)...)
	// MTP block: huge routed experts that must not count as active.
	tensors = append(tensors,
		planTensor("blk.2.ffn_gate_exps.weight", 8, 16, 4),
		planTensor("blk.2.ffn_up_exps.weight", 8, 16, 4),
		planTensor("blk.2.ffn_down_exps.weight", 16, 8, 4))
	info := planInfo("qwen4exp", map[string]string{
		"qwen4exp.block_count": "3", "qwen4exp.nextn_predict_layers": "1",
		"qwen4exp.expert_count": "4", "qwen4exp.expert_used_count": "2",
	}, tensors...)
	p := buildAnalyzePlanFromTensors(info, analyzePlanOptions{RAMBytes: 1 << 30})
	if p.Layers != 3 || p.TrunkLayers != 2 || p.MTPLayers != 1 ||
		p.LayerPlans[2].Kind != "mtp" || p.ExpertLayers != 0 {
		t.Fatalf("layers=%d trunk=%d mtp=%d kind=%s expert_layers=%d",
			p.Layers, p.TrunkLayers, p.MTPLayers, p.LayerPlans[2].Kind, p.ExpertLayers)
	}
	// Routed bytes are trunk-only (decode fetch set); MTP bytes are separate.
	if p.RoutedExpertBytes != 0 || p.MTPBytes != 3*2048 || p.LayerPlans[2].ActiveBytesPerToken != 0 ||
		p.ActiveBytesPerToken != 5312 { // same active as the 2-layer dense model
		t.Fatalf("routed=%d mtp_bytes=%d mtp_active=%d active=%d", p.RoutedExpertBytes, p.MTPBytes,
			p.LayerPlans[2].ActiveBytesPerToken, p.ActiveBytesPerToken)
	}

	// Per-expert layout: blk.0.ffn_gate.<id>.weight, 2 experts, top-1.
	info2 := planInfo("mixtral", map[string]string{
		"mixtral.block_count": "1", "mixtral.expert_count": "2",
		"mixtral.expert_used_count": "1",
	},
		planTensor("token_embd.weight", 8, 16),
		planTensor("output.weight", 8, 16),
		planTensor("blk.0.attn_k.weight", 8, 4),
		planTensor("blk.0.attn_v.weight", 8, 4),
		planTensor("blk.0.ffn_gate.0.weight", 8, 16),
		planTensor("blk.0.ffn_gate.1.weight", 8, 16),
	)
	p2 := buildAnalyzePlanFromTensors(info2, analyzePlanOptions{RAMBytes: 1 << 30})
	if p2.RoutedExpertBytes != 1024 || p2.ExpertCount != 2 || p2.PerExpertBytes != 512 {
		t.Fatalf("per-expert routed=%d experts=%d per=%d", p2.RoutedExpertBytes, p2.ExpertCount, p2.PerExpertBytes)
	}
	// active = k/v 256 + embed row 32 + head 512 + 1/2 of routed 512
	if want := int64(256 + 32 + 512 + 512); p2.ActiveBytesPerToken != want {
		t.Fatalf("per-expert active=%d want %d", p2.ActiveBytesPerToken, want)
	}
}

func TestAnalyzePlanUnsupportedAndWrapper(t *testing.T) {
	opts := analyzePlanOptions{RAMBytes: 1 << 30, FallbackKnown: true,
		NativeUnsupported: []string{"blk.0.ssm_a"}}
	if p := buildAnalyzePlanFromTensors(denseInfo(1, nil), opts); p.Strategy != "blocked" {
		t.Fatalf("unsupported strategy=%s", p.Strategy)
	}
	opts.FallbackEligible = true
	if p := buildAnalyzePlanFromTensors(denseInfo(1, nil), opts); p.Strategy != "fallback" {
		t.Fatalf("unsupported+fallback strategy=%s", p.Strategy)
	}
	if p := buildAnalyzePlanFromTensors(nil, opts); p.Strategy != "blocked" {
		t.Fatalf("nil strategy=%s", p.Strategy)
	}
	// Wrapper: the one-line analyze hook.
	m := Model{Name: "dense:test", SizeGB: 0.001, Runnable: true}
	set := &shardSet{Model: m, Merged: denseInfo(2, nil)}
	hw := hardwareProfile{RAMBytes: 8 << 30, DiskFree: 100 << 30, CacheGB: 32, CPUs: 4}
	p := buildAnalyzePlan(m, set, hw)
	if p.Model != "dense:test" || p.Strategy != "native-resident" || p.RAM.CacheBudgetBytes == 0 {
		t.Fatalf("wrapper plan model=%s strategy=%s cache=%d", p.Model, p.Strategy, p.RAM.CacheBudgetBytes)
	}
	if p := buildAnalyzePlan(m, nil, hw); p.Strategy != "blocked" {
		t.Fatalf("wrapper nil set strategy=%s", p.Strategy)
	}
}
