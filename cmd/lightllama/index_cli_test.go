package main

// Tests for the `index` CLI surface over a fake in-memory index in
// the real modelindex.go schema: parsing, filtering, summary (with
// expert sub-entries not double-counted), fetch-plan coalescing and
// rendering. No network, no model files, no core builder involved.

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

// fakeIndex: 2 shards, 2 layers. Tensor-level entries carry File;
// expert slices of the stacked expert tensors are sub-entries with
// File empty, exactly as buildModelIndexProbed emits them. Heat
// follows indexHeatFor: embed/router/lm_head critical, attention
// (deterministic trunk) hot, routed experts cold.
func fakeIndex() *modelIndex {
	const f0, f1 = "model-00001-of-00002.gguf", "model-00002-of-00002.gguf"
	return &modelIndex{
		Version:      modelIndexVersion,
		ModelName:    "fake:1b",
		Architecture: "fake",
		HeaderBytes:  3000,
		Shards: []indexShard{
			{File: f0, ContentLength: 600_000, HeaderBytes: 2000, DataStart: 2000, TensorCount: 4},
			{File: f1, ContentLength: 400_000, HeaderBytes: 1000, DataStart: 1000, TensorCount: 3},
		},
		Entries: []indexEntry{
			{Name: "token_embd.weight", Shard: 0, File: f0, Start: 2000, Length: 100_000, Layer: -1, Expert: -1, Class: tensorClassEmbed, Heat: indexHeatCritical},
			{Name: "blk.0.attn_q.weight", Shard: 0, File: f0, Start: 102_000, Length: 10_000, Layer: 0, Expert: -1, Class: tensorClassAttention, Heat: indexHeatHot},
			{Name: "blk.0.ffn_gate_inp.weight", Shard: 0, File: f0, Start: 112_100, Length: 1_000, Layer: 0, Expert: -1, Class: tensorClassRouter, Heat: indexHeatCritical},
			{Name: "blk.0.ffn_gate_exps.weight", Shard: 0, File: f0, Start: 200_000, Length: 10_000, Layer: 0, Expert: -1, Class: tensorClassExpertRoute, Heat: indexHeatCold, Part: "gate"},
			{Name: "blk.0.ffn_gate_exps.weight", Shard: 0, Start: 200_000, Length: 5_000, Layer: 0, Expert: 0, Class: tensorClassExpertRoute, Heat: indexHeatCold, Part: "gate"},
			{Name: "blk.0.ffn_gate_exps.weight", Shard: 0, Start: 205_000, Length: 5_000, Layer: 0, Expert: 1, Class: tensorClassExpertRoute, Heat: indexHeatCold, Part: "gate"},
			{Name: "blk.1.attn_q.weight", Shard: 1, File: f1, Start: 1000, Length: 10_000, Layer: 1, Expert: -1, Class: tensorClassAttention, Heat: indexHeatHot},
			{Name: "blk.1.ffn_gate_exps.weight", Shard: 1, File: f1, Start: 50_000, Length: 5_000, Layer: 1, Expert: -1, Class: tensorClassExpertRoute, Heat: indexHeatCold, Part: "gate"},
			{Name: "blk.1.ffn_gate_exps.weight", Shard: 1, Start: 50_000, Length: 5_000, Layer: 1, Expert: 0, Class: tensorClassExpertRoute, Heat: indexHeatCold, Part: "gate"},
			{Name: "output.weight", Shard: 1, File: f1, Start: 100_000, Length: 80_000, Layer: -1, Expert: -1, Class: tensorClassLMHead, Heat: indexHeatCritical},
		},
	}
}

func TestParseIndexArgs(t *testing.T) {
	model, opts, err := parseIndexArgs([]string{"--json", "qwen4:35b-a3b", "--layer=3", "--class", "HOT", "--refresh"})
	if err != nil {
		t.Fatal(err)
	}
	if model != "qwen4:35b-a3b" || !opts.jsonOut || !opts.refresh || !opts.hasLayer || opts.layer != 3 || opts.heat != indexHeatHot {
		t.Fatalf("model=%q opts=%+v", model, opts)
	}
	if opts.coalesceGap != defaultIndexCoalesceGap || opts.plan {
		t.Fatalf("default gap/plan: %+v", opts)
	}

	// --coalesce-gap implies --plan and parses sizes like prewarm.
	_, opts, err = parseIndexArgs([]string{"m", "--coalesce-gap", "1MiB"})
	if err != nil || !opts.plan || opts.coalesceGap != 1<<20 {
		t.Fatalf("gap: opts=%+v err=%v", opts, err)
	}
	_, opts, err = parseIndexArgs([]string{"m", "--expert", "3:17", "--plan"})
	if err != nil || !opts.hasExpert || opts.expertLayer != 3 || opts.expert != 17 || !opts.plan {
		t.Fatalf("expert: opts=%+v err=%v", opts, err)
	}

	for _, bad := range [][]string{
		{},                                       // no model
		{"a", "b"},                               // extra positional
		{"m", "--nope"},                          // unknown flag
		{"m", "--layer"},                         // missing value
		{"m", "--layer", "-1"},                   // negative layer
		{"m", "--layer", "x"},                    // non-numeric layer
		{"m", "--expert", "3"},                   // expert without :E
		{"m", "--expert", "3:-1"},                // negative expert
		{"m", "--class", "warm"},                 // unknown heat class
		{"m", "--class", "attention"},            // tensor class is not a heat class
		{"m", "--coalesce-gap", "lots"},          // bad size
		{"m", "--json=true"},                     // value on a boolean flag
		{"m", "--layer", "1", "--expert", "2:0"}, // conflicting layer
		{"m", "--plan", "--class", "cold"},       // plan is critical+hot only
	} {
		if _, _, err := parseIndexArgs(bad); err == nil {
			t.Errorf("parseIndexArgs(%v): want error, got nil", bad)
		}
	}
}

func TestSummarizeIndex(t *testing.T) {
	sum := summarizeIndex(fakeIndex())
	if sum.Shards != 2 || sum.Tensors != 7 || sum.Entries != 10 || sum.ExpertEntries != 3 {
		t.Fatalf("shards/tensors/entries/expert: %+v", sum)
	}
	if sum.HeaderBytes != 3000 || sum.TotalBytes != 1_000_000 || sum.TensorBytes != 216_000 {
		t.Fatalf("header/total/tensor bytes: %+v", sum)
	}
	// Bytes are tensor-level only: cold is 15k (two stacked tensors),
	// not 15k + 15k of expert slices double-counted.
	wantHeat := []indexGroupStat{
		{Name: "critical", Entries: 3, Tensors: 3, Bytes: 181_000},
		{Name: "hot", Entries: 2, Tensors: 2, Bytes: 20_000},
		{Name: "cold", Entries: 5, Tensors: 2, Bytes: 15_000},
	}
	if len(sum.ByHeat) != len(wantHeat) {
		t.Fatalf("byHeat=%+v", sum.ByHeat)
	}
	for i, w := range wantHeat {
		if sum.ByHeat[i] != w {
			t.Errorf("byHeat[%d]=%+v want %+v", i, sum.ByHeat[i], w)
		}
	}
	if len(sum.ByClass) != 5 || sum.ByClass[0].Name != tensorClassEmbed ||
		sum.ByClass[1].Name != tensorClassLMHead || sum.ByClass[3].Name != tensorClassExpertRoute ||
		sum.ByClass[3].Entries != 5 || sum.ByClass[3].Bytes != 15_000 {
		t.Fatalf("byClass=%+v", sum.ByClass)
	}
	// Layer 0 (21k tensor bytes) ahead of layer 1 (15k); the
	// embedding and LM head (layer -1) are not layers.
	if len(sum.TopLayers) != 2 || sum.TopLayers[0].Layer != 0 || sum.TopLayers[0].Bytes != 21_000 ||
		sum.TopLayers[0].UsefulBytes != 11_000 || sum.TopLayers[0].Entries != 5 ||
		sum.TopLayers[1].Layer != 1 || sum.TopLayers[1].UsefulBytes != 10_000 {
		t.Fatalf("topLayers=%+v", sum.TopLayers)
	}

	// An unprobed shard size makes the total unknown, not partial.
	idx := fakeIndex()
	idx.Shards[1].ContentLength = 0
	if sum := summarizeIndex(idx); sum.TotalBytes != 0 {
		t.Fatalf("unknown shard size: total=%d, want 0 (unknown)", sum.TotalBytes)
	}
}

func TestFilterIndexEntries(t *testing.T) {
	idx := fakeIndex()
	cases := []struct {
		opts indexOptions
		want int
	}{
		{indexOptions{}, 10},
		{indexOptions{hasLayer: true, layer: 0}, 5},
		{indexOptions{hasExpert: true, expertLayer: 0, expert: 1}, 1},
		{indexOptions{heat: indexHeatCold}, 5},
		{indexOptions{hasLayer: true, layer: 1, heat: indexHeatCold}, 2},
		{indexOptions{hasLayer: true, layer: 9}, 0},
		// Expert slices are cold: narrowing to hot empties the set.
		{indexOptions{hasExpert: true, expertLayer: 0, expert: 0, heat: indexHeatHot}, 0},
	}
	for _, c := range cases {
		if got := filterIndexEntries(idx.Entries, c.opts); len(got) != c.want {
			t.Errorf("filter %+v: %d entries, want %d", c.opts, len(got), c.want)
		}
	}
	// Cold union bytes: whole stacked tensors, slices not double-counted.
	cold := filterIndexEntries(idx.Entries, indexOptions{heat: indexHeatCold})
	if got := unionEntryBytes(cold); got != 15_000 {
		t.Errorf("cold union bytes=%d, want 15000", got)
	}
}

func TestPlanIndexFetchCoalescesUsefulOnly(t *testing.T) {
	idx := fakeIndex()
	// Default 64KiB gap: shard 0 embedding+attention+router merge
	// into one range (gaps 0 and 100); shard 1 attention and LM head
	// are 89k apart, so they stay separate. Cold experts never appear.
	plan := planIndexFetch(idx, indexOptions{plan: true, coalesceGap: defaultIndexCoalesceGap})
	if plan.UsefulEntries != 5 || plan.RequestsBefore != 5 || plan.RequestsAfter != 3 || plan.RequestsSaved != 2 {
		t.Fatalf("requests: %+v", plan)
	}
	if plan.UsefulBytes != 201_000 || plan.WasteBytes != 100 || plan.FetchBytes != 201_100 {
		t.Fatalf("bytes: useful=%d fetch=%d waste=%d", plan.UsefulBytes, plan.FetchBytes, plan.WasteBytes)
	}
	if plan.FullShardBytes != 1_000_000 || plan.BytesSavedVsFull != 798_900 {
		t.Fatalf("saved vs full: %+v", plan)
	}
	r0 := plan.Ranges[0]
	if r0.Shard != 0 || r0.Start != 2000 || r0.End != 113_100 || r0.Entries != 3 ||
		len(r0.Heats) != 2 || r0.Heats[0] != indexHeatCritical || r0.Heats[1] != indexHeatHot ||
		len(r0.Classes) != 3 {
		t.Fatalf("range0=%+v", r0)
	}
	for _, r := range plan.Ranges {
		for _, h := range r.Heats {
			if h == indexHeatCold {
				t.Fatalf("cold leaked into plan: %+v", r)
			}
		}
	}

	// Gap 0: only truly adjacent entries merge (embedding+attention).
	plan = planIndexFetch(idx, indexOptions{plan: true, coalesceGap: 0})
	if plan.RequestsAfter != 4 || plan.WasteBytes != 0 {
		t.Fatalf("gap0: %+v", plan)
	}

	// --class critical narrows the plan; a layer filter narrows more.
	plan = planIndexFetch(idx, indexOptions{plan: true, coalesceGap: defaultIndexCoalesceGap, heat: indexHeatCritical})
	if plan.UsefulEntries != 3 || len(plan.Heats) != 1 || plan.Heats[0] != indexHeatCritical {
		t.Fatalf("critical-only: %+v", plan)
	}
	plan = planIndexFetch(idx, indexOptions{plan: true, coalesceGap: defaultIndexCoalesceGap, hasLayer: true, layer: 1})
	if plan.UsefulEntries != 1 || plan.RequestsAfter != 1 || plan.Ranges[0].Shard != 1 {
		t.Fatalf("layer1: %+v", plan)
	}

	// Unknown shard size: saved-vs-full is unknown (0), not invented.
	idx.Shards[0].ContentLength = 0
	plan = planIndexFetch(idx, indexOptions{plan: true, coalesceGap: defaultIndexCoalesceGap})
	if plan.FullShardBytes != 0 || plan.BytesSavedVsFull != 0 {
		t.Fatalf("unknown full size: %+v", plan)
	}
}

func TestPlanIndexFetchOverlapCountsUnionOnce(t *testing.T) {
	// A hot whole tensor plus a hot sub-entry inside it (defensive:
	// the core only expands cold routed tensors today) must count
	// its bytes once; a cold slice inside it stays out of the plan.
	idx := &modelIndex{
		Shards: []indexShard{{File: "m.gguf", ContentLength: 10_000}},
		Entries: []indexEntry{
			{Name: "blk.0.ffn_gate_exps.weight", Shard: 0, File: "m.gguf", Start: 1000, Length: 4000, Layer: 0, Expert: -1, Class: tensorClassExpertRoute, Heat: indexHeatHot},
			{Name: "blk.0.ffn_gate_exps.weight", Shard: 0, Start: 1000, Length: 1000, Layer: 0, Expert: 0, Class: tensorClassExpertRoute, Heat: indexHeatHot},
			{Name: "blk.0.ffn_gate_exps.weight", Shard: 0, Start: 3000, Length: 1000, Layer: 0, Expert: 1, Class: tensorClassExpertRoute, Heat: indexHeatCold},
			{Name: "blk.0.mystery.weight", Shard: 0, File: "m.gguf", Start: 6000, Length: 0, Layer: 0, Expert: -1, Class: tensorClassOther, Heat: indexHeatHot},
		},
	}
	plan := planIndexFetch(idx, indexOptions{plan: true, coalesceGap: 0})
	if len(plan.Ranges) != 1 || plan.UsefulBytes != 4000 || plan.WasteBytes != 0 || plan.Ranges[0].Entries != 2 {
		t.Fatalf("overlap plan=%+v", plan)
	}
	if sum := summarizeIndex(idx); sum.UnknownLengths != 1 {
		t.Fatalf("unknown lengths=%d, want 1", sum.UnknownLengths)
	}
}

func TestBuildIndexReportJSONAndHuman(t *testing.T) {
	idx := fakeIndex()
	meta := indexMeta{Model: "fake:1b", Spec: "owner/repo:file.gguf", Path: "/tmp/fake.index.json", Bytes: 1234, Built: true}

	rep := buildIndexReport(idx, meta, indexOptions{plan: true, coalesceGap: defaultIndexCoalesceGap})
	if rep.Source != "built" || rep.IndexBytes != 1234 || len(rep.Entries) != 10 || rep.Plan == nil || rep.Filter != nil {
		t.Fatalf("full report: %+v", rep)
	}
	b, err := json.Marshal(rep)
	if err != nil {
		t.Fatal(err)
	}
	var round map[string]any
	if err := json.Unmarshal(b, &round); err != nil {
		t.Fatal(err)
	}
	if round["source"] != "built" || round["index_path"] != "/tmp/fake.index.json" {
		t.Fatalf("json meta: %v", round)
	}

	// Filtered JSON carries only the subset plus the filter echo;
	// expert sub-entries resolve their shard file.
	rep = buildIndexReport(idx, meta, indexOptions{hasExpert: true, expertLayer: 0, expert: 1})
	if rep.Filter == nil || rep.Filter.Expert != "0:1" || len(rep.Entries) != 1 ||
		rep.Entries[0].Expert != 1 || rep.Entries[0].File != "model-00001-of-00002.gguf" ||
		rep.Filter.Bytes != 5000 {
		t.Fatalf("filtered report: %+v", rep)
	}

	var buf bytes.Buffer
	renderIndexHuman(&buf, buildIndexReport(idx, meta, indexOptions{plan: true, coalesceGap: defaultIndexCoalesceGap}), indexOptions{plan: true})
	out := buf.String()
	for _, want := range []string{
		"model=fake:1b architecture=fake shards=2 tensors=7 entries=10 (expert slices=3)",
		"index=/tmp/fake.index.json",
		"source=built",
		"critical entries=3",
		"cold     entries=5",
		"expert_routed",
		"layer 0",
		"plan requests 5 -> 3 (saved 2)",
		"range shard=0",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("human output missing %q:\n%s", want, out)
		}
	}

	// Loaded (not built) and filtered human output lists the entries.
	meta.Built = false
	buf.Reset()
	opts := indexOptions{heat: indexHeatCold}
	renderIndexHuman(&buf, buildIndexReport(idx, meta, opts), opts)
	out = buf.String()
	if !strings.Contains(out, "source=loaded") || !strings.Contains(out, "filter class=cold entries=5") ||
		!strings.Contains(out, "blk.0.ffn_gate_exps.weight") {
		t.Errorf("filtered human output:\n%s", out)
	}
}

func TestRunIndexCommandHelpAndBadArgs(t *testing.T) {
	var buf bytes.Buffer
	if err := runIndexCommand([]string{"--help"}, &buf); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), "lightllama index <model") || !strings.Contains(buf.String(), "--coalesce-gap") {
		t.Fatalf("help:\n%s", buf.String())
	}
	if err := runIndexCommand(nil, &buf); err == nil {
		t.Fatal("no args: want usage error")
	}
	if err := runIndexCommand([]string{"no-such-model-xyz"}, &buf); err == nil ||
		!strings.Contains(err.Error(), "not found") {
		t.Fatalf("unknown model: err=%v", err)
	}
}
