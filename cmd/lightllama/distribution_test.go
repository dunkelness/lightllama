package main

import (
	"bytes"
	"strings"
	"testing"
)

// Huge MoE, GPU present but no native kernels: native executor, expert
// slices on SSD, GPU tier honestly unused.
func TestDistPlanNativeMoENoFakeGPU(t *testing.T) {
	p := buildDistributionPlan(distPlanInput{
		Model: "qwen4:35b-a3b", NativeSupported: true, NativeGPUKernels: false,
		LlamaAvailable: true, LlamaGPU: true,
		TotalBytes: 21 << 30, DeterministicBytes: 5 << 30, RoutedExpertBytes: 15 << 30,
		LMHeadBytes: 1 << 30, KVBytes: 512 << 20, PerExpertBytes: 8 << 20,
		Layers: 40, ExpertLayers: 40, TopK: 8,
		RAMBytes: 16 << 30, VRAMBytes: 8 << 30, SSDCacheBudgetBytes: 32 << 30,
		FallbackBudgetBytes: 8 << 30,
	})
	if p.Executor != distExecutorNative {
		t.Fatalf("executor=%q, want native", p.Executor)
	}
	if p.GPUBytes != 0 {
		t.Fatalf("GPUBytes=%d, want 0 (no native kernels)", p.GPUBytes)
	}
	for _, pl := range p.Placement {
		if pl.Tier == distTierGPU {
			t.Fatalf("GPU placement claimed without kernels: %+v", pl)
		}
		if pl.Component == "routed_experts" && (pl.Tier != distTierSSD || pl.Granularity != "expert_slice") {
			t.Fatalf("routed experts placement %+v, want ssd/expert_slice", pl)
		}
	}
	if !strings.Contains(strings.Join(p.Warnings, " "), "native GPU kernels do not exist") {
		t.Fatalf("missing honest GPU warning: %v", p.Warnings)
	}
	if p.ActiveExpertBytesPerToken != 8<<20*8*40 {
		t.Fatalf("active expert bytes=%d", p.ActiveExpertBytesPerToken)
	}
	if p.ExpertRAMCacheBytes <= 0 {
		t.Fatalf("expert RAM cache not sized from leftover RAM")
	}
}

// Small dense in auto mode stays on the native core (objective: own
// engine for MoE and dense, large and small) — llama.cpp is not the
// default just because the model is small.
func TestDistPlanSmallDenseAutoStaysNative(t *testing.T) {
	p := buildDistributionPlan(distPlanInput{
		Model: "small-dense", NativeSupported: true,
		LlamaAvailable: true, LlamaGPU: true,
		TotalBytes: 500 << 20, DeterministicBytes: 500 << 20, KVBytes: 64 << 20,
		Layers: 24, RAMBytes: 16 << 30, VRAMBytes: 8 << 30,
		SSDCacheBudgetBytes: 32 << 30, FallbackBudgetBytes: 8 << 30,
	})
	if p.Executor != distExecutorNative {
		t.Fatalf("executor=%q, want native core for small dense in auto mode", p.Executor)
	}
}

// Explicit llama.cpp complement + verified GPU: hybrid GPU layers +
// SSD mmap, layer granularity, never per-expert.
func TestDistPlanLlamaHybridGPUSSD(t *testing.T) {
	p := buildDistributionPlan(distPlanInput{
		Model: "small-dense", Prefer: "llama", NativeSupported: true,
		LlamaAvailable: true, LlamaGPU: true,
		TotalBytes: 4 << 30, DeterministicBytes: 4 << 30, KVBytes: 256 << 20,
		Layers: 32, RAMBytes: 16 << 30, VRAMBytes: 2 << 30,
		SSDCacheBudgetBytes: 32 << 30, DiskFreeBytes: 100 << 30,
		FallbackBudgetBytes: 8 << 30,
	})
	if p.Executor != distExecutorLlama {
		t.Fatalf("executor=%q, want llama.cpp hybrid", p.Executor)
	}
	// 4 GiB/32 layers = 128 MiB/layer; usable VRAM 1.8 GiB -> 14 layers.
	if p.GPULayers != 14 || p.GPUBytes != 14*(128<<20) {
		t.Fatalf("gpu layers=%d bytes=%d, want 14/%d", p.GPULayers, p.GPUBytes, 14*(128<<20))
	}
	if p.SSDBytes != 4<<30 {
		t.Fatalf("SSD bytes=%d, want whole model materialized", p.SSDBytes)
	}
	for _, pl := range p.Placement {
		if pl.Granularity == "expert_slice" {
			t.Fatalf("per-expert placement promised through llama.cpp: %+v", pl)
		}
	}
}

// GPU detected but llama.cpp GPU support unverified: CPU+SSD plan.
func TestDistPlanLlamaUnverifiedGPUNotClaimed(t *testing.T) {
	p := buildDistributionPlan(distPlanInput{
		NativeSupported: false, LlamaAvailable: true, LlamaGPU: false,
		TotalBytes: 2 << 30, Layers: 16, VRAMBytes: 8 << 30,
		FallbackBudgetBytes: 8 << 30,
	})
	if p.GPULayers != 0 || p.GPUBytes != 0 {
		t.Fatalf("GPU claimed without verified support: %+v", p)
	}
	if !strings.Contains(strings.Join(p.Warnings, " "), "not verified") {
		t.Fatalf("missing unverified-GPU warning: %v", p.Warnings)
	}
}

func TestDistPlanBlocked(t *testing.T) {
	p := buildDistributionPlan(distPlanInput{
		NativeSupported: false, LlamaAvailable: true,
		TotalBytes: 20 << 30, FallbackBudgetBytes: 8 << 30,
	})
	if p.Executor != distExecutorNone {
		t.Fatalf("executor=%q, want none", p.Executor)
	}
}

func TestDistCachePolicyMeasured(t *testing.T) {
	// Insufficient sample: no adaptation.
	pol := distMeasuredCachePolicy(distCacheMeasurements{
		DemandHits: 10, DemandMisses: 5, CurrentPrefetchConcurrent: 3,
		CurrentSSDBudgetBytes: 32 << 30,
	})
	if pol.SampleSufficient || pol.PrefetchConcurrent != 3 || !pol.PrefetchEnabled {
		t.Fatalf("adapted on noise: %+v", pol)
	}

	// Wasteful prefetch: disabled.
	pol = distMeasuredCachePolicy(distCacheMeasurements{
		DemandHits: 600, DemandMisses: 400,
		PrefetchUsedBytes: 10 << 20, PrefetchWastedBytes: 90 << 20,
		CurrentSSDBudgetBytes: 32 << 30,
	})
	if pol.PrefetchEnabled || pol.PrefetchConcurrent != 0 {
		t.Fatalf("wasteful prefetch not disabled: %+v", pol)
	}
	if ok, _ := distPrefetchAdmit(pol, 0.99, 1<<20, 1<<30, 0); ok {
		t.Fatal("admitted while prefetch disabled")
	}

	// Precise prefetch: more concurrency, RAM tier earned.
	pol = distMeasuredCachePolicy(distCacheMeasurements{
		DemandHits: 900, DemandMisses: 100,
		PrefetchUsedBytes: 90 << 20, PrefetchWastedBytes: 10 << 20,
		CurrentPrefetchConcurrent: 4, CurrentSSDBudgetBytes: 32 << 30,
		ActiveExpertBytesPerToken: 64 << 20, RAMBudgetBytes: 1 << 30,
	})
	if pol.PrefetchConcurrent != 6 || pol.AdmissionMinProb != 0.2 {
		t.Fatalf("precise prefetch not rewarded: %+v", pol)
	}
	if pol.ExpertRAMCacheBytes != 128<<20 {
		t.Fatalf("RAM tier=%d, want 2 tokens of active experts", pol.ExpertRAMCacheBytes)
	}
	if ok, why := distPrefetchAdmit(pol, 0.1, 1<<20, 1<<30, 0); ok || why == "" {
		t.Fatalf("low-probability prefetch admitted: %v %q", ok, why)
	}
	if ok, _ := distPrefetchAdmit(pol, 0.9, 2<<30, 1<<30, 0); ok {
		t.Fatal("prefetch admitted by evicting demanded data")
	}
	if ok, _ := distPrefetchAdmit(pol, 0.9, 2<<30, 1<<30, 1<<30); !ok {
		t.Fatal("prefetch refused though it only displaces unused prefetches")
	}

	// Low hit rate + evictions + free disk: SSD budget grows, bounded.
	pol = distMeasuredCachePolicy(distCacheMeasurements{
		DemandHits: 200, DemandMisses: 800, Evictions: 50,
		CurrentSSDBudgetBytes: 8 << 30, DiskFreeBytes: 100 << 30,
	})
	if pol.SSDBudgetBytes != 12<<30 {
		t.Fatalf("SSD budget=%d, want 12 GiB", pol.SSDBudgetBytes)
	}
}

func TestDistCacheVictim(t *testing.T) {
	entries := []distCacheEntryStat{
		{Key: "hot", Bytes: 1 << 20, Hits: 100, AgeSeconds: 60, RefetchCostMs: 500},
		{Key: "cold-prefetch", Bytes: 64 << 20, Hits: 0, AgeSeconds: 7200, PrefetchedUnused: true, RefetchCostMs: 500},
		{Key: "pinned", Bytes: 64 << 20, Hits: 0, AgeSeconds: 99999, Pinned: true},
	}
	key, _, ok := distCacheVictim(entries)
	if !ok || key != "cold-prefetch" {
		t.Fatalf("victim=%q ok=%v, want cold-prefetch", key, ok)
	}
}

// Clustered routing fixture: experts {0,7} and {3,5} co-fire, so
// identity order interleaves clusters; co-activation order must group
// them, cut adjacency cost and read spans, and round-trip byte-exact.
func TestExpertBundleCoactivation(t *testing.T) {
	var blobs []distExpertBlob
	for id := 0; id < 8; id++ {
		blobs = append(blobs, distExpertBlob{
			Ref: distExpertRef{Layer: 0, ID: id},
			Parts: [][]byte{
				bytes.Repeat([]byte{byte(id)}, 100+id),
				bytes.Repeat([]byte{byte(100 + id)}, 50),
				bytes.Repeat([]byte{byte(200 + id)}, 70),
			},
		})
	}
	// Second layer proves layers stay sequential and separate.
	for id := 0; id < 4; id++ {
		blobs = append(blobs, distExpertBlob{
			Ref:   distExpertRef{Layer: 1, ID: id},
			Parts: [][]byte{bytes.Repeat([]byte{byte(50 + id)}, 33)},
		})
	}
	r := func(id int) distExpertRef { return distExpertRef{Layer: 0, ID: id} }
	var trace [][]distExpertRef
	for i := 0; i < 20; i++ {
		trace = append(trace, []distExpertRef{r(0), r(7)}, []distExpertRef{r(3), r(5)})
	}
	data, man, err := packExpertBundle(blobs, trace, 4096)
	if err != nil {
		t.Fatal(err)
	}
	if man.CostAfter >= man.CostBefore {
		t.Fatalf("adjacency cost %v -> %v, want improvement", man.CostBefore, man.CostAfter)
	}
	if man.SpansAfter >= man.SpansBefore {
		t.Fatalf("read spans %d -> %d, want fewer", man.SpansBefore, man.SpansAfter)
	}
	// Co-active pairs adjacent in the order; layer 1 after layer 0.
	pos := map[distExpertRef]int{}
	for i, ref := range man.Order {
		pos[ref] = i
	}
	for _, pair := range [][2]int{{0, 7}, {3, 5}} {
		d := pos[r(pair[0])] - pos[r(pair[1])]
		if d < 0 {
			d = -d
		}
		if d != 1 {
			t.Fatalf("co-active %v distance %d, want adjacent (order %v)", pair, d, man.Order)
		}
	}
	for _, e := range man.Entries {
		if e.Offset%4096 != 0 {
			t.Fatalf("entry %v offset %d not aligned", e.Ref, e.Offset)
		}
	}

	bundle, err := openExpertBundle(data)
	if err != nil {
		t.Fatal(err)
	}
	if len(bundle.Order()) != len(blobs) {
		t.Fatalf("order len %d, want %d", len(bundle.Order()), len(blobs))
	}
	for _, blob := range blobs {
		parts, err := bundle.Expert(blob.Ref)
		if err != nil {
			t.Fatal(err)
		}
		if len(parts) != len(blob.Parts) {
			t.Fatalf("%v parts %d, want %d", blob.Ref, len(parts), len(blob.Parts))
		}
		for i := range parts {
			if !bytes.Equal(parts[i], blob.Parts[i]) {
				t.Fatalf("%v part %d not byte-exact", blob.Ref, i)
			}
		}
	}

	// Corruption is detected, duplicates/empty rejected.
	bad := append([]byte(nil), data...)
	bad[4096] ^= 0xff
	if _, err := openExpertBundle(bad); err == nil {
		t.Fatal("corrupted bundle accepted")
	}
	if _, _, err := packExpertBundle([]distExpertBlob{blobs[0], blobs[0]}, nil, 4096); err == nil {
		t.Fatal("duplicate expert accepted")
	}
	if _, _, err := packExpertBundle([]distExpertBlob{{Ref: r(0)}}, nil, 4096); err == nil {
		t.Fatal("part-less expert accepted")
	}
	// Deterministic: same inputs, same bytes.
	data2, _, err := packExpertBundle(blobs, trace, 4096)
	if err != nil || !bytes.Equal(data, data2) {
		t.Fatalf("packing not deterministic: %v", err)
	}
}
