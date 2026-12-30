package main

// Index wiring tests: attach/load/build/rebuild, index-coordinate
// fetch, online ML predictor (layer/token/topic/conversation), EV
// download gate, RAM/SSD retention, persistent learning + metrics,
// pull integration and offline fallback. All offline: synthetic
// shard sets and local fake GGUF files only.

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestIndexWiringAttachBuildLoadRebuild(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	set := modelIndexFixtureSet(t)
	w := attachModelIndex(set)
	if w == nil || !w.built || set.index != w {
		t.Fatalf("first attach: %+v", w)
	}
	if _, err := os.Stat(modelIndexPath(set.Model)); err != nil {
		t.Fatalf("index not persisted: %v", err)
	}
	// Second attach (fresh set, same identity): loaded, not rebuilt.
	set2 := modelIndexFixtureSet(t)
	w2 := attachModelIndex(set2)
	if w2 == nil || w2.built || !strings.Contains(w2.note, "loaded") {
		t.Fatalf("second attach: built=%v note=%q", w2.built, w2.note)
	}
	// Corrupt saved index: rebuilt from headers, never an error.
	if err := os.WriteFile(modelIndexPath(set.Model), []byte("{junk"), 0o600); err != nil {
		t.Fatal(err)
	}
	set3 := modelIndexFixtureSet(t)
	w3 := attachModelIndex(set3)
	if w3 == nil || !w3.built || !strings.Contains(w3.note, "rebuilt") {
		t.Fatalf("corrupt attach: %+v", w3)
	}
	if _, err := loadModelIndex(set.Model); err != nil {
		t.Fatalf("rebuilt index not loadable: %v", err)
	}
	// Geometry-stale index (valid identity, wrong tensor start):
	// validation rejects it and rebuilds with correct ranges.
	stale := buildModelIndex(modelIndexFixtureSet(t), nil)
	for i := range stale.Entries {
		if stale.Entries[i].Name == "token_embd.weight" {
			stale.Entries[i].Start += 4096
		}
	}
	if err := saveModelIndexAt(modelIndexPath(set.Model), stale); err != nil {
		t.Fatal(err)
	}
	set4 := modelIndexFixtureSet(t)
	w4 := attachModelIndex(set4)
	if w4 == nil || !w4.built {
		t.Fatalf("stale attach: %+v", w4)
	}
	if e, _, ok := set4.indexTensorEntry("token_embd.weight"); !ok || e.Start != 100000 {
		t.Fatalf("rebuilt embed entry: %+v ok=%v", e, ok)
	}
}

func TestIndexWiringDisabledFallback(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	t.Setenv("LIGHTLLAMA_INDEX", "0")
	set := modelIndexFixtureSet(t)
	if w := attachModelIndex(set); w != nil || set.index != nil {
		t.Fatalf("disabled attach returned %+v", w)
	}
	if _, err := os.Stat(modelIndexPath(set.Model)); !os.IsNotExist(err) {
		t.Fatalf("disabled wiring wrote an index: %v", err)
	}
	var nilWiring *indexWiring
	if !strings.Contains(nilWiring.summary(), "disabled") {
		t.Fatalf("summary=%q", nilWiring.summary())
	}
	// Fetch still resolves via header geometry (range helper only;
	// no network: index path must report unhandled).
	if _, _, handled, _ := set.indexFetchTensorRaw("token_embd.weight"); handled {
		t.Fatal("disabled index handled a fetch")
	}
}

func TestIndexWiringFetchUsesIndexCoordinates(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	set := modelIndexFixtureSet(t)
	// Local shard files with distinct fills at index ranges:
	// embed [100000,+144000)='E', gate expert2 slice='G'.
	shard0 := bytes.Repeat([]byte{'x'}, 2_100_000)
	copy(shard0, "GGUF")
	for i := 100000; i < 100000+144000; i++ {
		shard0[i] = 'E'
	}
	gateStart := 317728 + 2*139264
	for i := gateStart; i < gateStart+139264; i++ {
		shard0[i] = 'G'
	}
	shard1 := bytes.Repeat([]byte{'y'}, 700_000)
	copy(shard1, "GGUF")
	for i, data := range [][]byte{shard0, shard1} {
		path := filepath.Join(homeDir, "models", set.Files[i])
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if w := attachModelIndex(set); w == nil {
		t.Fatal("attach failed")
	}
	// Corrupt every header coordinate after attach: fetches must
	// still land on index ranges, proving the index is principal.
	for i := range set.Shards {
		set.Shards[i].DataStart += 5000
	}
	for name, st := range set.byName {
		st.Tensor.Offset += 5000
		st.DataStart += 5000
		set.byName[name] = st
	}
	data, hit, err := set.fetchTensorRaw("token_embd.weight")
	if err != nil || !hit || len(data) != 144000 || data[0] != 'E' || data[len(data)-1] != 'E' {
		t.Fatalf("tensor fetch: len=%d hit=%v err=%v first=%q", len(data), hit, err, data[:1])
	}
	slice, hit, err := set.fetchExpertSlice("blk.0.ffn_gate_exps.weight", 2)
	if err != nil || !hit || len(slice) != 139264 || slice[0] != 'G' || slice[len(slice)-1] != 'G' {
		t.Fatalf("expert fetch: len=%d hit=%v err=%v", len(slice), hit, err)
	}
	rawRows, typ, ok := set.tensorRawRowFetcher("token_embd.weight", 256)
	if !ok {
		t.Fatal("raw row fetcher unavailable")
	}
	row, err := rawRows(3, 1)
	if err != nil || len(row) != 144 || row[0] != 'E' || typ != 12 {
		t.Fatalf("row fetch: len=%d typ=%d err=%v", len(row), typ, err)
	}
}

func TestIndexWiringMLLearnsPredictsPersists(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	set := modelIndexFixtureSet(t)
	w := attachModelIndex(set)
	if w == nil {
		t.Fatal("attach failed")
	}
	w.beginGeneration([]ChatMessage{
		{Role: "system", Content: "Eres un asistente de código"},
		{Role: "user", Content: "Escribe una función en Python"},
	})
	if w.topic != "codigo" || w.conv == "" {
		t.Fatalf("context topic=%q conv=%q", w.topic, w.conv)
	}
	// 60 tokens: layer0 always expert1, layer1 always expert2.
	for token := 0; token < 60; token++ {
		set.recordIndexChoices(0, []ExpertChoice{{Expert: 1}})
		set.recordIndexChoices(1, []ExpertChoice{{Expert: 2}})
	}
	if w.ml.Records != 120 {
		t.Fatalf("ml records=%d want 120", w.ml.Records)
	}
	preds := set.predictNextExperts(0, []ExpertChoice{{Expert: 1}}, 3, nil)
	if len(preds) == 0 || preds[0].Expert != 2 || preds[0].Prob < 0.5 {
		t.Fatalf("prediction after learning: %+v", preds)
	}
	// Score the pending prediction with the actual routing.
	set.recordIndexChoices(1, []ExpertChoice{{Expert: 2}})
	m := w.ml.Metrics
	if m.Predictions == 0 || m.Hits == 0 || m.Precision() <= 0 || m.SavedBytesEst <= 0 {
		t.Fatalf("metrics after scored prediction: %+v", m)
	}
	if !strings.Contains(w.metricsString(), "index_ml") {
		t.Fatalf("metricsString=%q", w.metricsString())
	}
	w.flush()
	// Learning persists: fresh set attaches loaded index + ML state
	// and still predicts expert2 first for the same context.
	set2 := modelIndexFixtureSet(t)
	w2 := attachModelIndex(set2)
	if w2 == nil || w2.built || w2.ml.Records < 120 {
		t.Fatalf("reattach: built=%v ml_records=%d", w2.built, w2.ml.Records)
	}
	w2.beginGeneration([]ChatMessage{
		{Role: "system", Content: "Eres un asistente de código"},
		{Role: "user", Content: "Escribe una función en Python"},
	})
	preds2 := set2.predictNextExperts(0, []ExpertChoice{{Expert: 1}}, 3, nil)
	if len(preds2) == 0 || preds2[0].Expert != 2 {
		t.Fatalf("persisted prediction: %+v", preds2)
	}
	// Usage stats + index learned layer persisted too.
	if w2.stats == nil || w2.stats.count(1, 2) < 60 {
		t.Fatalf("usage stats not persisted: %+v", w2.stats)
	}
	if top := w2.idx.topExpertCandidates(0, 1); len(top) != 1 || top[0].UseCount < 60 {
		t.Fatalf("index learned layer: %+v", top)
	}
}

func TestIndexWiringColdSuppressionAndGlobalFallback(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	set := modelIndexFixtureSet(t)
	if attachModelIndex(set) == nil {
		t.Fatal("attach failed")
	}
	// No evidence anywhere: no speculative prediction.
	if preds := set.predictNextExperts(0, []ExpertChoice{{Expert: 1}}, 3, nil); preds != nil {
		t.Fatalf("cold prediction=%+v want nil", preds)
	}
	// Global-only evidence: order returned unchanged.
	preds := set.predictNextExperts(0, []ExpertChoice{{Expert: 1}}, 3, []int{3, 1})
	if len(preds) != 2 || preds[0].Expert != 3 || preds[1].Expert != 1 {
		t.Fatalf("global fallback prediction=%+v", preds)
	}
}

func TestIndexWiringEVGate(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	set := modelIndexFixtureSet(t)
	w := attachModelIndex(set)
	if w == nil {
		t.Fatal("attach failed")
	}
	// Layer0 expert slice bytes = 3*139264, nothing cached/local.
	// Prob 0.01: EV<0 at default bandwidth/stall -> rejected.
	rejected := set.evFilterExperts(0, []predictedExpert{{Expert: 1, Prob: 0.01}}, 1)
	if len(rejected) != 0 {
		t.Fatalf("EV accepted improbable expert: %v", rejected)
	}
	// Prob 0.9: EV>0 -> accepted, bytes accounted.
	accepted := set.evFilterExperts(0, []predictedExpert{{Expert: 1, Prob: 0.9}}, 1)
	if len(accepted) != 1 || accepted[0] != 1 {
		t.Fatalf("EV rejected probable expert: %v", accepted)
	}
	if w.ml.Metrics.EVAccepted != 1 || w.ml.Metrics.EVRejected != 1 ||
		w.ml.Metrics.PrefetchBytes != 3*139264 {
		t.Fatalf("EV metrics: %+v", w.ml.Metrics)
	}
}

func TestIndexWiringRetention(t *testing.T) {
	c := newExpertFetchCache(fetchCacheConfig{
		Dir: t.TempDir(), BudgetBytes: 1 << 20, MemBudgetBytes: 1 << 20,
		TouchInterval: -1,
		FetchRange: func(_ string, _, length int64) ([]byte, error) {
			return make([]byte, length), nil
		},
	})
	// Prefetched-unused slice, improbable reuse: evicted from SSD.
	if ok, err := c.Prefetch("cold", 100, func() ([]byte, error) { return make([]byte, 100), nil }); !ok || err != nil {
		t.Fatalf("prefetch cold: ok=%v err=%v", ok, err)
	}
	if action, bytesEvicted := c.applyRetention("cold", 100, 0.01); action != retentionEvicted || bytesEvicted < 100 {
		t.Fatalf("cold retention: action=%q bytes=%d", action, bytesEvicted)
	}
	if c.Has("cold", 100, false) {
		t.Fatal("evicted slice still cached")
	}
	// Demanded slice, improbable reuse: RAM copy may be evicted and
	// the SSD entry demoted, but demanded SSD data is never deleted
	// on a prediction.
	if _, _, err := c.Get("hot", 100, func() ([]byte, error) { return make([]byte, 100), nil }); err != nil {
		t.Fatal(err)
	}
	if action, _ := c.applyRetention("hot", 100, 0.01); action != retentionEvicted && action != retentionDemoted {
		t.Fatalf("demanded retention action=%q want evicted(RAM)/demoted(SSD)", action)
	}
	if !c.Has("hot", 100, false) {
		t.Fatal("demanded SSD slice deleted on prediction")
	}
	// Probable reuse: promoted.
	if action, _ := c.applyRetention("hot", 100, 0.9); action != retentionPromoted {
		t.Fatalf("probable retention action=%q want promoted", action)
	}
	m := c.Metrics()
	if m.RetentionEvicted < 1 || m.RetentionPromoted != 1 ||
		m.RetentionEvicted+m.RetentionDemoted < 2 {
		t.Fatalf("retention metrics: %+v", m)
	}
}

func TestIndexWiringPullBuildsIndex(t *testing.T) {
	cliTestEnv(t)
	spec := "https://huggingface.co/acme/tiny-llama-GGUF/resolve/main/tiny-Q4_K_M.gguf"
	inspect := func(m Model) (*shardSet, error) {
		return catalogTestSet(t, m, nil), nil
	}
	var out bytes.Buffer
	if err := runPullCommand([]string{spec}, &out, inspect); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "index=built") {
		t.Fatalf("pull output missing index line:\n%s", out.String())
	}
	m, err := resolve(spec)
	if err != nil {
		t.Fatal(err)
	}
	idx, err := loadModelIndex(m)
	if err != nil || len(idx.Entries) == 0 {
		t.Fatalf("pull index: entries=%d err=%v", len(idx.Entries), err)
	}
}

// minimalGGUFBytes builds a valid 1-tensor GGUF header + payload.
func minimalGGUFBytes(t *testing.T) []byte {
	t.Helper()
	var buf bytes.Buffer
	write := func(v any) {
		if err := binary.Write(&buf, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	writeString := func(s string) {
		write(uint64(len(s)))
		buf.WriteString(s)
	}
	buf.WriteString("GGUF")
	write(uint32(3)) // version
	write(uint64(1)) // tensors
	write(uint64(1)) // metadata
	writeString("general.architecture")
	write(uint32(8)) // string
	writeString("llama")
	writeString("token_embd.weight")
	write(uint32(2)) // ndims
	write(uint64(64))
	write(uint64(128))
	write(uint32(8)) // Q8_0
	write(uint64(0)) // offset
	for buf.Len()%32 != 0 {
		buf.WriteByte(0)
	}
	buf.Write(make([]byte, 8192))
	return buf.Bytes()
}

func TestIndexWiringFallbackEnsureOffline(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	m := Model{Name: "tiny", Repo: "acme/tiny", File: "tiny.gguf", SizeGB: 0.1, Runnable: true}
	// No local file, no index: ensure must not create anything
	// (and by construction cannot touch the network).
	ensureIndexBestEffort(m)
	if _, err := os.Stat(modelIndexPath(m)); !os.IsNotExist(err) {
		t.Fatalf("offline ensure created index without local file: %v", err)
	}
	// Local file present: index built from local headers only.
	path := filepath.Join(homeDir, "models", "tiny.gguf")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, minimalGGUFBytes(t), 0o644); err != nil {
		t.Fatal(err)
	}
	ensureIndexBestEffort(m)
	idx, err := loadModelIndex(m)
	if err != nil || len(idx.Entries) != 1 || idx.Entries[0].Name != "token_embd.weight" {
		t.Fatalf("fallback-built index: %+v err=%v", idx, err)
	}
	// Idempotent: existing index is reused, not rebuilt.
	before, _ := os.Stat(modelIndexPath(m))
	ensureIndexBestEffort(m)
	after, _ := os.Stat(modelIndexPath(m))
	if !before.ModTime().Equal(after.ModTime()) {
		t.Fatal("ensure rebuilt an existing index")
	}
}

func TestIndexWiringTopicConversationDerivation(t *testing.T) {
	topic, conv := deriveIndexContext([]ChatMessage{
		{Role: "system", Content: "ayuda legal"},
		{Role: "user", Content: "Revisa este contrato y el artículo 5"},
	})
	if topic != "legal" || conv == "" {
		t.Fatalf("topic=%q conv=%q", topic, conv)
	}
	// Same system+first user, later turn: same conversation hash.
	_, conv2 := deriveIndexContext([]ChatMessage{
		{Role: "system", Content: "ayuda legal"},
		{Role: "user", Content: "Revisa este contrato y el artículo 5"},
		{Role: "assistant", Content: "claro"},
		{Role: "user", Content: "y la demanda?"},
	})
	if conv != conv2 {
		t.Fatalf("conversation hash unstable: %q vs %q", conv, conv2)
	}
	if got := indexTokenPhase(0); got != 0 {
		t.Fatalf("phase(0)=%d", got)
	}
	if indexTokenPhase(4) == indexTokenPhase(64) {
		t.Fatal("token phases do not distinguish early/late")
	}
}

// --- Opt-in integration: mlpredictor replaces index ML, deep counts ---

func TestIndexWiringMLPredictorOptInReplacesIndexML(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	t.Setenv("LIGHTLLAMA_ML_PREDICTOR", "1")
	set := modelIndexFixtureSet(t)
	w := attachModelIndex(set)
	if w == nil {
		t.Fatal("attach failed")
	}
	// Lazy: attach/pull must not allocate the opt-in learner.
	if w.mlAlt != nil || !strings.Contains(w.summary(), "ml_route=mlpredictor(opt-in,pending)") {
		t.Fatalf("pre-generation mlAlt=%v summary=%q", w.mlAlt, w.summary())
	}
	msgs := []ChatMessage{
		{Role: "system", Content: "Eres un asistente de código"},
		{Role: "user", Content: "Escribe una función en Python"},
	}
	w.beginGeneration(msgs)
	if w.mlAlt == nil {
		t.Fatalf("mlpredictor not active after beginGeneration: %q", w.mlNote)
	}
	for token := 0; token < 60; token++ {
		set.recordIndexChoices(0, []ExpertChoice{{Expert: 1}})
		set.recordIndexChoices(1, []ExpertChoice{{Expert: 2}})
	}
	// Exactly one ML learner trained: index ML records stay at zero,
	// the mlPredictor observed every routing.
	if w.ml.Records != 0 {
		t.Fatalf("index ML trained alongside mlpredictor: records=%d", w.ml.Records)
	}
	if got := w.mlAlt.layerObservations(1); got != 60 {
		t.Fatalf("mlpredictor layer1 observations=%d want 60", got)
	}
	if got := w.mlAlt.metricsSnapshot().Observations; got != 120 {
		t.Fatalf("mlpredictor observations=%d want 120", got)
	}
	preds := set.predictNextExperts(0, []ExpertChoice{{Expert: 1}}, 3, nil)
	if len(preds) == 0 || preds[0].Expert != 2 || preds[0].Prob < 0.5 {
		t.Fatalf("mlpredictor-route prediction: %+v", preds)
	}
	if !strings.Contains(w.metricsString(), "ml_route=mlpredictor") {
		t.Fatalf("metricsString=%q", w.metricsString())
	}
	w.flush()
	profiles, _ := filepath.Glob(filepath.Join(homeDir, "ml-predictor", "*.json"))
	if len(profiles) != 1 {
		t.Fatalf("mlpredictor profile not persisted: %v", profiles)
	}
	// Reattach: profile reloads, index ML still untrained, same top.
	set2 := modelIndexFixtureSet(t)
	w2 := attachModelIndex(set2)
	if w2 == nil {
		t.Fatal("reattach failed")
	}
	w2.beginGeneration(msgs)
	if w2.mlAlt == nil || w2.mlAlt.layerObservations(1) < 60 || w2.ml.Records != 0 {
		t.Fatalf("reloaded route: mlAlt=%v ml_records=%d", w2.mlAlt != nil, w2.ml.Records)
	}
	preds2 := set2.predictNextExperts(0, []ExpertChoice{{Expert: 1}}, 3, nil)
	if len(preds2) == 0 || preds2[0].Expert != 2 {
		t.Fatalf("persisted mlpredictor prediction: %+v", preds2)
	}
}

func TestIndexWiringMLPredictorCorruptProfileFallsBack(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	t.Setenv("LIGHTLLAMA_ML_PREDICTOR", "1")
	bad := filepath.Join(homeDir, "bad-ml.json")
	if err := os.WriteFile(bad, []byte("{junk"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LIGHTLLAMA_ML_PREDICTOR_PATH", bad)
	set := modelIndexFixtureSet(t)
	w := attachModelIndex(set)
	if w == nil {
		t.Fatal("attach failed")
	}
	w.beginGeneration([]ChatMessage{{Role: "user", Content: "hola"}})
	if w.mlAlt != nil || !strings.Contains(w.mlNote, "rejected") {
		t.Fatalf("corrupt profile: mlAlt=%v note=%q", w.mlAlt, w.mlNote)
	}
	// Fallback learner (index ML) trains as before.
	set.recordIndexChoices(0, []ExpertChoice{{Expert: 1}})
	if w.ml.Records != 1 {
		t.Fatalf("fallback index ML records=%d want 1", w.ml.Records)
	}
}

func TestIndexWiringDeepIndexDefaultCountsEvidencePersists(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	t.Setenv("LIGHTLLAMA_DEEP_INDEX", "1")
	t.Setenv("LIGHTLLAMA_DEEP_INDEX_MB", "16")
	set := modelIndexFixtureSet(t)
	w := attachModelIndex(set)
	if w == nil {
		t.Fatal("attach failed")
	}
	if w.deep != nil || !strings.Contains(w.summary(), "deep=default-on,pending") {
		t.Fatalf("pre-generation deep=%v summary=%q", w.deep, w.summary())
	}
	msgs := []ChatMessage{{Role: "user", Content: "Escribe una función en Python"}}
	w.beginGeneration(msgs)
	if w.deep == nil {
		t.Fatalf("deep index not built: %q", w.deepNote)
	}
	if b := w.deep.Bytes(); b <= 0 || b > 16<<20 {
		t.Fatalf("deep bytes=%d outside (0,16MiB]", b)
	}
	// Cold suppression survives default-on: no counts, no prediction.
	if preds := set.predictNextExperts(0, []ExpertChoice{{Expert: 1}}, 3, nil); preds != nil {
		t.Fatalf("cold deep prediction=%+v want nil", preds)
	}
	for token := 0; token < 40; token++ {
		set.recordIndexChoices(0, []ExpertChoice{{Expert: 1}})
		set.recordIndexChoices(1, []ExpertChoice{{Expert: 2}})
	}
	preds := set.predictNextExperts(0, []ExpertChoice{{Expert: 1}}, 3, nil)
	if len(preds) == 0 || preds[0].Expert != 2 {
		t.Fatalf("deep-route prediction: %+v", preds)
	}
	// Counts only: the Hedge learner was never trained (no second ML).
	if got := w.deep.Metrics().Tokens; got != 0 {
		t.Fatalf("deep Hedge trained via recordObservation: tokens=%d", got)
	}
	for layer, steps := range w.deep.learnSteps {
		if steps != 0 {
			t.Fatalf("deep learnSteps[%d]=%d want 0", layer, steps)
		}
	}
	w.flush()
	if w.deepRoutes != 40 {
		t.Fatalf("deep routes=%d want 40 completed token routes", w.deepRoutes)
	}
	if _, err := os.Stat(deepIndexPathFor(set.Model)); err != nil {
		t.Fatalf("deep state not persisted: %v", err)
	}
	// Dense transition 1 (layer0) -> 2 (layer1) was counted.
	p := w.deep.layerPos[1]
	l1 := w.deep.layers[p]
	if l1.Trans == nil || l1.Trans[1*l1.Experts+2] == 0 {
		t.Fatalf("deep transition 1->2 not counted: experts=%d trans=%v", l1.Experts, l1.Trans)
	}
	// Conversation EMA and persistence were fed by the route:
	// conv state exists for this conversation and the layer-1
	// persistence matrix counted expert 2 -> 2 across tokens.
	if len(w.deep.convs) == 0 {
		t.Fatal("conversation EMA not fed by route")
	}
	if l1.Persist == nil || l1.Persist[2*l1.Experts+2] == 0 {
		t.Fatalf("persistence matrix not fed: persist=%v", l1.Persist)
	}
	// Route profile: unconnected components consume zero bytes.
	if w.deep.tokenFire != nil || len(w.deep.blockTables) != 0 ||
		len(w.deep.rowTables) != 0 || w.deep.planCap != 0 {
		t.Fatal("route profile materialised unconnected components")
	}
	for _, l := range w.deep.layers {
		if l.Coact != nil {
			t.Fatal("route profile materialised coactivation")
		}
	}
	// Second generation: prompt plan priced from deep evidence.
	w.beginGeneration(msgs)
	if w.promptPlanBytes <= 0 || len(w.deepPrompt) == 0 {
		t.Fatalf("prompt plan empty: bytes=%d layers=%v note=%q",
			w.promptPlanBytes, w.deepPrompt, w.deepNote)
	}
	if ms := w.metricsString(); !strings.Contains(ms, "deep_ram_bytes=") ||
		!strings.Contains(ms, "deep_ssd_state_bytes=") ||
		!strings.Contains(ms, "cache_ssd_bytes=") ||
		!strings.Contains(ms, "cache_inflight_bytes=") ||
		!strings.Contains(ms, "route_coverage=") ||
		!strings.Contains(ms, "route_waste_ratio=") {
		t.Fatalf("metricsString missing residency/cost state: %q", ms)
	}
	// Reattach: deep state loads and carries evidence by itself.
	set2 := modelIndexFixtureSet(t)
	w2 := attachModelIndex(set2)
	if w2 == nil {
		t.Fatal("reattach failed")
	}
	w2.beginGeneration(msgs)
	if w2.deep == nil || !strings.Contains(w2.deepNote, "state loaded") {
		t.Fatalf("deep reload: note=%q", w2.deepNote)
	}
	if !w2.deepLayerEvidence(1) {
		t.Fatal("loaded deep index has no layer1 evidence")
	}
	deepPreds := w2.deep.predictExperts(1, deepPredictContext{
		PrevExperts: []int{1}, Topic: w2.topic, TokenID: -1,
	}, 1)
	if len(deepPreds) != 1 || deepPreds[0].Expert != 2 {
		t.Fatalf("loaded deep prediction: %+v", deepPreds)
	}
}

func TestIndexWiringDeepDefaultOnKillSwitches(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	t.Setenv("LIGHTLLAMA_ML_PREDICTOR", "")
	t.Setenv("LIGHTLLAMA_DEEP_INDEX", "") // unset: default ON
	set := modelIndexFixtureSet(t)
	w := attachModelIndex(set)
	if w == nil {
		t.Fatal("attach failed")
	}
	if s := w.summary(); !strings.Contains(s, "deep=default-on,pending") {
		t.Fatalf("pre-generation summary=%q", s)
	}
	w.beginGeneration([]ChatMessage{{Role: "user", Content: "hola"}})
	if w.mlAlt != nil {
		t.Fatalf("mlPredictor active by default: %v", w.mlAlt)
	}
	if w.deep == nil {
		t.Fatalf("deep index not default-on: note=%q", w.deepNote)
	}
	if s := w.summary(); !strings.Contains(s, "ml_route=index") || !strings.Contains(s, "deep=on") {
		t.Fatalf("default summary=%q", s)
	}
	// LIGHTLLAMA_DEEP_INDEX=0 is the kill switch: no deep, route
	// otherwise unchanged.
	t.Setenv("LIGHTLLAMA_DEEP_INDEX", "0")
	set2 := modelIndexFixtureSet(t)
	w2 := attachModelIndex(set2)
	if w2 == nil {
		t.Fatal("attach failed (kill switch)")
	}
	w2.beginGeneration([]ChatMessage{{Role: "user", Content: "hola"}})
	if w2.deep != nil {
		t.Fatalf("kill switch ignored: deep=%v", w2.deep)
	}
	if s := w2.summary(); !strings.Contains(s, "deep=off") ||
		!strings.Contains(s, "kill switch") {
		t.Fatalf("kill-switch summary=%q", s)
	}
	// LIGHTLLAMA_INDEX=0 kills the whole wiring, deep included.
	t.Setenv("LIGHTLLAMA_INDEX", "0")
	t.Setenv("LIGHTLLAMA_ML_PREDICTOR", "1")
	t.Setenv("LIGHTLLAMA_DEEP_INDEX", "1")
	set3 := modelIndexFixtureSet(t)
	if w3 := attachModelIndex(set3); w3 != nil || set3.index != nil {
		t.Fatalf("index kill switch attach returned %+v", w3)
	}
}

func TestIndexWiringBothOptInsSingleRoute(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	t.Setenv("LIGHTLLAMA_ML_PREDICTOR", "1")
	t.Setenv("LIGHTLLAMA_DEEP_INDEX", "1")
	t.Setenv("LIGHTLLAMA_DEEP_INDEX_MB", "16")
	set := modelIndexFixtureSet(t)
	w := attachModelIndex(set)
	if w == nil {
		t.Fatal("attach failed")
	}
	w.beginGeneration([]ChatMessage{{Role: "user", Content: "Escribe una función en Python"}})
	if w.mlAlt == nil || w.deep == nil {
		t.Fatalf("both opt-ins: mlAlt=%v deep=%v notes=%q/%q",
			w.mlAlt != nil, w.deep != nil, w.mlNote, w.deepNote)
	}
	for token := 0; token < 40; token++ {
		set.recordIndexChoices(0, []ExpertChoice{{Expert: 1}})
		set.recordIndexChoices(1, []ExpertChoice{{Expert: 2}})
	}
	// Still exactly one ML learner; deep is counts evidence only.
	if w.ml.Records != 0 || w.mlAlt.layerObservations(1) != 40 {
		t.Fatalf("learners: index_records=%d ml_obs=%d", w.ml.Records, w.mlAlt.layerObservations(1))
	}
	if got := w.deep.Metrics().Tokens; got != 0 {
		t.Fatalf("deep Hedge trained: tokens=%d", got)
	}
	preds := set.predictNextExperts(0, []ExpertChoice{{Expert: 1}}, 3, nil)
	if len(preds) == 0 || preds[0].Expert != 2 || preds[0].Prob < 0.5 {
		t.Fatalf("both-opt-ins prediction: %+v", preds)
	}
	var sum float64
	for _, p := range preds {
		sum += p.Prob
	}
	if sum > 1.01 { // calibrated to topK=1, limit truncates the tail
		t.Fatalf("prediction probs sum=%f want <=~1", sum)
	}
	w.flush()
	if w.deepRoutes != 40 {
		t.Fatalf("deep routes=%d want 40", w.deepRoutes)
	}
	if s := w.metricsString(); !strings.Contains(s, "ml_route=mlpredictor") ||
		!strings.Contains(s, "deep=on") {
		t.Fatalf("metricsString=%q", s)
	}
}

func TestIndexWiringAdaptivePlannerCost(t *testing.T){
 t.Setenv("LIGHTLLAMA_ADAPTIVE_PREDICTION","1")
 var p warmIndexPlanState
 p.fastCost(0,0,1,1,0)
 for i:=1;i<=64;i++ {p.fastCost(int64(i*24),0,1,1,int64(i)*3_000_000)}
 if !p.active || p.refresh!=32 {t.Fatalf("warm expensive predictor did not reduce scoring: %+v",p)}
 if p.fastCost(1536,12,1,1,195_000_000) {t.Fatal("cold burst should restore expensive scoring")}
 if p.active {t.Fatal("cold burst did not disable fast mode")}
}

func TestIndexWiringExpensiveWarmPlannerRecovery(t *testing.T) {
 t.Setenv("LIGHTLLAMA_ADAPTIVE_PREDICTION","1")
 var p warmIndexPlanState
 p.fastCost(0,0,1,1,0)
 for i:=1;i<=64;i++ {p.fastCost(int64(i*24),0,1,1,int64(i)*7_000_000)}
 if !p.active || p.refresh!=64 {t.Fatalf("expensive warm planner did not sample: %+v",p)}
 if p.fastCost(1536,12,1,1,449_000_000) || p.active {t.Fatal("cold demand did not restore full scoring")}
}
