package main

// Persistent SSD model index: the mapped shape of one model/CDN URL,
// built from GGUF headers only (zero weight bytes) and kept on disk so
// later runs know every tensor/expert/row byte range without re-mapping
// shard headers from the CDN.
//
// Santos' idea, made concrete: RAM is for context and operations, the
// SSD holds the map. One JSON file per model identity under
// home()/index/, keyed by sha256(cacheID+file+revision+url) so two
// revisions (or a pinned revision vs main, or a direct URL) never share
// an index, mirroring the chunk-cache identity rule in catalog.go.
//
// The index is multilevel:
//
//   - one tensor entry per GGUF tensor (Expert=-1), with absolute
//     Start/Length inside its owning shard file, class/layer/heat from
//     classifyAnalyzeTensor, ggml block geometry, and row geometry
//     (Rows/RowBytes) whenever the shape tiles into rows;
//   - one expert sub-entry per (routed expert tensor, expert) for the
//     stacked *_exps layout — gate/up/down slice of one expert — so a
//     router choice resolves to exact CDN Range / SSD chunk coordinates
//     with no arithmetic at decode time. Per-expert-layout tensors
//     (blk.N.ffn_gate.<id>.weight) are already single-expert: their
//     tensor entry carries Expert=<id> and no sub-entries are made.
//   - row-addressable geometry for embed/LM-head (and hash-row PLE
//     engram_kv): RowAddressable + Rows/RowBytes, so token rows and
//     head row-chunks are Start+row*RowBytes ranges, never whole-tensor
//     fetches. Rows are NOT expanded into entries (vocab ~200k rows
//     would explode the file for zero extra information: rows tile
//     uniformly, experts do not need to but are the fetch unit).
//
// Size: expert sub-entries are the bulk. Qwen4-35B-A3B shape
// (40 layers x 256 experts x gate/up/down) = 30,720 sub-entries; with
// the compact JSON keys below and File/URL denormalized only on tensor
// entries (sub-entries resolve them through Shards[Shard]), that is
// roughly 4-6 MB of JSON — trivial on SSD, and still headers-only
// knowledge. A hard cap (maxModelIndexExpertEntries) stops expansion
// for a corrupt/hostile header claiming absurd expert counts; tensor
// entries always remain, and slices stay derivable from their geometry.
//
// Heat is the prefetch/residency hint, from the analyze class:
// critical = touched every token and small or row-streamed (norm,
// router, embed, LM head); hot = deterministic trunk matrices touched
// every token; cold = routed experts (touched only when the router
// picks them) and nextn/MTP blocks (never executed by the trunk).
// Prob/UseCount/LastUsedUnix/Topic/Coactive start empty: they are the
// learned layer over the exact ranges. In a MoE we do know/intuit
// which experts a prompt will fire, so each expert entry carries its
// predicted firing probability, its use history and the experts it
// coactivates with — enough to rank top-N download candidates per
// layer and decide descargar/no before the router even runs.
// recordExpertUse/setExpertProb maintain them; re-saving persists.
//
// This file is the core only: build/save/load/query. Wiring it into
// pull/analyze/decode is deliberately left to the integrator; nothing
// here fetches weights, and loadOrBuildModelIndex touches the network
// only on a cache miss/refresh (header mapping + one bounded ETag
// probe per shard).

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// modelIndexVersion is the on-disk schema version. A file with any
// other version is stale by definition and rebuilt, never migrated
// in place.
const modelIndexVersion = 1

// Heat classes (stable strings; they are JSON values in the index).
const (
	indexHeatCritical = "critical"
	indexHeatHot      = "hot"
	indexHeatCold     = "cold"
)

// maxModelIndexExpertEntries caps expert sub-entry expansion. Real
// models are far below it (Qwen4: 30,720; DeepSeek-V4.1-Flash shape
// ~47k); the cap only bites on a corrupt header, where tensor entries
// alone still describe the model exactly.
const maxModelIndexExpertEntries = 2_000_000

// modelIndex is the persisted map of one model identity. URL is the
// CDN URL of the catalogued file (hfURL); each shard carries its own.
// Revision is normalized ("" -> "main" for Hugging Face models) so the
// same bytes always land on the same index file.
type modelIndex struct {
	Version      int          `json:"v"`
	ModelName    string       `json:"name"`
	Repo         string       `json:"repo"`
	File         string       `json:"file"`
	Revision     string       `json:"rev"`
	URL          string       `json:"url"`
	Architecture string       `json:"arch,omitempty"`
	BuiltUnix    int64        `json:"built"`
	HeaderBytes  int64        `json:"header_bytes"` // sum over shards: what mapping cost
	Shards       []indexShard `json:"shards"`
	Entries      []indexEntry `json:"entries"`
}

// indexShard is one GGUF shard file of the set. ETag/LastModified/
// ContentLength come from a bounded HEAD/Range probe at build time
// (empty/0 when the CDN did not answer); they let a later run detect
// that the bytes behind a mutable revision/URL changed without
// re-mapping headers. ContentLength 0 = unknown.
type indexShard struct {
	File          string `json:"file"`
	URL           string `json:"url"`
	ETag          string `json:"etag,omitempty"`
	LastModified  string `json:"last_modified,omitempty"`
	ContentLength int64  `json:"content_length,omitempty"`
	HeaderBytes   int64  `json:"header_bytes"`
	DataStart     int64  `json:"data_start"`
	TensorCount   int    `json:"tensors"`
}

// indexEntry is one addressable byte range inside one shard file:
// a whole tensor (Expert=-1, or the expert id for per-expert-layout
// tensors) or one expert's slice of a stacked expert tensor
// (Expert>=0, Part=gate|up|down|gate_up|...). Start/Length are
// absolute in the shard file, ready for an HTTP Range or SSD chunk
// key. Length 0 = unknown ggml type (geometry unknown, never fetch).
//
// JSON keys are compact because expert sub-entries number in the tens
// of thousands: n=name sh=shard f=file u=url s=start l=length d=dims
// t=ggml type ly=layer c=class h=heat e=expert p=part ra=row-addressable
// rb=row bytes r=rows be=block elems bb=block bytes uc=use count
// ca=coactive experts cc=coactivation counts (parallel to ca)
// pr=predicted firing probability lu=last used (unix) tp=last topic.
// File/URL are set on tensor entries only;
// sub-entries leave them empty and resolve via Shards[Shard] (the URL
// alone would double the file size at 30k entries).
type indexEntry struct {
	Name           string   `json:"n"`
	Shard          int      `json:"sh"`
	File           string   `json:"f,omitempty"`
	URL            string   `json:"u,omitempty"`
	Start          int64    `json:"s"`
	Length         int64    `json:"l"`
	Dims           []uint64 `json:"d,omitempty"`
	Type           uint32   `json:"t"`
	Layer          int      `json:"ly"`
	Class          string   `json:"c"`
	Heat           string   `json:"h"`
	Expert         int      `json:"e"` // -1 = whole tensor / not an expert slice
	Part           string   `json:"p,omitempty"`
	RowAddressable bool     `json:"ra,omitempty"`
	RowBytes       int64    `json:"rb,omitempty"`
	Rows           int64    `json:"r,omitempty"`
	BlockElems     int      `json:"be,omitempty"`
	BlockBytes     int      `json:"bb,omitempty"`
	UseCount       int64    `json:"uc,omitempty"`
	Coactive       []int    `json:"ca,omitempty"`
	CoCounts       []int    `json:"cc,omitempty"` // parallel to Coactive
	// Learned/predicted layer (expert entries mainly): Prob is the
	// predicted probability this expert fires for the current
	// prompt/topic (router trace or predictor, 0 = unknown),
	// LastUsedUnix/Topic are its firing history. Together with
	// Length (exact download cost) they rank top-N candidates.
	Prob         float64 `json:"pr,omitempty"`
	LastUsedUnix int64   `json:"lu,omitempty"`
	Topic        string  `json:"tp,omitempty"`
}

// shardProbe is what the ETag probe learned about one shard file.
type shardProbe struct {
	ETag          string
	LastModified  string
	ContentLength int64
}

// normalizeIndexRevision folds the default Hugging Face revision so
// "" and "main" are one identity (cacheID already treats them alike).
// Direct-URL models keep their revision field as-is (usually empty);
// their identity is the URL.
func normalizeIndexRevision(m Model) string {
	if m.URL == "" && (m.Revision == "" || m.Revision == "main") {
		return "main"
	}
	return m.Revision
}

// modelIndexPath is the SSD index file for a model identity:
// home()/index/sha256(cacheID+file+revision+url).json. cacheID already
// separates pinned revisions and direct URLs; file+revision+url in the
// hash separate shard-set spellings and signed-URL variants.
func modelIndexPath(m Model) string {
	identity := m.cacheID() + "\x00" + m.File + "\x00" +
		normalizeIndexRevision(m) + "\x00" + m.URL
	sum := sha256.Sum256([]byte(identity))
	return filepath.Join(home(), "index", hex.EncodeToString(sum[:])+".json")
}

// indexHeatFor maps an analyze tensor class to a heat hint.
// trunkLayers > 0 marks nextn/MTP blocks at the end as cold: the
// trunk forward never executes them.
func indexHeatFor(class string, layer, trunkLayers int) string {
	if trunkLayers > 0 && layer >= trunkLayers {
		return indexHeatCold
	}
	switch class {
	case tensorClassNorm, tensorClassRouter, tensorClassEmbed, tensorClassLMHead:
		return indexHeatCritical
	case tensorClassExpertRoute:
		return indexHeatCold
	default:
		// attention, mla, ssm, dense FFN, shared expert, indexer,
		// PLE, hyper-connection, other: deterministic trunk.
		return indexHeatHot
	}
}

// indexPartFor names the expert part of a routed tensor: gate/up/down
// for the standard layouts, gate_up for fused tensors, "" otherwise.
func indexPartFor(name string) string {
	if m := expertRe.FindStringSubmatch(name); m != nil {
		return m[2]
	}
	if m := routedPerExpertRe.FindStringSubmatch(name); m != nil {
		return m[1]
	}
	if strings.Contains(name, "gate_up") {
		return "gate_up"
	}
	for _, part := range []string{"gate", "up", "down"} {
		if strings.Contains(name, "ffn_"+part) {
			return part
		}
	}
	return ""
}

// indexRowGeometry derives (rows, rowBytes) for a tensor whose first
// dim is the row width: rows = product of the remaining dims. ok=false
// when the shape is 1-D, the row width is not a whole number of quant
// blocks, or the rows do not tile the tensor length exactly.
func indexRowGeometry(t TensorInfo, length int64) (rows, rowBytes int64, ok bool) {
	dims := matrixDims(t.Dims)
	if len(dims) < 2 || dims[0] == 0 || dims[0] > 1<<31-1 {
		return 0, 0, false
	}
	rows = 1
	for _, d := range dims[1:] {
		if d == 0 || rows > (1<<62)/int64(d) {
			return 0, 0, false
		}
		rows *= int64(d)
	}
	rb, aligned := tensorRowBytes(t, int(dims[0]))
	if !aligned || rb <= 0 || length <= 0 || rb*rows != length {
		return 0, 0, false
	}
	return rows, rb, true
}

// buildModelIndex builds the index from a mapped shard set (headers
// only; no weight bytes are read). etags, when non-nil, maps shard
// file name -> ETag from the caller's probe. Returns nil for an empty
// set. Pure apart from the build timestamp.
func buildModelIndex(set *shardSet, etags map[string]string) *modelIndex {
	probes := make(map[string]shardProbe, len(etags))
	for file, etag := range etags {
		probes[file] = shardProbe{ETag: etag}
	}
	return buildModelIndexProbed(set, probes)
}

func buildModelIndexProbed(set *shardSet, probes map[string]shardProbe) *modelIndex {
	if set == nil || len(set.Files) == 0 || len(set.Shards) != len(set.Files) {
		return nil
	}
	m := set.Model
	arch := m.Architecture
	trunkLayers := 0
	if set.Merged != nil {
		if a := set.Merged.Metadata["general.architecture"]; a != "" {
			arch = a
		}
		// nextn/MTP tail: cold, never executed by the trunk forward.
		if blocks := archMetaInt(set.Merged, arch, ".block_count", 0); blocks > 0 {
			if nextN := archMetaInt(set.Merged, arch, ".nextn_predict_layers", 0); nextN > 0 && blocks > nextN {
				trunkLayers = blocks - nextN
			}
		}
	}
	idx := &modelIndex{
		Version:      modelIndexVersion,
		ModelName:    m.Name,
		Repo:         m.Repo,
		File:         m.File,
		Revision:     normalizeIndexRevision(m),
		URL:          hfURL(m),
		Architecture: arch,
		BuiltUnix:    time.Now().Unix(),
	}
	for i, file := range set.Files {
		info := set.Shards[i]
		shard := indexShard{
			File:        file,
			URL:         hfURL(set.shardModel(i)),
			HeaderBytes: int64(info.HeaderBytes),
			DataStart:   info.DataStart,
			TensorCount: len(info.Tensors),
		}
		if p, ok := probes[file]; ok {
			shard.ETag = p.ETag
			shard.LastModified = p.LastModified
			shard.ContentLength = p.ContentLength
		}
		idx.HeaderBytes += shard.HeaderBytes
		idx.Shards = append(idx.Shards, shard)
	}

	expertEntries := 0
	for _, st := range set.Tensors {
		t := st.Tensor
		class, layer, expertID := classifyAnalyzeTensor(t.Name)
		length := int64(tensorBytes(t))
		entry := indexEntry{
			Name:   t.Name,
			Shard:  st.Shard,
			File:   st.File,
			URL:    idx.Shards[st.Shard].URL,
			Start:  st.absOffset(),
			Length: length,
			Dims:   append([]uint64(nil), t.Dims...),
			Type:   t.Type,
			Layer:  layer,
			Class:  class,
			Heat:   indexHeatFor(class, layer, trunkLayers),
			Expert: expertID, // -1, or the id for per-expert-layout tensors
		}
		if gi, ok := ggmlTypes[t.Type]; ok {
			entry.BlockElems = gi.blockElems
			entry.BlockBytes = gi.blockBytes
		}
		if class == tensorClassExpertRoute {
			entry.Part = indexPartFor(t.Name)
		}
		if rows, rb, ok := indexRowGeometry(t, length); ok {
			entry.Rows, entry.RowBytes = rows, rb
			// Row-addressable = rows are fetched independently:
			// embedding rows per token, LM-head row chunks per
			// token, hash-row PLE. Other matrices keep the
			// geometry but are fetched whole.
			entry.RowAddressable = class == tensorClassEmbed ||
				class == tensorClassLMHead ||
				(class == tensorClassPLE && strings.Contains(t.Name, "engram_kv"))
		}
		idx.Entries = append(idx.Entries, entry)

		// Multilevel expansion: stacked expert tensor -> one
		// sub-entry per expert slice (the decode fetch unit).
		// Per-expert-layout tensors (expertID >= 0) and non-3D or
		// unsizeable tensors stay tensor-level only.
		if class != tensorClassExpertRoute || expertID >= 0 ||
			len(t.Dims) != 3 || t.Dims[2] == 0 || length <= 0 ||
			length%int64(t.Dims[2]) != 0 {
			continue
		}
		nExpert := int64(t.Dims[2])
		if expertEntries+int(nExpert) > maxModelIndexExpertEntries {
			continue // cap: slices remain derivable from the tensor entry
		}
		slice := length / nExpert
		sub := entry
		sub.File, sub.URL = "", "" // resolve via Shards[Shard]
		sub.Length = slice
		sub.Dims = append([]uint64(nil), t.Dims[:2]...)
		sub.RowAddressable = false
		sub.Rows, sub.RowBytes = 0, 0
		if rows, rb, ok := indexRowGeometry(
			TensorInfo{Name: t.Name, Dims: t.Dims[:2], Type: t.Type}, slice); ok {
			sub.Rows, sub.RowBytes = rows, rb
		}
		for e := int64(0); e < nExpert; e++ {
			se := sub
			se.Expert = int(e)
			se.Start = entry.Start + e*slice
			se.Dims = append([]uint64(nil), sub.Dims...)
			idx.Entries = append(idx.Entries, se)
		}
		expertEntries += int(nExpert)
	}
	return idx
}

// saveModelIndex persists idx atomically at its identity path
// (temp file in the same directory + rename, 0600 because a direct
// URL may carry a signed query string, same rule as the registry).
func saveModelIndex(idx *modelIndex) error {
	if idx == nil {
		return fmt.Errorf("model index: nil index")
	}
	m := Model{Name: idx.ModelName, Repo: idx.Repo, File: idx.File,
		Revision: idx.Revision, URL: directURLForIndex(idx)}
	return saveModelIndexAt(modelIndexPath(m), idx)
}

// directURLForIndex recovers the Model.URL identity input from a built
// index. idx.URL is the resolved CDN URL; for direct-URL models the
// identity hash must use the original URL spelling. The shard-0 URL
// plus the catalogued file reconstruct it exactly when File names
// shard 0's base name; otherwise fall back to idx.URL, which still
// hashes deterministically (a rebuilt index may land in a second file,
// never a wrong one). Hugging Face models have no direct URL.
func directURLForIndex(idx *modelIndex) string {
	if idx.Repo != "" {
		return ""
	}
	return idx.URL
}

func saveModelIndexAt(path string, idx *modelIndex) error {
	if idx == nil {
		return fmt.Errorf("model index: nil index")
	}
	data, err := json.Marshal(idx)
	if err != nil {
		return fmt.Errorf("model index: %w", err)
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("model index: %w", err)
	}
	tmp, err := os.CreateTemp(dir, ".index-*.tmp")
	if err != nil {
		return fmt.Errorf("model index: %w", err)
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return fmt.Errorf("model index: %w", err)
	}
	if _, err := tmp.Write(append(data, '\n')); err != nil {
		tmp.Close()
		return fmt.Errorf("model index: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return fmt.Errorf("model index: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("model index: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		return fmt.Errorf("model index: %w", err)
	}
	return nil
}

// loadModelIndex reads and validates the persisted index for m.
// Any failure (missing, corrupt, wrong version, identity mismatch)
// is an error the caller treats as "rebuild"; it never returns a
// partially trusted index.
func loadModelIndex(m Model) (*modelIndex, error) {
	return loadModelIndexAt(modelIndexPath(m), m)
}

// maxModelIndexFileBytes caps the persisted index size before
// allocation: a real index is single-digit MB (30k expert entries);
// anything past this is corrupt/hostile, never read whole into RAM.
const maxModelIndexFileBytes = 64 << 20

func loadModelIndexAt(path string, m Model) (*modelIndex, error) {
	if st, err := os.Stat(path); err != nil {
		return nil, err
	} else if st.Size() > maxModelIndexFileBytes {
		return nil, fmt.Errorf("model index %s: %d bytes exceeds %d byte cap", path, st.Size(), maxModelIndexFileBytes)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var idx modelIndex
	if err := json.Unmarshal(data, &idx); err != nil {
		return nil, fmt.Errorf("model index %s: corrupt JSON: %w", path, err)
	}
	if err := idx.validateFor(m); err != nil {
		return nil, fmt.Errorf("model index %s: %w", path, err)
	}
	return &idx, nil
}

// validateFor checks schema version and that the index really
// describes m's bytes: repo, file, normalized revision and resolved
// CDN URL must all match, so a stale or misplaced file (mutable
// revision repointed, URL changed) is rejected, not trusted.
func (idx *modelIndex) validateFor(m Model) error {
	if idx.Version != modelIndexVersion {
		return fmt.Errorf("version %d, want %d (stale schema)", idx.Version, modelIndexVersion)
	}
	if idx.Repo != m.Repo || idx.File != m.File ||
		idx.Revision != normalizeIndexRevision(m) || idx.URL != hfURL(m) {
		return fmt.Errorf("identity mismatch: index is %s %s@%s %s, model is %s %s@%s %s",
			idx.Repo, idx.File, idx.Revision, idx.URL,
			m.Repo, m.File, normalizeIndexRevision(m), hfURL(m))
	}
	if len(idx.Shards) == 0 {
		return fmt.Errorf("no shards")
	}
	// A persisted/contributed index is untrusted input: identity
	// match alone must not make its ranges fetchable. Shard/entry
	// URLs must be the canonical ones derived locally from the
	// model identity (never attacker-chosen), every range must lie
	// inside its shard past the header, and the learned layer must
	// be in range.
	shardFiles := map[string]bool{}
	for i, sh := range idx.Shards {
		if sh.File == "" || shardFiles[sh.File] {
			return fmt.Errorf("shard %d: empty or duplicate file %q", i, sh.File)
		}
		shardFiles[sh.File] = true
		sm := m
		sm.File = sh.File
		if sh.URL != hfURL(sm) {
			return fmt.Errorf("shard %d (%s): non-canonical URL %q", i, sh.File, sh.URL)
		}
		if sh.DataStart < 0 || sh.HeaderBytes < 0 || sh.ContentLength < 0 || sh.TensorCount < 0 {
			return fmt.Errorf("shard %d (%s): negative geometry", i, sh.File)
		}
		// Note: DataStart may legitimately sit past EOF on a
		// header-only shard (DeepSeek shard 1/5: aligned data
		// start 5782368, file 5782365 bytes, no tensors). Entry
		// ranges below are the fetchable surface and stay bounded
		// by ContentLength.
	}
	seenTensor := map[string]bool{}
	seenExpert := map[indexExpertRef]bool{}
	for i, e := range idx.Entries {
		if e.Shard < 0 || e.Shard >= len(idx.Shards) {
			return fmt.Errorf("entry %d (%s): shard %d out of range [0,%d)",
				i, e.Name, e.Shard, len(idx.Shards))
		}
		sh := idx.Shards[e.Shard]
		if e.Name == "" || e.Class == "" || e.Layer < -1 || e.Expert < -1 {
			return fmt.Errorf("entry %d (%s): invalid name/class/layer/expert", i, e.Name)
		}
		if e.Heat != indexHeatCritical && e.Heat != indexHeatHot && e.Heat != indexHeatCold {
			return fmt.Errorf("entry %d (%s): invalid heat %q", i, e.Name, e.Heat)
		}
		if e.Start < 0 || e.Length < 0 || e.RowBytes < 0 || e.Rows < 0 ||
			e.UseCount < 0 || e.LastUsedUnix < 0 {
			return fmt.Errorf("entry %d (%s): negative geometry/history", i, e.Name)
		}
		if math.IsNaN(e.Prob) || e.Prob < 0 || e.Prob > 1 {
			return fmt.Errorf("entry %d (%s): prob %v out of [0,1]", i, e.Name, e.Prob)
		}
		if len(e.Coactive) != len(e.CoCounts) || len(e.Coactive) > maxModelIndexCoactive {
			return fmt.Errorf("entry %d (%s): coactive shape mismatch", i, e.Name)
		}
		for j, peer := range e.Coactive {
			if peer < 0 || e.CoCounts[j] < 0 {
				return fmt.Errorf("entry %d (%s): negative coactivation", i, e.Name)
			}
		}
		if len(e.Dims) > 8 {
			return fmt.Errorf("entry %d (%s): %d dims", i, e.Name, len(e.Dims))
		}
		for _, d := range e.Dims {
			if d == 0 {
				return fmt.Errorf("entry %d (%s): zero dim", i, e.Name)
			}
		}
		if e.Length > 0 {
			if e.Start < sh.DataStart {
				return fmt.Errorf("entry %d (%s): start %d before shard data start %d",
					i, e.Name, e.Start, sh.DataStart)
			}
			if e.Start > math.MaxInt64-e.Length {
				return fmt.Errorf("entry %d (%s): range overflow", i, e.Name)
			}
			if sh.ContentLength > 0 && e.Start+e.Length > sh.ContentLength {
				return fmt.Errorf("entry %d (%s): range [%d,%d) past shard content length %d",
					i, e.Name, e.Start, e.Start+e.Length, sh.ContentLength)
			}
		}
		if e.Rows > 0 && (e.RowBytes <= 0 || e.Rows > math.MaxInt64/e.RowBytes ||
			e.Rows*e.RowBytes != e.Length) {
			return fmt.Errorf("entry %d (%s): row geometry does not tile length", i, e.Name)
		}
		if e.File != "" {
			// Tensor-level entry: file/URL canonical, unique name,
			// expert id only for routed per-expert tensors.
			if e.File != sh.File || e.URL != sh.URL {
				return fmt.Errorf("entry %d (%s): non-canonical file/URL", i, e.Name)
			}
			if seenTensor[e.Name] {
				return fmt.Errorf("entry %d (%s): duplicate tensor entry", i, e.Name)
			}
			seenTensor[e.Name] = true
			if e.Expert >= 0 && e.Class != tensorClassExpertRoute {
				return fmt.Errorf("entry %d (%s): expert %d on non-routed tensor", i, e.Name, e.Expert)
			}
		} else {
			if e.Expert < 0 || e.Class != tensorClassExpertRoute {
				return fmt.Errorf("entry %d (%s): sub-entry without routed expert", i, e.Name)
			}
			ref := indexExpertRef{e.Name, e.Expert}
			if seenExpert[ref] {
				return fmt.Errorf("entry %d (%s): duplicate expert entry %d", i, e.Name, e.Expert)
			}
			seenExpert[ref] = true
		}
	}
	return nil
}

// Injectable seams for tests (offline): header mapping and the ETag
// probe. Production values are the real implementations.
var (
	modelIndexInspect = inspectShardModel
	modelIndexProbe   = probeShardETags
)

// loadOrBuildModelIndex returns the persisted index when present and
// valid, otherwise maps shard headers from the CDN, probes shard
// ETags, builds and persists the index. built reports which path was
// taken (false = loaded from SSD, zero network). refresh forces a
// rebuild. A corrupt/stale cached file is rebuilt, not an error.
// Persisting is best-effort: a save failure still returns the usable
// in-memory index (the next run simply rebuilds again).
func loadOrBuildModelIndex(m Model, refresh bool) (idx *modelIndex, built bool, err error) {
	if !refresh {
		if cached, lerr := loadModelIndex(m); lerr == nil {
			// Mutable revisions (main / direct URL) can repoint
			// to new bytes behind the same URL: revalidate the
			// recorded shard ETags/ContentLengths with one
			// bounded probe per shard. A probe that cannot
			// answer (offline) keeps the cached index; a probe
			// that answers differently rebuilds. Indexes built
			// without probe data skip revalidation (nothing to
			// compare against; header validation at decode
			// attach still guards geometry).
			if indexHasProbeData(cached) && indexProbeStale(m, cached) {
				// fall through to rebuild
			} else {
				return cached, false, nil
			}
		}
	}
	set, err := modelIndexInspect(m)
	if err != nil {
		return nil, false, err
	}
	var probes map[string]shardProbe
	if models, merr := shardModels(m); merr == nil {
		probes = modelIndexProbe(models)
	}
	idx = buildModelIndexProbed(set, probes)
	if idx == nil {
		return nil, false, fmt.Errorf("model index: empty shard set for %s (%s)", m.Name, m.File)
	}
	sanitizeIndexProbeData(idx)
	_ = saveModelIndexAt(modelIndexPath(m), idx) // best-effort, see above
	return idx, true, nil
}

func indexHasProbeData(idx *modelIndex) bool {
	for _, sh := range idx.Shards {
		if sh.ETag != "" || sh.ContentLength > 0 {
			return true
		}
	}
	return false
}

// indexProbeStale reports whether a fresh probe contradicts the
// recorded shard identity. Unanswered probes (offline, CDN without
// ETag) are not stale: the cached index stays usable offline.
func indexProbeStale(m Model, cached *modelIndex) bool {
	models, err := shardModels(m)
	if err != nil {
		return false
	}
	probes := modelIndexProbe(models)
	for _, sh := range cached.Shards {
		p, ok := probes[sh.File]
		if !ok {
			continue
		}
		if sh.ETag != "" && p.ETag != "" && sh.ETag != p.ETag {
			return true
		}
		if sh.ContentLength > 0 && p.ContentLength > 0 && sh.ContentLength != p.ContentLength {
			return true
		}
	}
	return false
}

// sanitizeIndexProbeData drops a probed ContentLength that cannot
// contain the mapped tensor ranges (lying/truncated probe): the
// header geometry is authoritative, and recording the bad length
// would make validateFor reject the index we just built.
func sanitizeIndexProbeData(idx *modelIndex) {
	for i := range idx.Shards {
		if idx.Shards[i].ContentLength <= 0 {
			continue
		}
		var need int64
		for _, e := range idx.Entries {
			if e.Shard == i && e.Length > 0 && e.Start+e.Length > need {
				need = e.Start + e.Length
			}
		}
		if idx.Shards[i].ContentLength < need {
			idx.Shards[i].ContentLength = 0
		}
	}
}

// probeShardETags learns ETag/Last-Modified/ContentLength per shard
// with one bounded HEAD (Range bytes=0-0 fallback) per shard,
// concurrency-capped. Entirely nonfatal: any failure leaves that
// shard's fields empty and the index still builds from headers.
func probeShardETags(models []Model) map[string]shardProbe {
	out := make(map[string]shardProbe, len(models))
	var mu sync.Mutex
	var wg sync.WaitGroup
	sem := make(chan struct{}, 4)
	for _, sm := range models {
		wg.Add(1)
		go func(sm Model) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			if p, ok := probeShardETag(sm); ok {
				mu.Lock()
				out[sm.File] = p
				mu.Unlock()
			}
		}(sm)
	}
	wg.Wait()
	return out
}

func probeShardETag(m Model) (shardProbe, bool) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	url := hfURL(m)
	var probe shardProbe
	// HEAD first: no body, CDN usually answers ETag + length.
	if resp := probeRequest(ctx, http.MethodHead, url, ""); resp != nil {
		probe.ETag = resp.Header.Get("ETag")
		probe.LastModified = resp.Header.Get("Last-Modified")
		if resp.ContentLength > 0 {
			probe.ContentLength = resp.ContentLength
		}
		resp.Body.Close()
	}
	if probe.ETag != "" && probe.ContentLength > 0 {
		return probe, true
	}
	// Fallback: 1-byte Range GET. Some CDNs only send ETag /
	// Content-Range on ranged GETs, and HEAD may be refused (405).
	if resp := probeRequest(ctx, http.MethodGet, url, "bytes=0-0"); resp != nil {
		if probe.ETag == "" {
			probe.ETag = resp.Header.Get("ETag")
		}
		if probe.LastModified == "" {
			probe.LastModified = resp.Header.Get("Last-Modified")
		}
		if probe.ContentLength == 0 {
			probe.ContentLength = contentRangeTotal(resp.Header.Get("Content-Range"))
		}
		io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
	}
	return probe, probe.ETag != "" || probe.LastModified != "" || probe.ContentLength > 0
}

// probeRequest issues one probe request; nil on any failure or
// non-2xx/206 status. Caller closes the body.
func probeRequest(ctx context.Context, method, url, rangeHdr string) *http.Response {
	req, err := http.NewRequestWithContext(ctx, method, url, nil)
	if err != nil {
		return nil
	}
	if rangeHdr != "" {
		req.Header.Set("Range", rangeHdr)
	}
	resp, err := cdnClient.Do(req)
	if err != nil {
		return nil
	}
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusPartialContent {
		io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
		return nil
	}
	return resp
}

// contentRangeTotal parses the total from "bytes 0-0/12345".
// 0 = absent/unparsable/"*".
func contentRangeTotal(h string) int64 {
	i := strings.LastIndex(h, "/")
	if i < 0 {
		return 0
	}
	n, err := strconv.ParseInt(strings.TrimSpace(h[i+1:]), 10, 64)
	if err != nil || n < 0 {
		return 0
	}
	return n
}

// --- queries (copies; mutating a result never corrupts the index) ---

func cloneIndexEntry(e indexEntry) indexEntry {
	e.Dims = append([]uint64(nil), e.Dims...)
	e.Coactive = append([]int(nil), e.Coactive...)
	e.CoCounts = append([]int(nil), e.CoCounts...)
	return e
}

func (idx *modelIndex) entriesWhere(match func(indexEntry) bool) []indexEntry {
	if idx == nil {
		return nil
	}
	var out []indexEntry
	for _, e := range idx.Entries {
		if match(e) {
			out = append(out, cloneIndexEntry(e))
		}
	}
	return out
}

// entriesByClass returns every entry of one analyze class
// (tensorClass* constants), tensor and expert sub-entries alike.
func (idx *modelIndex) entriesByClass(class string) []indexEntry {
	return idx.entriesWhere(func(e indexEntry) bool { return e.Class == class })
}

// entriesByLayer returns every entry of one block layer (-1 globals).
func (idx *modelIndex) entriesByLayer(layer int) []indexEntry {
	return idx.entriesWhere(func(e indexEntry) bool { return e.Layer == layer })
}

// entriesByExpert returns one expert's slices in one layer:
// gate/up/down sub-entries of stacked tensors plus per-expert-layout
// tensor entries. This is the router-choice fetch set.
func (idx *modelIndex) entriesByExpert(layer, expert int) []indexEntry {
	return idx.entriesWhere(func(e indexEntry) bool {
		return e.Layer == layer && e.Expert == expert &&
			e.Class == tensorClassExpertRoute
	})
}

// tensorEntry returns the tensor-level entry for a tensor name
// (Expert=-1, or the id for per-expert-layout tensors).
func (idx *modelIndex) tensorEntry(name string) (indexEntry, bool) {
	if idx == nil {
		return indexEntry{}, false
	}
	for _, e := range idx.Entries {
		if e.Name == name && e.File != "" {
			return cloneIndexEntry(e), true
		}
	}
	return indexEntry{}, false
}

// entryFileURL resolves an entry's shard file and CDN URL, including
// expert sub-entries that leave File/URL empty to keep the JSON small.
func (idx *modelIndex) entryFileURL(e indexEntry) (file, url string) {
	if e.File != "" {
		return e.File, e.URL
	}
	if idx != nil && e.Shard >= 0 && e.Shard < len(idx.Shards) {
		return idx.Shards[e.Shard].File, idx.Shards[e.Shard].URL
	}
	return "", ""
}

// --- learned expert layer: probability, history, coactivation ---
//
// The exact gate/up/down ranges above say WHAT downloading an expert
// costs; these helpers say WHETHER it is worth it. A predictor (or a
// previous router trace for the same topic) sets Prob per expert;
// recordExpertUse folds actual router choices back into history.
// topExpertCandidates then ranks a layer's experts for prefetch:
// highest probability first, exact byte cost attached, so the caller
// can stop at a byte/time budget instead of guessing.

// expertCandidate is one expert of one layer as a download decision:
// its gate/up/down entries (exact ranges), total bytes, predicted
// probability and history.
type expertCandidate struct {
	Layer        int
	Expert       int
	Prob         float64 // max Prob over its parts; 0 = unknown
	UseCount     int64
	LastUsedUnix int64
	Topic        string
	Bytes        int64 // sum of part lengths: exact download cost
	Entries      []indexEntry
}

// topExpertCandidates ranks a layer's experts by Prob desc, then
// UseCount desc, then expert id (deterministic). n <= 0 = all.
// Experts with no probability and no history sort last by id, so a
// cold index still yields a stable candidate order.
func (idx *modelIndex) topExpertCandidates(layer, n int) []expertCandidate {
	if idx == nil {
		return nil
	}
	byExpert := map[int]*expertCandidate{}
	var order []int
	for _, e := range idx.Entries {
		if e.Layer != layer || e.Expert < 0 || e.Class != tensorClassExpertRoute {
			continue
		}
		c, ok := byExpert[e.Expert]
		if !ok {
			c = &expertCandidate{Layer: layer, Expert: e.Expert}
			byExpert[e.Expert] = c
			order = append(order, e.Expert)
		}
		c.Entries = append(c.Entries, cloneIndexEntry(e))
		c.Bytes += e.Length
		if e.Prob > c.Prob {
			c.Prob = e.Prob
		}
		if e.UseCount > c.UseCount {
			c.UseCount = e.UseCount
		}
		if e.LastUsedUnix > c.LastUsedUnix {
			c.LastUsedUnix = e.LastUsedUnix
			c.Topic = e.Topic
		}
	}
	out := make([]expertCandidate, 0, len(order))
	for _, id := range order {
		out = append(out, *byExpert[id])
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Prob != out[j].Prob {
			return out[i].Prob > out[j].Prob
		}
		if out[i].UseCount != out[j].UseCount {
			return out[i].UseCount > out[j].UseCount
		}
		return out[i].Expert < out[j].Expert
	})
	if n > 0 && len(out) > n {
		out = out[:n]
	}
	return out
}

// setExpertProb records a predicted firing probability (clamped to
// [0,1]) on every part entry of one expert. Returns parts updated.
func (idx *modelIndex) setExpertProb(layer, expert int, prob float64) int {
	if idx == nil {
		return 0
	}
	if prob < 0 {
		prob = 0
	}
	if prob > 1 {
		prob = 1
	}
	n := 0
	for i := range idx.Entries {
		e := &idx.Entries[i]
		if e.Layer == layer && e.Expert == expert && e.Class == tensorClassExpertRoute {
			e.Prob = prob
			n++
		}
	}
	return n
}

// recordExpertUse folds one actual router choice set (the experts
// that fired together in one layer, optionally tagged with the
// prompt topic) into history: UseCount, LastUsedUnix, Topic and
// pairwise coactivation counts on every part entry. Coactive stays
// sorted by count desc (ties by expert id) and capped, so the JSON
// cannot grow without bound over a long-lived index. Persist by
// re-saving the index.
func (idx *modelIndex) recordExpertUse(layer int, experts []int, topic string, nowUnix int64) {
	if idx == nil || len(experts) == 0 {
		return
	}
	if nowUnix <= 0 {
		nowUnix = time.Now().Unix()
	}
	chosen := map[int]bool{}
	for _, e := range experts {
		chosen[e] = true
	}
	for i := range idx.Entries {
		e := &idx.Entries[i]
		if e.Layer != layer || !chosen[e.Expert] || e.Class != tensorClassExpertRoute {
			continue
		}
		e.UseCount++
		e.LastUsedUnix = nowUnix
		if topic != "" {
			e.Topic = topic
		}
		for other := range chosen {
			if other != e.Expert {
				e.addCoactive(other)
			}
		}
	}
}

const maxModelIndexCoactive = 32

// addCoactive increments the coactivation count for other, keeping
// Coactive/CoCounts parallel, sorted by count desc then id, capped.
func (e *indexEntry) addCoactive(other int) {
	for i, id := range e.Coactive {
		if id == other {
			if i < len(e.CoCounts) {
				e.CoCounts[i]++
			} else {
				for len(e.CoCounts) < i {
					e.CoCounts = append(e.CoCounts, 0)
				}
				e.CoCounts = append(e.CoCounts, 1)
			}
			e.sortCoactive()
			return
		}
	}
	e.Coactive = append(e.Coactive, other)
	for len(e.CoCounts) < len(e.Coactive)-1 {
		e.CoCounts = append(e.CoCounts, 0)
	}
	e.CoCounts = append(e.CoCounts, 1)
	e.sortCoactive()
	if len(e.Coactive) > maxModelIndexCoactive {
		e.Coactive = e.Coactive[:maxModelIndexCoactive]
		e.CoCounts = e.CoCounts[:maxModelIndexCoactive]
	}
}

func (e *indexEntry) sortCoactive() {
	type pair struct{ id, count int }
	pairs := make([]pair, len(e.Coactive))
	for i, id := range e.Coactive {
		c := 0
		if i < len(e.CoCounts) {
			c = e.CoCounts[i]
		}
		pairs[i] = pair{id, c}
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].count != pairs[j].count {
			return pairs[i].count > pairs[j].count
		}
		return pairs[i].id < pairs[j].id
	})
	for i, p := range pairs {
		e.Coactive[i] = p.id
		if i < len(e.CoCounts) {
			e.CoCounts[i] = p.count
		}
	}
}
