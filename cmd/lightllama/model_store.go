package main

// Persistent manifest of pulled models: the durable record `pull`
// leaves behind, richer than registry.json (which only maps a name to
// its catalog Model). Each entry keeps the name and spec the user
// pulled, a digest, the size in bytes, where the persistent model
// index lives, references to the SSD cache artifacts that belong to
// the model (so `rm`/GC can find them), its capabilities and when it
// was first pulled / last refreshed.
//
// The manifest is one JSON file (home()/model-manifest.json, 0600
// because a spec may carry a signed direct URL), replaced atomically
// (temp file in the same directory + fsync + rename + directory
// fsync) so a crash or a concurrent reader never sees torn JSON. A
// corrupt or newer-version manifest is an error and is never silently
// overwritten: upsert/remove load first and refuse, leaving every
// pulled model recoverable by fixing or removing the file.
//
// Concurrency: one modelStore serializes its own callers with a
// mutex. Separate processes are last-writer-wins on the whole file
// (the atomic rename still prevents torn reads), the same contract
// registry.json has today.
//
// Digest: Ollama-shaped "sha256:<hex>". A caller that knows a real
// content digest (index/etag layer) passes it and it is preserved;
// otherwise upsert derives an identity digest from the model identity
// (cacheID + file + revision + URL + spec). That derived value
// identifies the pulled model stably across runs, but it is NOT a
// hash of the weights: LightLlama maps GGUF headers from the CDN and
// never downloads the whole file, so no weight hash exists to report.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// modelManifestVersion is the on-disk schema version. Readers accept
// version 0 (absent, hand-written) and 1; anything newer is refused
// rather than misread.
const modelManifestVersion = 1

// Cache ref kinds written by newModelManifestEntry. Callers may add
// their own kinds (e.g. "prewarm-manifest", "deep-index"); the store
// treats Kind as an opaque label.
const (
	modelCacheRefChunkPrefix = "chunk-prefix" // Key = "<cacheID>/<file>", prefix of every chunk cache key
	modelCacheRefIndex       = "index"        // Path = persistent model index file
)

// modelCacheRef points at one SSD cache artifact owned by a pulled
// model: a chunk-key prefix to evict by, or a file to delete.
type modelCacheRef struct {
	Kind   string `json:"kind"`
	Key    string `json:"key,omitempty"`    // cache-key prefix (chunk-prefix refs)
	Path   string `json:"path,omitempty"`   // file on disk (index/prewarm refs)
	Size   int64  `json:"size,omitempty"`   // bytes, when known
	Digest string `json:"digest,omitempty"` // artifact digest, when known
}

// modelManifestEntry is one pulled model in the manifest. Model is
// the catalog entry pull resolved (repo/file/revision/URL/kind/
// architecture); Name/Spec/Capabilities mirror it at the top level so
// list/tags never need to dig, and upsert keeps the two in sync.
type modelManifestEntry struct {
	Name         string          `json:"name"`
	Spec         string          `json:"spec,omitempty"` // canonical spec (repo[@rev]:file or URL)
	Model        Model           `json:"model"`
	Digest       string          `json:"digest,omitempty"` // "sha256:<hex>", see file header
	Size         int64           `json:"size"`             // bytes (Ollama /api/tags size)
	IndexPath    string          `json:"index_path,omitempty"`
	CacheRefs    []modelCacheRef `json:"cache_refs,omitempty"`
	Capabilities []string        `json:"capabilities,omitempty"`
	CreatedAt    time.Time       `json:"created_at"`
	ModifiedAt   time.Time       `json:"modified_at"`
}

// modelManifestFile is the on-disk envelope.
type modelManifestFile struct {
	Version int                  `json:"version"`
	Models  []modelManifestEntry `json:"models"`
}

// modelStore is a manifest file plus the lock and clock used to
// update it. The zero value is not usable; use newModelStore or
// defaultModelStore.
type modelStore struct {
	path string
	mu   sync.Mutex
	now  func() time.Time
}

// modelStorePath is the default manifest location, next to
// registry.json under home().
func modelStorePath() string {
	return filepath.Join(home(), "model-manifest.json")
}

// newModelStore opens the manifest at path (created on first upsert).
func newModelStore(path string) *modelStore {
	return &modelStore{path: path, now: time.Now}
}

// defaultModelStore opens home()/model-manifest.json.
func defaultModelStore() *modelStore {
	return newModelStore(modelStorePath())
}

// newModelManifestEntry builds the entry `pull` stores for a mapped
// model: spec defaults to the canonical spec, size to the catalog
// size in bytes, index path to modelIndexPath, capabilities to the
// model's known set, and cache refs to the chunk-key prefix plus the
// index file. Digest and timestamps are filled by upsert. Callers
// with exact values (real size/digest from the mapped headers) set
// them on the returned entry before upserting.
func newModelManifestEntry(m Model, spec string) modelManifestEntry {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		spec = canonicalSpec(m)
	}
	e := modelManifestEntry{
		Name:         m.Name,
		Spec:         spec,
		Model:        m,
		Size:         int64(math.Round(m.SizeGB * 1e9)),
		Capabilities: modelCapabilities(m),
	}
	if m.File != "" {
		e.IndexPath = modelIndexPath(m)
		e.CacheRefs = []modelCacheRef{
			{Kind: modelCacheRefChunkPrefix, Key: m.cacheID() + "/" + m.File},
			{Kind: modelCacheRefIndex, Path: e.IndexPath},
		}
	}
	return e
}

// list returns every entry sorted by name. A missing manifest is an
// empty (non-nil) list, not an error.
func (s *modelStore) list() ([]modelManifestEntry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.loadLocked()
}

// load returns the entry whose Name matches name, else the first
// (by name order) whose Spec matches, so both the alias the user
// typed and the canonical spec resolve. found=false with a nil error
// means the model was never pulled.
func (s *modelStore) load(name string) (entry modelManifestEntry, found bool, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	entries, err := s.loadLocked()
	if err != nil {
		return modelManifestEntry{}, false, err
	}
	entry, _, found = findModelManifestEntry(entries, name)
	return entry, found, nil
}

// upsert inserts or replaces the entry with the same Name and returns
// the entry as stored. It normalizes the entry (name/spec/capability
// and cache-ref deduplication, digest form, size derived from the
// catalog size when unset), preserves the original CreatedAt and, when
// the new entry carries no digest, the previous digest, and stamps
// ModifiedAt with the store clock. A caller-provided CreatedAt is
// kept only for a brand-new entry (imports); ModifiedAt is always
// refreshed.
func (s *modelStore) upsert(entry modelManifestEntry) (modelManifestEntry, error) {
	entry, err := normalizeModelManifestEntry(entry)
	if err != nil {
		return modelManifestEntry{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	entries, err := s.loadLocked()
	if err != nil {
		return modelManifestEntry{}, err
	}
	now := s.now().UTC()
	idx := -1
	for i, existing := range entries {
		if existing.Name == entry.Name {
			idx = i
			entry.CreatedAt = existing.CreatedAt
			if entry.Digest == "" {
				entry.Digest = existing.Digest
			}
			break
		}
	}
	if entry.CreatedAt.IsZero() {
		entry.CreatedAt = now
	}
	entry.ModifiedAt = now
	if entry.ModifiedAt.Before(entry.CreatedAt) {
		entry.ModifiedAt = entry.CreatedAt
	}
	if entry.Digest == "" {
		entry.Digest = deriveModelDigest(entry)
	}
	if idx >= 0 {
		entries[idx] = entry
	} else {
		entries = append(entries, entry)
	}
	sortModelManifestEntries(entries)
	if err := s.saveLocked(entries); err != nil {
		return modelManifestEntry{}, err
	}
	return entry, nil
}

// remove deletes the entry matching name (Name first, then Spec) and
// returns it, so the caller can evict its cache refs and index.
// found=false with a nil error means there was nothing to remove;
// turning that into a user-facing error is the caller's choice.
func (s *modelStore) remove(name string) (removed modelManifestEntry, found bool, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	entries, err := s.loadLocked()
	if err != nil {
		return modelManifestEntry{}, false, err
	}
	removed, idx, found := findModelManifestEntry(entries, name)
	if !found {
		return modelManifestEntry{}, false, nil
	}
	entries = append(entries[:idx], entries[idx+1:]...)
	if err := s.saveLocked(entries); err != nil {
		return modelManifestEntry{}, false, err
	}
	return removed, true, nil
}

// tags is list() rendered as the Ollama /api/tags payload.
func (s *modelStore) tags() (map[string]any, error) {
	entries, err := s.list()
	if err != nil {
		return nil, err
	}
	return ollamaTags(entries), nil
}

// loadLocked reads and validates the manifest. Missing file = empty.
// Corrupt JSON, a newer schema version, a nameless entry or duplicate
// names are errors: guessing would risk discarding pulled models.
func (s *modelStore) loadLocked() ([]modelManifestEntry, error) {
	data, err := os.ReadFile(s.path)
	if os.IsNotExist(err) {
		return []modelManifestEntry{}, nil
	}
	if err != nil {
		return nil, fmt.Errorf("model manifest: %w", err)
	}
	var file modelManifestFile
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("model manifest: %s is corrupt JSON; refusing to use or overwrite it (fix or remove it, then retry): %w", s.path, err)
	}
	if file.Version > modelManifestVersion {
		return nil, fmt.Errorf("model manifest: %s has schema version %d, this build understands up to %d; upgrade lightllama or remove the file", s.path, file.Version, modelManifestVersion)
	}
	entries := file.Models
	if entries == nil {
		entries = []modelManifestEntry{}
	}
	seen := map[string]bool{}
	for _, e := range entries {
		if strings.TrimSpace(e.Name) == "" {
			return nil, fmt.Errorf("model manifest: %s contains an entry with no name; refusing to use or overwrite it (fix or remove it, then retry)", s.path)
		}
		if seen[e.Name] {
			return nil, fmt.Errorf("model manifest: %s contains duplicate entries for %q; refusing to use or overwrite it (fix or remove it, then retry)", s.path, e.Name)
		}
		seen[e.Name] = true
	}
	sortModelManifestEntries(entries)
	return entries, nil
}

// saveLocked replaces the manifest atomically at 0600 (a spec may
// carry a signed direct URL, same reason registry.json is 0600).
func (s *modelStore) saveLocked(entries []modelManifestEntry) error {
	if entries == nil {
		entries = []modelManifestEntry{}
	}
	data, err := json.MarshalIndent(modelManifestFile{Version: modelManifestVersion, Models: entries}, "", "  ")
	if err != nil {
		return fmt.Errorf("model manifest: %w", err)
	}
	if err := writeModelManifestAtomic(s.path, append(data, '\n')); err != nil {
		return fmt.Errorf("model manifest: %w", err)
	}
	return nil
}

// writeModelManifestAtomic writes data to path via a temp file in the
// same directory, fsynced before the rename and with the directory
// fsynced after (best effort: directory sync is unsupported on
// Windows), so a crash leaves either the old or the new manifest,
// never a torn one. The temp file is removed on every failure path.
func writeModelManifestAtomic(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".model-manifest-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return err
	}
	if d, err := os.Open(dir); err == nil {
		_ = d.Sync()
		d.Close()
	}
	return nil
}

// normalizeModelManifestEntry validates and canonicalizes an entry
// before it is stored, cloning its slices so later caller mutation
// cannot reach into the store.
func normalizeModelManifestEntry(entry modelManifestEntry) (modelManifestEntry, error) {
	entry.Name = strings.TrimSpace(entry.Name)
	if entry.Name == "" {
		entry.Name = strings.TrimSpace(entry.Model.Name)
	}
	if entry.Name == "" {
		return modelManifestEntry{}, fmt.Errorf("model manifest: entry has no name")
	}
	entry.Model.Name = entry.Name
	entry.Spec = strings.TrimSpace(entry.Spec)
	if entry.Spec == "" {
		entry.Spec = canonicalSpec(entry.Model)
	}
	if entry.Size < 0 {
		return modelManifestEntry{}, fmt.Errorf("model manifest: %s has negative size %d", entry.Name, entry.Size)
	}
	if entry.Size == 0 && entry.Model.SizeGB > 0 {
		entry.Size = int64(math.Round(entry.Model.SizeGB * 1e9))
	}
	digest, err := normalizeModelDigest(entry.Digest)
	if err != nil {
		return modelManifestEntry{}, fmt.Errorf("model manifest: %s: %w", entry.Name, err)
	}
	entry.Digest = digest
	entry.IndexPath = strings.TrimSpace(entry.IndexPath)

	caps := map[string]bool{}
	for _, c := range entry.Capabilities {
		if c = strings.TrimSpace(c); c != "" {
			caps[c] = true
		}
	}
	if len(caps) == 0 && len(entry.Model.Capabilities) > 0 {
		for _, c := range entry.Model.Capabilities {
			if c = strings.TrimSpace(c); c != "" {
				caps[c] = true
			}
		}
	}
	entry.Capabilities = orderCapabilities(caps)
	entry.Model.Capabilities = append([]string(nil), entry.Capabilities...)

	refs := make([]modelCacheRef, 0, len(entry.CacheRefs))
	seen := map[modelCacheRef]bool{}
	for _, ref := range entry.CacheRefs {
		ref.Kind = strings.TrimSpace(ref.Kind)
		ref.Key = strings.TrimSpace(ref.Key)
		ref.Path = strings.TrimSpace(ref.Path)
		ref.Digest = strings.TrimSpace(ref.Digest)
		if ref.Kind == "" && ref.Key == "" && ref.Path == "" {
			continue
		}
		if ref.Size < 0 {
			return modelManifestEntry{}, fmt.Errorf("model manifest: %s cache ref %q has negative size %d", entry.Name, ref.Kind, ref.Size)
		}
		if seen[ref] {
			continue
		}
		seen[ref] = true
		refs = append(refs, ref)
	}
	sort.Slice(refs, func(i, j int) bool {
		if refs[i].Kind != refs[j].Kind {
			return refs[i].Kind < refs[j].Kind
		}
		if refs[i].Key != refs[j].Key {
			return refs[i].Key < refs[j].Key
		}
		return refs[i].Path < refs[j].Path
	})
	entry.CacheRefs = refs
	return entry, nil
}

// normalizeModelDigest canonicalizes a caller-supplied digest to
// Ollama's "sha256:<lowercase hex>" form; a bare 64-hex string is
// accepted and prefixed. "" stays "" (upsert derives or preserves).
func normalizeModelDigest(digest string) (string, error) {
	digest = strings.ToLower(strings.TrimSpace(digest))
	if digest == "" {
		return "", nil
	}
	hexPart := strings.TrimPrefix(digest, "sha256:")
	if len(hexPart) != 64 {
		return "", fmt.Errorf("digest %q, want sha256:<64 hex chars>", digest)
	}
	if _, err := hex.DecodeString(hexPart); err != nil {
		return "", fmt.Errorf("digest %q, want sha256:<64 hex chars>", digest)
	}
	return "sha256:" + hexPart, nil
}

// deriveModelDigest is the stable identity digest used when pull has
// no content digest to report (see the file header: identity, not
// weights). Revision "" and "main" are one identity, matching
// cacheID/modelIndexPath.
func deriveModelDigest(entry modelManifestEntry) string {
	m := entry.Model
	identity := strings.Join([]string{
		m.cacheID(), m.File, normalizeIndexRevision(m), m.URL, entry.Spec,
	}, "\x00")
	sum := sha256.Sum256([]byte(identity))
	return "sha256:" + hex.EncodeToString(sum[:])
}

// findModelManifestEntry matches by Name first, then by Spec, over
// name-sorted entries so spec matches are deterministic.
func findModelManifestEntry(entries []modelManifestEntry, name string) (modelManifestEntry, int, bool) {
	name = strings.TrimSpace(name)
	if name == "" {
		return modelManifestEntry{}, -1, false
	}
	for i, e := range entries {
		if e.Name == name {
			return e, i, true
		}
	}
	for i, e := range entries {
		if e.Spec != "" && e.Spec == name {
			return e, i, true
		}
	}
	return modelManifestEntry{}, -1, false
}

func sortModelManifestEntries(entries []modelManifestEntry) {
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].Name != entries[j].Name {
			return entries[i].Name < entries[j].Name
		}
		return entries[i].Spec < entries[j].Spec
	})
}

// --- Ollama /api/tags compatibility -------------------------------------

// ollamaTagDetails mirrors the details object of Ollama's /api/tags.
type ollamaTagDetails struct {
	ParentModel       string   `json:"parent_model"`
	Format            string   `json:"format"`
	Family            string   `json:"family"`
	Families          []string `json:"families"` // null when unknown, as Ollama emits
	ParameterSize     string   `json:"parameter_size"`
	QuantizationLevel string   `json:"quantization_level"`
}

// ollamaTagModel mirrors one model object of Ollama's /api/tags,
// including the capabilities list current Ollama and LightLlama's
// serve layer both emit.
type ollamaTagModel struct {
	Name         string           `json:"name"`
	Model        string           `json:"model"`
	ModifiedAt   time.Time        `json:"modified_at"`
	Size         int64            `json:"size"`
	Digest       string           `json:"digest"`
	Capabilities []string         `json:"capabilities,omitempty"`
	Details      ollamaTagDetails `json:"details"`
}

// ollamaTag renders one manifest entry with Ollama's field names:
// name/model, modified_at (the entry's ModifiedAt, no longer the zero
// time serve used to emit), size in bytes, digest, capabilities and
// gguf details derived from the catalog model.
func (e modelManifestEntry) ollamaTag() ollamaTagModel {
	var families []string
	if e.Model.Architecture != "" {
		families = []string{e.Model.Architecture}
	}
	return ollamaTagModel{
		Name:         e.Name,
		Model:        e.Name,
		ModifiedAt:   e.ModifiedAt,
		Size:         e.Size,
		Digest:       e.Digest,
		Capabilities: append([]string(nil), e.Capabilities...),
		Details: ollamaTagDetails{
			Format:            "gguf",
			Family:            e.Model.Architecture,
			Families:          families,
			QuantizationLevel: quantizationOf(e.Model.File),
		},
	}
}

// ollamaTags renders entries as the full /api/tags payload,
// {"models":[...]} with an empty array (never null) when nothing is
// pulled.
func ollamaTags(entries []modelManifestEntry) map[string]any {
	models := make([]ollamaTagModel, 0, len(entries))
	for _, e := range entries {
		models = append(models, e.ollamaTag())
	}
	return map[string]any{"models": models}
}
