package main

// Generic GGUF catalog: any Hugging Face GGUF (or direct .gguf URL) is a
// first-class model, not only the built-in aliases. Accepted specs:
//
//	alias                                   qwen2.5:0.5b (built-in / registry)
//	owner/repo:file.gguf                    repo:file (file may be a subpath
//	                                        and/or one shard of a split set)
//	owner/repo@revision:file.gguf           pinned revision/branch/sha
//	hf:owner/repo[:file.gguf]               hf: prefix (file required)
//	owner/repo/path/file.gguf               path form, revision=main
//	hf.co/owner/repo/path/file.gguf         host form, no scheme
//	https://huggingface.co/owner/repo/resolve/<rev>/path/file.gguf
//	https://huggingface.co/owner/repo/blob/<rev>/path/file.gguf
//	https://any-host/path/file.gguf         direct URL (Range-capable CDN)
//
// `pull` maps the CDN headers of every shard (Range reads only, never the
// weights), derives kind/size/architecture/capabilities from the merged
// tensor directory and registers the model so list/show/run/native-run/
// prewarm/serve resolve it by the spec the user typed and by its canonical
// repo:file name. Cache keys embed the revision / direct-URL identity
// (cacheID), so two revisions of the same file never share chunks; the
// default revision keeps the historical repo/file keys byte-identical.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"regexp"
	"sort"
	"strings"
	"time"
)

var repoPartRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)

func validateRepo(repo string) error {
	parts := strings.Split(repo, "/")
	if len(parts) != 2 {
		return fmt.Errorf("repo %q, want owner/name", repo)
	}
	for _, p := range parts {
		if !repoPartRe.MatchString(p) || p == "." || p == ".." {
			return fmt.Errorf("repo %q: bad owner/name part %q", repo, p)
		}
	}
	return nil
}

func validateRevision(rev string) error {
	if rev == "" || strings.ContainsAny(rev, " \t\r\n\\") {
		return fmt.Errorf("revision %q, want a branch, tag or commit sha", rev)
	}
	for _, seg := range strings.Split(rev, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("revision %q: bad segment %q", rev, seg)
		}
	}
	return nil
}

// validateGGUFFile checks a repo-relative GGUF path: .gguf suffix, no
// absolute/traversal/empty segments, and a consistent split-shard suffix
// when present (parseShardName rejects index>count etc.).
func validateGGUFFile(file string) error {
	if file == "" || strings.HasPrefix(file, "/") || strings.Contains(file, "\\") {
		return fmt.Errorf("file %q, want a repo-relative .gguf path", file)
	}
	if !strings.HasSuffix(strings.ToLower(file), ".gguf") {
		return fmt.Errorf("file %q, want a .gguf file", file)
	}
	for _, seg := range strings.Split(file, "/") {
		if seg == "" || seg == "." || seg == ".." || strings.ContainsAny(seg, "\x00\r\n") {
			return fmt.Errorf("file %q: bad path segment %q", file, seg)
		}
	}
	if base := path.Base(file); len(base) <= len(".gguf") {
		return fmt.Errorf("file %q: empty model name", file)
	}
	if _, err := parseShardName(file); err != nil {
		return err
	}
	return nil
}

// hfModel builds the Model for a Hugging Face repo file. Revision "main"
// (or "") is stored empty: it is the default and keeps historical cache
// keys and registry JSON unchanged.
func hfModel(repo, revision, file string) (Model, error) {
	if err := validateRepo(repo); err != nil {
		return Model{}, err
	}
	if revision == "" {
		revision = "main"
	}
	if err := validateRevision(revision); err != nil {
		return Model{}, err
	}
	if err := validateGGUFFile(file); err != nil {
		return Model{}, err
	}
	m := Model{Repo: repo, File: file, Kind: "gguf", Source: "huggingface"}
	if revision != "main" {
		m.Revision = revision
	}
	m.Name = canonicalSpec(m)
	return m, nil
}

// canonicalSpec is the round-trippable name of a model: repo[@rev]:file
// for Hugging Face, the URL itself for direct URLs, else the given name.
func canonicalSpec(m Model) string {
	if m.URL != "" {
		return m.URL
	}
	if strings.Count(m.Repo, "/") == 1 && m.File != "" {
		if m.Revision != "" && m.Revision != "main" {
			return m.Repo + "@" + m.Revision + ":" + m.File
		}
		return m.Repo + ":" + m.File
	}
	return m.Name
}

func escapePathSegments(p string) string {
	parts := strings.Split(p, "/")
	for i, seg := range parts {
		parts[i] = url.PathEscape(seg)
	}
	return strings.Join(parts, "/")
}

// hfURL is the CDN download URL for a model file (one shard). Direct-URL
// models keep their URL (query included, e.g. signed links) with the shard
// file name substituted into the path; Hugging Face models get the
// canonical resolve URL with every path segment escaped (subdirectories
// and revisions with slashes included).
func hfURL(m Model) string {
	if m.URL != "" {
		u, err := url.Parse(m.URL)
		if err != nil {
			return m.URL
		}
		dir := path.Dir(u.Path)
		if dir == "." {
			dir = "/"
		}
		u.Path = path.Join(dir, path.Base(m.File))
		u.RawPath = ""
		u.Fragment = ""
		return u.String()
	}
	rev := m.Revision
	if rev == "" {
		rev = "main"
	}
	return "https://huggingface.co/" + escapePathSegments(m.Repo) +
		"/resolve/" + escapePathSegments(rev) + "/" +
		escapePathSegments(m.File) + "?download=true"
}

// cacheID is the identity prefix of every SSD chunk cache key. Default-
// revision Hugging Face models keep the historical bare repo (existing
// warmed caches stay valid); a pinned revision or a direct URL gets its
// own namespace so different bytes never collide under one key.
func (m Model) cacheID() string {
	if m.URL != "" {
		identity := m.URL
		if u, err := url.Parse(m.URL); err == nil {
			// Normalize the shard file name away: every shard of the
			// set shares the prefix, the key's File part separates them.
			u.Path = path.Join(path.Dir(u.Path), "*")
			u.RawPath = ""
			u.Fragment = ""
			identity = u.String()
		}
		sum := sha256.Sum256([]byte(identity))
		return "url-" + hex.EncodeToString(sum[:8])
	}
	if m.Revision != "" && m.Revision != "main" {
		return m.Repo + "@" + m.Revision
	}
	return m.Repo
}

// tensorCacheKey / expertCacheKey shapes live in loader.go; every key is
// "<cacheID>/<file>:..." so prewarm and decode agree for any GGUF source.

// parseModelSpec parses a generic GGUF spec. ok=false means the spec does
// not even look generic (a plain alias/name: the caller reports it as an
// unknown model); ok=true with err means it looked generic but is invalid,
// and the error says exactly what to fix.
func parseModelSpec(spec string) (m Model, ok bool, err error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return Model{}, false, nil
	}
	if strings.Contains(spec, "://") {
		m, err := parseModelURL(spec)
		return m, true, err
	}
	rest := spec
	for _, prefix := range []string{"hf:", "huggingface:"} {
		if strings.HasPrefix(strings.ToLower(rest), prefix) {
			rest = rest[len(prefix):]
			if !strings.Contains(rest, ":") {
				return Model{}, true, fmt.Errorf("model %q: want hf:owner/repo:file.gguf", spec)
			}
			break
		}
	}
	for _, host := range []string{"hf.co/", "huggingface.co/", "www.huggingface.co/"} {
		if strings.HasPrefix(strings.ToLower(rest), host) {
			rest = rest[len(host):]
			break
		}
	}
	if repoPart, file, found := strings.Cut(rest, ":"); found {
		// repo:file — the repo side must be owner/name[@revision]; a
		// bare "name:tag" is an alias, not a generic spec.
		if !strings.Contains(repoPart, "/") {
			return Model{}, false, nil
		}
		repo, revision := repoPart, ""
		if i := strings.Index(repoPart, "@"); i >= 0 {
			repo, revision = repoPart[:i], repoPart[i+1:]
			if revision == "" {
				return Model{}, true, fmt.Errorf("model %q: empty revision after @", spec)
			}
		}
		m, err := hfModel(repo, revision, file)
		if err != nil {
			return Model{}, true, fmt.Errorf("model %q: %w", spec, err)
		}
		return m, true, nil
	}
	// Path form owner/repo/path/file.gguf (revision main, or
	// owner/repo@revision/path/file.gguf with a slash-free revision).
	parts := strings.Split(rest, "/")
	if len(parts) >= 3 && strings.HasSuffix(strings.ToLower(rest), ".gguf") {
		repo, revision := parts[0]+"/"+parts[1], ""
		if i := strings.Index(parts[1], "@"); i >= 0 {
			repo = parts[0] + "/" + parts[1][:i]
			revision = parts[1][i+1:]
			if revision == "" {
				return Model{}, true, fmt.Errorf("model %q: empty revision after @", spec)
			}
		}
		m, err := hfModel(repo, revision, strings.Join(parts[2:], "/"))
		if err != nil {
			return Model{}, true, fmt.Errorf("model %q: %w", spec, err)
		}
		return m, true, nil
	}
	// A bare owner/repo (optionally @revision) names a catalog repo but
	// no file: say so, and point at search, instead of "not found".
	if len(parts) == 2 && repoPartRe.MatchString(parts[0]) &&
		repoPartRe.MatchString(strings.SplitN(parts[1], "@", 2)[0]) {
		return Model{}, true, fmt.Errorf(
			"model %q: want owner/repo:file.gguf (try: lightllama search %s)", spec, parts[1])
	}
	return Model{}, false, nil
}

func parseModelURL(raw string) (Model, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return Model{}, fmt.Errorf("model URL %q: %w", raw, err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return Model{}, fmt.Errorf("model URL %q: scheme %q, want http or https", raw, u.Scheme)
	}
	if u.Host == "" {
		return Model{}, fmt.Errorf("model URL %q: missing host", raw)
	}
	if u.User != nil {
		return Model{}, fmt.Errorf("model URL %q: embedded credentials are not stored; use a signed URL or a public repo", raw)
	}
	segments := []string{}
	for _, seg := range strings.Split(strings.TrimPrefix(u.EscapedPath(), "/"), "/") {
		if seg == "" {
			continue
		}
		dec, err := url.PathUnescape(seg)
		if err != nil {
			return Model{}, fmt.Errorf("model URL %q: bad path escape: %w", raw, err)
		}
		segments = append(segments, dec)
	}
	host := strings.ToLower(u.Hostname())
	if host == "huggingface.co" || host == "hf.co" || host == "www.huggingface.co" {
		// owner/repo/(resolve|blob)/<revision>/path/file.gguf
		if len(segments) >= 5 && (segments[2] == "resolve" || segments[2] == "blob") {
			m, err := hfModel(segments[0]+"/"+segments[1], segments[3],
				strings.Join(segments[4:], "/"))
			if err != nil {
				return Model{}, fmt.Errorf("model URL %q: %w", raw, err)
			}
			return m, nil
		}
		// owner/repo/path/file.gguf on the HF host: revision main.
		if len(segments) >= 3 && strings.HasSuffix(strings.ToLower(segments[len(segments)-1]), ".gguf") {
			m, err := hfModel(segments[0]+"/"+segments[1], "",
				strings.Join(segments[2:], "/"))
			if err != nil {
				return Model{}, fmt.Errorf("model URL %q: %w", raw, err)
			}
			return m, nil
		}
		return Model{}, fmt.Errorf("model URL %q: want https://huggingface.co/owner/repo/resolve/main/path/file.gguf", raw)
	}
	// Direct .gguf URL on any Range-capable CDN.
	if len(segments) == 0 {
		return Model{}, fmt.Errorf("model URL %q: missing .gguf file", raw)
	}
	file := segments[len(segments)-1]
	if err := validateGGUFFile(file); err != nil {
		return Model{}, fmt.Errorf("model URL %q: %w", raw, err)
	}
	return Model{
		Name: raw, Repo: u.Host + "/" + strings.Join(segments[:len(segments)-1], "/"),
		File: file, Kind: "gguf", Source: "url", URL: raw,
	}, nil
}

// --- Capabilities -----------------------------------------------------------

// capabilityOrder fixes a stable, Ollama-flavoured ordering for display.
var capabilityOrder = []string{
	"completion", "chat", "tools", "thinking", "embedding", "native-run", "run", "serve",
	"cdn-map", "inspect", "prewarm", "moe", "split-gguf",
}

func orderCapabilities(set map[string]bool) []string {
	out := []string{}
	for _, c := range capabilityOrder {
		if set[c] {
			out = append(out, c)
			delete(set, c)
		}
	}
	extra := make([]string, 0, len(set))
	for c := range set {
		extra = append(extra, c)
	}
	sort.Strings(extra)
	return append(out, extra...)
}

// modelCapabilities reports what is known without touching the CDN: the
// stored (pull-derived) set when present, else the alias-level baseline.
// It never claims generation for a model whose architecture has not been
// mapped: an unpulled generic GGUF is cdn-map/inspect/prewarm only.
func modelCapabilities(m Model) []string {
	if len(m.Capabilities) > 0 {
		set := map[string]bool{}
		for _, c := range m.Capabilities {
			set[c] = true
		}
		if _, isAlias := aliases[m.Name]; isAlias {
			for _, c := range []string{"completion", "chat", "tools", "thinking", "run", "serve"} {
				set[c] = true
			}
		}
		return orderCapabilities(set)
	}
	set := map[string]bool{"cdn-map": true, "inspect": true, "prewarm": true}
	if strings.Contains(m.Kind, "moe") {
		set["moe"] = true
	}
	if isSplitGGUF(m.File) {
		set["split-gguf"] = true
	}
	if m.Runnable || m.Source == "alias" || aliases[m.Name].Name == m.Name && m.Name != "" {
		set["completion"], set["chat"], set["tools"], set["thinking"], set["run"], set["serve"] = true, true, true, true, true, true
	}
	return orderCapabilities(set)
}

// deriveCapabilities computes capabilities from the mapped tensor
// directory: tokenizer/chat template from metadata, native-run only when
// the architecture assembly accepts the layout (or a dedicated trunk
// handles it) and a tokenizer is present, prewarm only when a plan
// actually builds. Unsupported layouts (MLA, SSM, ...) are reported
// honestly: mapped and prewarmable, not generatable.
func deriveCapabilities(m Model, set *shardSet) []string {
	caps := map[string]bool{"cdn-map": true, "inspect": true}
	if set == nil || set.Merged == nil {
		return orderCapabilities(caps)
	}
	info := set.Merged
	if _, err := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1}); err == nil {
		caps["prewarm"] = true
	}
	hasTokenizer := len(info.TokenizerTokens) > 0 ||
		info.Metadata["tokenizer.ggml.model"] != ""
	arch := strings.ToLower(info.Metadata["general.architecture"])
	encoder := isEncoderArch(info)
	native := arch == "deepseek41" || arch == "qwen4exp"
	if !native && !encoder {
		_, err := parseArchConfig(info)
		native = err == nil
	}
	if native && hasTokenizer {
		caps["native-run"] = true
	}
	// Encoder models embed; they never generate, on either engine.
	if !encoder && ((native && hasTokenizer) || fallbackEligible(m)) {
		caps["completion"], caps["run"], caps["serve"] = true, true, true
		if info.Metadata["tokenizer.chat_template"] != "" || fallbackEligible(m) {
			caps["chat"] = true
		}
		caps["tools"], caps["thinking"] = true, true
	}
	// "embedding" (Ollama's capability name) only for a GGUF that
	// declares pooling AND assembles on an engine that executes it:
	// the causal generic engine, or the bert/nomic-bert encoder
	// forward (encoder.go). Claiming it for anything else would send
	// clients to an error (hashing is opt-in only, never a silent
	// fallback) believing the model semantic here. Plain chat models
	// still answer /api/embed with mean-pooled vectors, unclaimed.
	if encoder && hasTokenizer {
		if cfg, err := parseEncoderConfig(info); err == nil &&
			cfg.PoolingErr == "" && cfg.HeadBlocker == "" {
			if _, declared, perr := ggufPooling(info); perr == nil && declared {
				caps["embedding"] = true
			}
		}
	} else if native && hasTokenizer && arch != "deepseek41" && arch != "qwen4exp" {
		if pooling, declared, err := ggufPooling(info); err == nil && declared && pooling != "" {
			if _, perr := parseArchConfig(info); perr == nil {
				caps["embedding"] = true
			}
		}
	}
	if info.ExpertTensors > 0 {
		caps["moe"] = true
	}
	if set.shardCount() > 1 {
		caps["split-gguf"] = true
	}
	return orderCapabilities(caps)
}

// enrichFromMap fills kind/size/architecture/capabilities from a mapped
// shard set. Catalog values (alias size/kind) win when already known; the
// size estimate is tensor bytes + shard headers, so it tracks the real
// file size without downloading it.
func enrichFromMap(m Model, set *shardSet) Model {
	if set == nil || set.Merged == nil {
		return m
	}
	m.Architecture = set.Merged.Metadata["general.architecture"]
	// Generic models re-derive kind/size on every pull (the file behind
	// a branch can change); alias catalog values win for aliases.
	if m.Source != "alias" {
		m.Kind, m.SizeGB = "gguf", 0
	}
	if m.Kind == "" || m.Kind == "gguf" {
		if set.Merged.ExpertTensors > 0 {
			m.Kind = "moe"
		} else {
			m.Kind = "dense"
		}
	}
	if m.SizeGB <= 0 {
		var bytesTotal int64
		for _, info := range set.Shards {
			bytesTotal += info.DataStart
		}
		for _, st := range set.Tensors {
			bytesTotal += int64(tensorBytes(st.Tensor))
		}
		m.SizeGB = float64(bytesTotal) / 1e9
	}
	if m.Source == "" {
		m.Source = "huggingface"
	}
	m.Capabilities = deriveCapabilities(m, set)
	return m
}

// --- Pull: map the CDN, register the model ---------------------------------

// pullModel maps every shard header of spec from the CDN (Range reads
// only) and registers the enriched model under both the typed spec and
// its canonical name. inspect is injectable so tests never download.
func pullModel(spec string, inspect func(Model) (*shardSet, error)) (Model, *shardSet, error) {
	m, err := resolve(spec)
	if err != nil {
		return Model{}, nil, err
	}
	set, err := inspect(m)
	if err != nil {
		return Model{}, nil, fmt.Errorf("pull %s: mapping CDN headers: %w", spec, err)
	}
	m = enrichFromMap(m, set)
	// Build/refresh the persistent index from the headers pull
	// already mapped (zero extra network, best-effort: pull still
	// succeeds if the index cannot be saved).
	attachModelIndex(set)
	reg := loadRegistry()
	reg[spec] = m
	if canon := canonicalSpec(m); canon != "" && canon != spec {
		// Do not steal a name that already points at a different model.
		if existing, taken := reg[canon]; !taken ||
			(existing.Repo == m.Repo && existing.File == m.File &&
				existing.Revision == m.Revision && existing.URL == m.URL) {
			reg[canon] = m
		}
	}
	if err := saveRegistry(reg); err != nil {
		return Model{}, nil, err
	}
	// Persistent installed-model manifest: pull leaves index/cache
	// refs + digest/dates on disk so list and Ollama/DSH APIs show
	// the model without recreating index or cache metadata.
	if _, err := defaultModelStore().upsert(newModelManifestEntry(m, spec)); err != nil {
		return Model{}, nil, fmt.Errorf("pull %s: save model manifest: %w", spec, err)
	}
	return m, set, nil
}

func runPullCommand(args []string, stdout io.Writer, inspect func(Model) (*shardSet, error)) error {
	if err := requireExactArgs("lightllama pull <model|owner/repo:file.gguf|URL>", args, 1); err != nil {
		return err
	}
	spec := args[0]
	if m, err := resolve(spec); err != nil {
		return err
	} else {
		telemetrySetModel(m, "")
		telemetrySetPhase("pull")
	}
	fmt.Fprintf(stdout, "pulling manifest for %s\n", spec)
	fmt.Fprintln(stdout, "LightLlama does not download the whole model. Mapping CDN headers only...")
	// One live line while headers map (terminal only; pipes keep
	// the plain lines above/below, no \r spam).
	cdnBefore := cdnFetchMetricsSnapshot()
	pullStart := time.Now()
	live := startLiveStatus(stdout, 200*time.Millisecond, func(tick int) string {
		cdn := cdnFetchMetricsSnapshot()
		return fmt.Sprintf("%s pull %s mapping CDN headers %s elapsed %s cdn_requests=%d header_bytes=%s",
			spinner(tick), spec, progressBar(-1, 16, tick), formatElapsed(time.Since(pullStart)),
			max64(cdn.Requests-cdnBefore.Requests, 0),
			formatBytes(max64(cdn.RequestBytes-cdnBefore.RequestBytes, 0)))
	})
	m, set, err := pullModel(spec, inspect)
	live.Stop()
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "✓ pulled %s %s 100%% in %s\n", m.Name, progressBar(1, 16, 0), formatElapsed(time.Since(pullStart)))
	fmt.Fprintf(stdout, "mapped %s: shards=%d tensors=%d expert_tensors=%d header_bytes=%d architecture=%s kind=%s size≈%.3fGB\n",
		m.Name, set.shardCount(), len(set.Tensors), set.Merged.ExpertTensors,
		set.Merged.HeaderBytes, m.Architecture, m.Kind, m.SizeGB)
	fmt.Fprintf(stdout, "source=%s url=%s\n", m.Source, hfURL(m))
	fmt.Fprintf(stdout, "capabilities=%s\n", strings.Join(modelCapabilities(m), ","))
	fmt.Fprintln(stdout, set.index.summary())
	fmt.Fprintf(stdout, "weights downloaded: no (headers only; experts stream from CDN/SSD cache on demand)\n")
	fmt.Fprintf(stdout, "next: lightllama run %s\n", m.Name)
	fmt.Fprintln(stdout, "success")
	return nil
}

// showModel is the `show` / Ollama /api/show payload: the stored model
// plus its canonical spec, CDN URL, revision and capabilities, with no
// network access.
func showModel(m Model) map[string]any {
	rev := m.Revision
	if rev == "" && m.URL == "" {
		rev = "main"
	}
	return map[string]any{
		"name": m.Name, "model": m.Name, "spec": canonicalSpec(m),
		"repo": m.Repo, "file": m.File, "revision": rev, "url": hfURL(m),
		"source": m.Source, "size_gb": m.SizeGB, "kind": m.Kind,
		"runnable": m.Runnable, "architecture": m.Architecture,
		"capabilities": modelCapabilities(m),
		"details": map[string]any{
			"format": "gguf", "family": m.Architecture,
			"parameter_size": "", "quantization_level": quantizationOf(m.File),
		},
	}
}

// quantizationOf extracts a GGUF quant tag (Q4_K_M, UD-IQ1_S, ...) from a
// file name for display; "" when none is recognizable.
var quantRe = regexp.MustCompile(`(?i)(UD-)?(IQ[0-9]_[A-Z]+|Q[0-9]_[A-Z0-9_]+|BF16|F16|F32|MXFP[0-9]+)`)

func quantizationOf(file string) string {
	if match := quantRe.FindString(path.Base(file)); match != "" {
		return strings.ToUpper(match)
	}
	return ""
}

// --- HF catalog search --------------------------------------------------------

type hfSearchModel struct {
	ID          string `json:"id"`
	Downloads   int    `json:"downloads"`
	Likes       int    `json:"likes"`
	Gated       any    `json:"gated"`
	PipelineTag string `json:"pipeline_tag"`
	GGUF        struct {
		Architecture string `json:"architecture"`
		Total        int64  `json:"total"`
		Context      int64  `json:"context_length"`
	} `json:"gguf"`
	Siblings []struct {
		Filename string `json:"rfilename"`
		Size     int64  `json:"size"`
		LFS      struct {
			Size int64 `json:"size"`
		} `json:"lfs"`
	} `json:"siblings"`
}

// ggufFiles lists a repo's pullable GGUF files: split sets collapse to
// their first shard (pull expands the rest), mmproj sidecars are marked
// by omission from the head of the list, order is deterministic with
// common quants first.
func (h hfSearchModel) ggufFiles() []string {
	seen := map[string]bool{}
	var files []string
	for _, s := range h.Siblings {
		f := s.Filename
		if !strings.HasSuffix(strings.ToLower(f), ".gguf") {
			continue
		}
		if expanded, err := expandShardFiles(f); err == nil && len(expanded) > 0 {
			f = expanded[0]
		}
		if !seen[f] {
			seen[f] = true
			files = append(files, f)
		}
	}
	rank := func(f string) int {
		lower := strings.ToLower(f)
		switch {
		case strings.Contains(lower, "mmproj"):
			return 3
		case strings.Contains(lower, "q4_k_m"), strings.Contains(lower, "iq4"), strings.Contains(lower, "q5_k_m"):
			return 0
		case strings.Contains(lower, "iq1"), strings.Contains(lower, "iq2"), strings.Contains(lower, "q8"):
			return 2
		default:
			return 1
		}
	}
	sort.Slice(files, func(i, j int) bool {
		if rank(files[i]) != rank(files[j]) {
			return rank(files[i]) < rank(files[j])
		}
		return files[i] < files[j]
	})
	return files
}

// formatHFSearch renders catalog hits as pullable repo:file specs.
func formatHFSearch(models []hfSearchModel, maxFiles int) string {
	var b strings.Builder
	for _, h := range models {
		files := h.ggufFiles()
		fmt.Fprintf(&b, "%s downloads=%d gguf_files=%d\n", h.ID, h.Downloads, len(files))
		for i, f := range files {
			if i >= maxFiles {
				fmt.Fprintf(&b, "  ... +%d more (lightllama pull %s:<file.gguf>)\n", len(files)-maxFiles, h.ID)
				break
			}
			fmt.Fprintf(&b, "  lightllama pull %s:%s\n", h.ID, f)
		}
	}
	return b.String()
}

func searchHF(query string, client *http.Client) ([]hfSearchModel, error) {
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	u := "https://huggingface.co/api/models?search=" + url.QueryEscape(query) + "&filter=gguf&sort=downloads&direction=-1&limit=20&full=true"
	req, err := http.NewRequest("GET", u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "LightLlama/"+buildVersion())
	if tok := os.Getenv("HF_TOKEN"); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return nil, fmt.Errorf("huggingface search: %s %s", resp.Status, strings.TrimSpace(string(body)))
	}
	var models []hfSearchModel
	if err := json.NewDecoder(io.LimitReader(resp.Body, 32<<20)).Decode(&models); err != nil {
		return nil, fmt.Errorf("huggingface search: %w", err)
	}
	// Stage 2: exact file sizes from repo trees for top hits (listing
	// siblings carry names only). Best-effort: unknown size stays honest.
	for i := range models {
		if i >= 8 {
			break
		}
		treeURL := "https://huggingface.co/api/models/" + escapePathSegments(models[i].ID) + "/tree/main?recursive=true"
		req2, err := http.NewRequest("GET", treeURL, nil)
		if err != nil {
			continue
		}
		req2.Header.Set("User-Agent", "LightLlama/"+buildVersion())
		if tok := os.Getenv("HF_TOKEN"); tok != "" {
			req2.Header.Set("Authorization", "Bearer "+tok)
		}
		resp2, err := client.Do(req2)
		if err != nil {
			continue
		}
		var tree []struct {
			Path string `json:"path"`
			Size int64  `json:"size"`
			LFS  struct {
				Size int64 `json:"size"`
			} `json:"lfs"`
		}
		_ = json.NewDecoder(io.LimitReader(resp2.Body, 16<<20)).Decode(&tree)
		resp2.Body.Close()
		sizes := map[string]int64{}
		for _, e := range tree {
			n := e.Size
			if n == 0 {
				n = e.LFS.Size
			}
			sizes[e.Path] = n
		}
		for j := range models[i].Siblings {
			models[i].Siblings[j].Size = sizes[models[i].Siblings[j].Filename]
		}
	}
	return models, nil
}
