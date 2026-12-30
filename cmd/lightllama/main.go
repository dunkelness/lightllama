// LightLlama executable: Ollama-compatible CLI, CDN-first, HormigaAI bases.
// Objective: a real binary like Ollama, not a Python script. Models are mapped
// from CDN by HTTP Range; only runnable/cacheable chunks are stored on SSD and
// RAM is reserved for context/operations. Native engine first; llama.cpp is
// the any-size fallback within budget. Router-trace expert fetch: speed.go/prewarm.go.
package main

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Model is one catalog entry: a built-in alias, a pulled generic GGUF
// (owner/repo:file, pinned revision, or direct URL; see catalog.go) or a
// registry copy. Revision/URL/Source/Architecture/Capabilities are filled
// by pull's CDN header map; empty means "not mapped yet".
type Model struct {
	Name         string   `json:"name"`
	Repo         string   `json:"repo"`
	File         string   `json:"file"`
	SizeGB       float64  `json:"size_gb"`
	Kind         string   `json:"kind"`
	Runnable     bool     `json:"runnable"`
	Revision     string   `json:"revision,omitempty"` // "" = main
	URL          string   `json:"url,omitempty"`      // direct .gguf URL models
	Source       string   `json:"source,omitempty"`   // alias|huggingface|url
	Architecture string   `json:"architecture,omitempty"`
	Capabilities []string `json:"capabilities,omitempty"`
}

var aliases = map[string]Model{
	"qwen2.5:0.5b":        {Name: "qwen2.5:0.5b", Repo: "bartowski/Qwen2.5-0.5B-Instruct-GGUF", File: "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", SizeGB: 0.398, Kind: "dense-tiny", Runnable: true, Source: "alias"},
	"qwen3.5:4b":          {Name: "qwen3.5:4b", Repo: "unsloth/Qwen3.5-4B-GGUF", File: "Qwen3.5-4B-Q4_K_M.gguf", SizeGB: 2.741, Kind: "dense", Runnable: true, Source: "alias"},
	"qwen3.5:0.8b":        {Name: "qwen3.5:0.8b", Repo: "unsloth/Qwen3.5-0.8B-GGUF", File: "Qwen3.5-0.8B-Q4_K_M.gguf", SizeGB: 0.533, Kind: "dense", Runnable: true, Source: "alias"},
	"qwen3.5:2b":          {Name: "qwen3.5:2b", Repo: "unsloth/Qwen3.5-2B-GGUF", File: "Qwen3.5-2B-Q4_K_M.gguf", SizeGB: 1.281, Kind: "dense", Runnable: true, Source: "alias"},
	"qwen3.5:1.5b":        {Name: "qwen3.5:1.5b", Repo: "unsloth/Qwen3.5-2B-GGUF", File: "Qwen3.5-2B-Q4_K_M.gguf", SizeGB: 1.281, Kind: "dense-closest-2b", Runnable: true, Source: "alias"},
	"qwen4:35b-a3b":       {Name: "qwen4:35b-a3b", Repo: "unsloth/Qwen4-35B-A3B-GGUF", File: "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", SizeGB: 21.27, Kind: "moe", Runnable: false, Source: "alias", Architecture: "qwen4exp"},
	"qwen3:30b-a3b":       {Name: "qwen3:30b-a3b", Repo: "unsloth/Qwen3-30B-A3B-GGUF", File: "Qwen3-30B-A3B-UD-IQ1_S.gguf", SizeGB: 9.04, Kind: "moe", Runnable: false, Source: "alias", Architecture: "qwen3moe"},
	"muse-glimmer:30b":    {Name: "muse-glimmer:30b", Repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF", File: "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf", SizeGB: 10.741, Kind: "dense", Runnable: false, Source: "alias", Architecture: "glimmer"},
	"deepseek-v4.1:flash": {Name: "deepseek-v4.1:flash", Repo: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", File: "UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf", SizeGB: 232.98, Kind: "moe-huge", Runnable: false, Source: "alias", Architecture: "deepseek41"},
}

func home() string {
	if v := os.Getenv("LIGHTLLAMA_HOME"); v != "" {
		return v
	}
	h, _ := os.UserHomeDir()
	return filepath.Join(h, ".lightllama")
}

func registryPath() string { return filepath.Join(home(), "registry.json") }

func loadRegistry() map[string]Model {
	out := map[string]Model{}
	data, err := os.ReadFile(registryPath())
	if err == nil {
		var wrap struct {
			Models map[string]Model `json:"models"`
		}
		if json.Unmarshal(data, &wrap) == nil && wrap.Models != nil {
			out = wrap.Models
		}
	}
	return out
}

func loadRegistryErr() (map[string]Model, error) {
	data, err := os.ReadFile(registryPath())
	if os.IsNotExist(err) {
		return map[string]Model{}, nil
	}
	if err != nil {
		return nil, fmt.Errorf("registry: %w", err)
	}
	var wrap struct {
		Models map[string]Model `json:"models"`
	}
	if err := json.Unmarshal(data, &wrap); err != nil {
		return nil, fmt.Errorf("registry: %s is corrupt JSON: %w", registryPath(), err)
	}
	if wrap.Models == nil {
		return map[string]Model{}, nil
	}
	return wrap.Models, nil
}

// saveRegistry persists the registry atomically (temp + rename, so
// a crash or a concurrent CLI/serve write never leaves torn JSON)
// and reports failures: cp/create/pull/rm used to claim success
// even when nothing was written. A corrupt existing registry is
// never silently overwritten — that would discard every pulled
// model; the operator fixes or removes the file first.
func saveRegistry(models map[string]Model) error {
	if err := os.MkdirAll(home(), 0o755); err != nil {
		return fmt.Errorf("registry: %w", err)
	}
	if data, err := os.ReadFile(registryPath()); err == nil {
		var wrap struct {
			Models map[string]Model `json:"models"`
		}
		if json.Unmarshal(data, &wrap) != nil {
			return fmt.Errorf("registry: %s is corrupt JSON; refusing to overwrite it (fix or remove it, then retry)", registryPath())
		}
	} else if !os.IsNotExist(err) {
		return fmt.Errorf("registry: %w", err)
	}
	data, err := json.MarshalIndent(map[string]any{"models": models}, "", "  ")
	if err != nil {
		return fmt.Errorf("registry: %w", err)
	}
	tmp, err := os.CreateTemp(home(), ".registry-*.tmp")
	if err != nil {
		return fmt.Errorf("registry: %w", err)
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	// 0600: a pulled direct URL may carry a signed query string.
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return fmt.Errorf("registry: %w", err)
	}
	if _, err := tmp.Write(append(data, '\n')); err != nil {
		tmp.Close()
		return fmt.Errorf("registry: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("registry: %w", err)
	}
	if err := os.Rename(tmpName, registryPath()); err != nil {
		return fmt.Errorf("registry: %w", err)
	}
	return nil
}

// resolve accepts, in order: a registry name (pulled/copied/created), a
// built-in alias, and any generic GGUF spec (owner/repo:file.gguf,
// owner/repo@rev:file.gguf, HF resolve/blob URL, direct .gguf URL; see
// catalog.go). A generic spec resolves without network access; pull maps
// its CDN headers and registers it.
func resolve(name string) (Model, error) {
	name = strings.TrimSpace(name)
	if entries, err := storedModelEntriesErr(); err == nil {
		for _, e := range entries {
			if e.Name == name || e.Spec == name {
				m := e.Model
				m.Name = e.Name
				if len(e.Capabilities) > 0 {
					m.Capabilities = e.Capabilities
				}
				return m, nil
			}
		}
	}
	reg := loadRegistry()
	if m, ok := reg[name]; ok {
		if m.Name == "" {
			m.Name = name
		}
		return m, nil
	}
	if m, ok := aliases[name]; ok {
		return m, nil
	}
	if m, generic, err := parseModelSpec(name); generic {
		if err != nil {
			return Model{}, err
		}
		return m, nil
	}
	// Clear error: name what was asked for, what exists, and the next
	// command. Callers must not ignore this error — a zero Model used
	// to surface later as the cryptic "empty GGUF file name".
	known := make([]string, 0, len(aliases)+len(reg))
	for n := range aliases {
		known = append(known, n)
	}
	for n := range reg {
		if _, ok := aliases[n]; !ok {
			known = append(known, n)
		}
	}
	sort.Strings(known)
	return Model{}, fmt.Errorf("model '%s' not found (known models: %s). Try: lightllama list --remote, or any GGUF: lightllama pull owner/repo:file.gguf", name, strings.Join(known, ", "))
}

// requireArgs is the no-panic guard for commands that index args[0..]:
// missing arguments are a usage error, never an index panic.
func requireArgs(usage string, args []string, n int) error {
	if len(args) < n {
		return fmt.Errorf("usage: %s", usage)
	}
	return nil
}

// requireModelArg validates args[0] exists and resolves to a known
// model, returning the clear resolve error for unknown names.
func requireModelArg(usage string, args []string) (Model, error) {
	if err := requireArgs(usage, args, 1); err != nil {
		return Model{}, err
	}
	return resolve(args[0])
}

// requireExactArgs rejects extra positional arguments instead of
// silently ignoring them (a typo'd second model used to be dropped).
func requireExactArgs(usage string, args []string, n int) error {
	if len(args) != n {
		return fmt.Errorf("usage: %s", usage)
	}
	return nil
}

// removeModel deletes a pulled/created model from the registry. A
// name that was never pulled (or is a typo) is an error, not a
// silent "deleted" success.
func removeModel(name string) error {
	reg := loadRegistry()
	_, inReg := reg[name]
	entry, inManifest, _ := defaultModelStore().load(name)
	if !inReg && !inManifest {
		// Canonical-spec key may be the only registry trace.
		for k, m := range reg {
			if m.Name == name {
				inReg = true
				break
			}
			_ = k
		}
	}
	if !inReg && !inManifest {
		return fmt.Errorf("model '%s' not found (not pulled; try: lightllama list)", name)
	}
	// Delete typed + canonical registry keys for this installed name,
	// otherwise storedModelEntries re-migrates the survivor and the
	// model resurrects in list/tags/models. A cp under another name
	// (m.Name != name) is a different installed model and stays.
	for k, m := range reg {
		if k == name || (inManifest && k == entry.Spec) || m.Name == name {
			delete(reg, k)
		}
	}
	if err := saveRegistry(reg); err != nil {
		return err
	}
	_, _, err := defaultModelStore().remove(name)
	return err
}

// parseCreateArgs parses `create <name> [-f Modelfile]`: unknown
// flags, a missing -f value and extra positionals are errors rather
// than being silently ignored.
func parseCreateArgs(args []string) (name, modelfile string, err error) {
	if err := requireArgs("lightllama create <name> [-f Modelfile]", args, 1); err != nil {
		return "", "", err
	}
	name = args[0]
	for i := 1; i < len(args); i++ {
		switch args[i] {
		case "-f", "--file":
			if i+1 >= len(args) {
				return "", "", fmt.Errorf("usage: lightllama create <name> [-f Modelfile] (%s needs a value)", args[i])
			}
			i++
			modelfile = args[i]
		default:
			return "", "", fmt.Errorf("usage: lightllama create <name> [-f Modelfile] (unexpected %q)", args[i])
		}
	}
	return name, modelfile, nil
}

// validateNewModelName rejects names cp/create must not register:
// a built-in alias or a generic GGUF spec would shadow resolve()
// and silently mislabel another model under that name; whitespace
// or a leading dash makes the name unaddressable from the CLI.
func validateNewModelName(name string) error {
	if name == "" || strings.HasPrefix(name, "-") ||
		strings.ContainsAny(name, " \t\r\n") {
		return fmt.Errorf("model name %q invalid, want a single token without spaces", name)
	}
	if _, ok := aliases[name]; ok {
		return fmt.Errorf("model name %q is a built-in alias; choose another name (registering it would shadow the alias)", name)
	}
	if _, generic, _ := parseModelSpec(name); generic {
		return fmt.Errorf("model name %q looks like a generic GGUF spec; choose a plain name (registering it would shadow that spec)", name)
	}
	return nil
}

// copyModel implements `cp <model> <new-name>`.
func copyModel(src, dst string) error {
	if err := validateNewModelName(dst); err != nil {
		return err
	}
	if src == dst {
		return fmt.Errorf("cp: source and destination are the same model %q", src)
	}
	m, err := resolve(src)
	if err != nil {
		return err
	}
	m.Name = dst
	reg := loadRegistry()
	reg[dst] = m
	if err := saveRegistry(reg); err != nil {
		return err
	}
	_, err = defaultModelStore().upsert(newModelManifestEntry(m, canonicalSpec(m)))
	return err
}

// parseModelfile extracts the FROM model. Only FROM is supported:
// any other directive (SYSTEM, PARAMETER, TEMPLATE, ...) is an
// explicit error instead of being silently ignored behind a
// "success" that registered a plain alias copy.
func parseModelfile(data []byte) (string, error) {
	source := ""
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		directive := strings.ToUpper(fields[0])
		if directive != "FROM" {
			return "", fmt.Errorf("Modelfile directive %s not supported yet (only FROM); refusing to silently ignore it", directive)
		}
		if len(fields) != 2 {
			return "", fmt.Errorf("Modelfile FROM wants exactly one model, got %q", line)
		}
		source = strings.Trim(fields[1], "\"'")
	}
	if source == "" {
		return "", fmt.Errorf("Modelfile has no FROM line")
	}
	return source, nil
}

// createModel implements `create <name> [-f Modelfile]`. Without a
// Modelfile it registers the smallest alias under the new name.
func createModel(name, modelfile string) error {
	if err := validateNewModelName(name); err != nil {
		return err
	}
	source := "qwen2.5:0.5b"
	if modelfile != "" {
		data, err := os.ReadFile(modelfile)
		if err != nil {
			return err
		}
		if source, err = parseModelfile(data); err != nil {
			return err
		}
	}
	m, err := resolve(source)
	if err != nil {
		return err
	}
	m.Name = name
	reg := loadRegistry()
	reg[name] = m
	if err := saveRegistry(reg); err != nil {
		return err
	}
	_, err = defaultModelStore().upsert(newModelManifestEntry(m, canonicalSpec(m)))
	return err
}

// parseNonNegIntArg parses an optional positional integer argument,
// surfacing typos instead of silently falling back to the default.
func parseNonNegIntArg(usage, what, s string) (int, error) {
	n, err := strconv.Atoi(s)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("usage: %s (%s %q, want an integer >= 0)", usage, what, s)
	}
	return n, nil
}

// parseContentRange parses a 206 Content-Range header
// ("bytes <start>-<end>/<total>", total may be "*"). ok=false when the
// header is absent or malformed; total=-1 when the server hides it.
// Strict on purpose: digits only, no sign, no inner whitespace, no
// trailing junk. This header is the only proof the body is the span
// that was asked for, so a lax parse ("bytes +0 - 9 / 100") must not
// turn a misrouted or corrupted response into accepted weights.
func parseContentRange(h string) (start, end, total int64, ok bool) {
	h = strings.TrimSpace(h)
	if len(h) < len("bytes ") || !strings.EqualFold(h[:len("bytes ")], "bytes ") {
		return 0, 0, 0, false
	}
	span, totalStr, found := strings.Cut(h[len("bytes "):], "/")
	if !found {
		return 0, 0, 0, false
	}
	startStr, endStr, found := strings.Cut(span, "-")
	if !found {
		return 0, 0, 0, false
	}
	digits := func(s string) (int64, bool) {
		if s == "" {
			return 0, false
		}
		for i := 0; i < len(s); i++ {
			if s[i] < '0' || s[i] > '9' {
				return 0, false
			}
		}
		n, err := strconv.ParseInt(s, 10, 64)
		return n, err == nil
	}
	if start, ok = digits(startStr); !ok {
		return 0, 0, 0, false
	}
	if end, ok = digits(endStr); !ok {
		return 0, 0, 0, false
	}
	total = -1
	if totalStr != "*" {
		if total, ok = digits(totalStr); !ok {
			return 0, 0, 0, false
		}
	}
	if end < start || (total >= 0 && end >= total) {
		return 0, 0, 0, false
	}
	return start, end, total, true
}

// parseUnsatisfiedContentRange parses a 416 Content-Range
// ("bytes */<total>"), the one form parseContentRange rejects.
func parseUnsatisfiedContentRange(h string) (total int64, ok bool) {
	rest, found := strings.CutPrefix(strings.TrimSpace(h), "bytes */")
	if !found || rest == "" {
		return 0, false
	}
	for i := 0; i < len(rest); i++ {
		if rest[i] < '0' || rest[i] > '9' {
			return 0, false
		}
	}
	total, err := strconv.ParseInt(rest, 10, 64)
	return total, err == nil
}

// rangeValidator is what one URL's representation identified itself
// as: a strong ETag and/or a Last-Modified date. It is sent back as
// If-Range on later Range requests to the same URL, so a file that
// changed behind a mutable URL (HF "main", a re-uploaded direct URL)
// between header mapping and weight fetch — or between subranges of
// one tensor — answers 200 instead of silently mixing two versions'
// bytes at offsets computed from the first. Weak ETags are never
// used: If-Range comparison is strong, a weak tag never matches and
// would turn every fetch into a 200.
type rangeValidator struct{ etag, lastModified string }

func (v rangeValidator) ifRange() string {
	if v.etag != "" {
		return v.etag
	}
	return v.lastModified
}

func responseValidator(h http.Header) rangeValidator {
	var v rangeValidator
	if e := strings.TrimSpace(h.Get("ETag")); e != "" && !strings.HasPrefix(e, "W/") {
		v.etag = e
	}
	v.lastModified = strings.TrimSpace(h.Get("Last-Modified"))
	return v
}

var rangeValidators = struct {
	sync.Mutex
	byURL map[string]rangeValidator
}{byURL: map[string]rangeValidator{}}

func rangeValidatorFor(rawURL string) rangeValidator {
	rangeValidators.Lock()
	defer rangeValidators.Unlock()
	return rangeValidators.byURL[rawURL]
}

// learnRangeValidator merges v into the validator known for rawURL.
// It reports false when v contradicts what was already known (same
// field, different value): those bytes belong to another version of
// the file than the offsets were computed from, and must not be
// returned as weights. Fields only one side carries merge silently
// (a CDN may send ETag on one hop and only Last-Modified on another).
func learnRangeValidator(rawURL string, v rangeValidator) bool {
	if v.etag == "" && v.lastModified == "" {
		return true
	}
	rangeValidators.Lock()
	defer rangeValidators.Unlock()
	old, known := rangeValidators.byURL[rawURL]
	if known && ((old.etag != "" && v.etag != "" && old.etag != v.etag) ||
		(old.lastModified != "" && v.lastModified != "" && old.lastModified != v.lastModified)) {
		return false
	}
	if v.etag != "" {
		old.etag = v.etag
	}
	if v.lastModified != "" {
		old.lastModified = v.lastModified
	}
	if !known && len(rangeValidators.byURL) >= 1024 {
		clear(rangeValidators.byURL) // bound growth; relearned on next fetch
	}
	rangeValidators.byURL[rawURL] = old
	return true
}

// fetchRange pulls one HTTP Range slice from the CDN. Expert/router fetch
// during decode depends on this, so transient EOF/5xx/429 are retried with
// backoff and short reads are errors, never silently truncated weights.
// The one legitimate short read is EOF: when the requested span runs past
// the end of the file, a correct CDN answers 206 with only the bytes up
// to EOF and a Content-Range ending at total-1. That case must return
// the short slice, not an error — split-GGUF shard 1 of
// DeepSeek-V4.1-Flash is a 5,782,365-byte header-only file, so the second
// 4MiB header Range legitimately returns 1,588,061 bytes; rejecting it
// truncated tokenizer.ggml.merges at the 4MiB boundary. Callers that
// need an exact length (expert slices, tensor loads) already enforce it
// via cacheChunkSized, so an EOF-short slice can never pass as weights.
// cdnClient is shared by every Range fetch. The default transport
// keeps only 2 idle connections per host, so 16 concurrent subrange
// fetches against one CDN host paid a fresh TCP+TLS handshake for
// almost every slice; the pool here matches the fetch concurrency.
var cdnClient = &http.Client{
	Timeout: 120 * time.Second,
	Transport: &http.Transport{
		Proxy: http.ProxyFromEnvironment,
		DialContext: (&net.Dialer{
			Timeout:   30 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          64,
		MaxIdleConnsPerHost:   32,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: time.Second,
	},
}

func fetchRange(rawURL string, start, length int64) ([]byte, error) {
	if start < 0 || length <= 0 {
		return nil, fmt.Errorf("CDN range fetch: length %d at %d", length, start)
	}
	buf := make([]byte, length)
	n, err := fetchRangeInto(rawURL, start, buf)
	if err != nil {
		return nil, err
	}
	return buf[:n], nil
}

// fetchRangeInto is fetchRange into a caller-owned buffer (the
// parallel subrange path assembles in place instead of allocating
// per subrange and copying). Returns bytes read: len(buf), or fewer
// only for the proven-EOF short read described above. Every attempt
// holds one rangeFetchSem slot (loader.go), so total concurrent CDN
// requests stay bounded no matter which caller path — demand,
// prefetch, prewarm — issued them; backoff sleeps hold no slot.
func fetchRangeInto(rawURL string, start int64, buf []byte) (int, error) {
	length := int64(len(buf))
	if start < 0 || length == 0 || start > math.MaxInt64-(length-1) {
		return 0, fmt.Errorf("CDN range fetch: invalid span start=%d length=%d", start, length)
	}
	var lastErr error
	for attempt := 0; attempt < 3; attempt++ {
		if attempt > 0 {
			time.Sleep(time.Duration(attempt) * 500 * time.Millisecond)
		}
		req, err := http.NewRequest("GET", rawURL, nil)
		if err != nil {
			return 0, err
		}
		req.Header.Set("User-Agent", "LightLlama/"+buildVersion())
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", start, start+length-1))
		// If-Range with the validator this URL identified itself by
		// earlier in the process (see rangeValidator): a changed file
		// answers 200, handled below as a hard error, instead of
		// serving new-version bytes at old-version offsets.
		if v := rangeValidatorFor(rawURL).ifRange(); v != "" {
			req.Header.Set("If-Range", v)
		}
		rangeFetchSem <- struct{}{}
		resp, err := cdnClient.Do(req)
		if err != nil {
			<-rangeFetchSem
			lastErr = err
			continue
		}
		if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500 {
			lastErr = fmt.Errorf("CDN range fetch status=%s", resp.Status)
			retryAfter := resp.Header.Get("Retry-After")
			resp.Body.Close()
			<-rangeFetchSem
			// Honour Retry-After (seconds form) up to a cap instead
			// of hammering a rate-limiting CDN on the fixed backoff.
			if secs, err := strconv.Atoi(strings.TrimSpace(retryAfter)); err == nil && secs > 0 {
				if secs > 5 {
					secs = 5
				}
				time.Sleep(time.Duration(secs) * time.Second)
			}
			continue
		}
		if resp.StatusCode != http.StatusPartialContent {
			status := resp.Status
			changed := resp.StatusCode == http.StatusOK && req.Header.Get("If-Range") != ""
			resp.Body.Close()
			<-rangeFetchSem
			if changed {
				return 0, fmt.Errorf("CDN did not honor HTTP Range; status=%s (If-Range validator mismatch: file changed behind %s, refusing to mix versions)", status, rawURL)
			}
			return 0, fmt.Errorf("CDN did not honor HTTP Range; status=%s", status)
		}
		// Exactness gate, checked before the body is trusted: the
		// 206 must carry a Content-Range starting exactly where we
		// asked and spanning either the whole request or a proven
		// EOF tail (span ends at total-1). A full-length body under
		// a wrong Content-Range is another span's bytes, not the
		// requested weights; a longer span must not be silently
		// truncated into buf. Content-Length, when sent, must
		// agree with the span. The response validator must not
		// contradict the version earlier fetches saw.
		contentRange := resp.Header.Get("Content-Range")
		crStart, crEnd, crTotal, crOK := parseContentRange(contentRange)
		span := int64(-1)
		if crOK && crStart == start && crEnd-crStart < length {
			span = crEnd - crStart + 1
		}
		exact := span > 0 && (span == length || (crTotal > 0 && crEnd == crTotal-1)) &&
			(resp.ContentLength < 0 || resp.ContentLength == span)
		if exact && !learnRangeValidator(rawURL, responseValidator(resp.Header)) {
			exact = false
			lastErr = fmt.Errorf("CDN range fetch: validator changed behind %s (ETag/Last-Modified mismatch at bytes=%d-%d, refusing to mix versions)", rawURL, start, start+length-1)
		}
		if !exact {
			if lastErr == nil || !strings.Contains(lastErr.Error(), "validator changed") {
				lastErr = fmt.Errorf("CDN range fetch short read: Content-Range %q (Content-Length %d) does not exactly cover bytes=%d-%d", contentRange, resp.ContentLength, start, start+length-1)
			}
			resp.Body.Close()
			<-rangeFetchSem
			continue
		}
		n, rerr := io.ReadFull(resp.Body, buf[:span])
		if int64(n) == span && resp.ContentLength < 0 {
			// No Content-Length to delimit the message: one extra
			// byte would prove the body is longer than the span it
			// claims. (With a Content-Length equal to the span the
			// transport already guarantees this.)
			var extra [1]byte
			for tries := 0; tries < 3; tries++ {
				m, err := resp.Body.Read(extra[:])
				if m > 0 {
					rerr = fmt.Errorf("body longer than Content-Range %q", contentRange)
					n = 0
					break
				}
				if err != nil {
					break // EOF: message ended exactly at the span
				}
			}
		}
		resp.Body.Close()
		<-rangeFetchSem
		if int64(n) == span {
			return n, nil
		}
		if rerr != nil && rerr != io.ErrUnexpectedEOF && rerr != io.EOF &&
			!strings.Contains(rerr.Error(), "longer than Content-Range") {
			lastErr = rerr
			continue
		}
		lastErr = fmt.Errorf("CDN range fetch short read: %d of %d bytes at %d (Content-Range %q)", n, length, start, contentRange)
		continue
	}
	return 0, fmt.Errorf("CDN range fetch bytes=%d-%d failed after retries: %w", start, start+length-1, lastErr)
}

func remoteHeader(m Model) (int, string, error) {
	total := 0
	magic := ""
	for i := 0; i < 16; i++ {
		chunk, err := fetchRange(hfURL(m), int64(i*1024*1024), 1024*1024)
		if err != nil {
			if i == 0 {
				return 0, "", err
			}
			break
		}
		if i == 0 && len(chunk) >= 4 {
			magic = string(chunk[:4])
		}
		total += len(chunk)
	}
	if magic != "GGUF" {
		return total, magic, fmt.Errorf("%s: not a GGUF file (magic %q)", hfURL(m), magic)
	}
	return total, magic, nil
}

// download fetches rawURL to dest, resuming a leftover .part with a
// Range request. Resume is version-checked: the validator (strong
// ETag, else Last-Modified) the partial bytes came from is kept in a
// .part.validator sidecar and sent as If-Range, so a file changed
// since the partial download answers 200 and is rewritten whole
// instead of appending new-version bytes to an old-version prefix.
// A 206 resume must carry a Content-Range starting exactly at the
// resume offset; anything else discards the partial and restarts
// once, rather than appending at a wrong offset. A .part left by a
// version without the sidecar resumes on the exact Content-Range
// check alone (no validator was recorded for it).
func download(rawURL, dest string) error {
	return downloadAttempt(rawURL, dest, true)
}

func downloadAttempt(rawURL, dest string, mayRestart bool) error {
	if st, err := os.Stat(dest); err == nil && st.Size() > 4 {
		if !strings.HasSuffix(strings.ToLower(dest), ".gguf") {
			// Non-GGUF payload (llama.cpp release archive): an
			// existing file is the cached download. The GGUF magic
			// check below used to delete it and re-download every
			// run. A corrupt archive fails at extraction, where
			// ensureLlamaCLI removes it and retries the download.
			return nil
		}
		f, e := os.Open(dest)
		if e == nil {
			magic := make([]byte, 4)
			_, e = f.Read(magic)
			f.Close()
			if e == nil && string(magic) == "GGUF" {
				return nil
			}
		}
		_ = os.Remove(dest)
	}
	_ = os.MkdirAll(filepath.Dir(dest), 0o700)
	tmp := dest + ".part"
	validatorPath := tmp + ".validator"
	var offset int64
	if st, err := os.Stat(tmp); err == nil {
		offset = st.Size()
	}
	req, err := http.NewRequest("GET", rawURL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "LightLlama/"+buildVersion())
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
		if v, err := os.ReadFile(validatorPath); err == nil {
			if v = []byte(strings.TrimSpace(string(v))); len(v) > 0 {
				req.Header.Set("If-Range", string(v))
			}
		}
	}
	client := &http.Client{Timeout: 0}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	restart := func(why string) error {
		resp.Body.Close()
		_ = os.Remove(tmp)
		_ = os.Remove(validatorPath)
		if !mayRestart {
			return fmt.Errorf("download %s: %s", rawURL, why)
		}
		return downloadAttempt(rawURL, dest, false)
	}
	if offset > 0 && resp.StatusCode == http.StatusRequestedRangeNotSatisfiable {
		// The partial is already the whole file (crash between copy
		// and rename), or it is longer than the current file and
		// cannot be a prefix of it.
		if total, ok := parseUnsatisfiedContentRange(resp.Header.Get("Content-Range")); ok && total == offset {
			resp.Body.Close()
			_ = os.Remove(validatorPath)
			return os.Rename(tmp, dest)
		}
		return restart(fmt.Sprintf("resume offset %d not satisfiable (%s)", offset, resp.Header.Get("Content-Range")))
	}
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusPartialContent {
		return fmt.Errorf("download failed: %s", resp.Status)
	}
	appendResume := false
	want := resp.ContentLength // -1 when the server does not say
	if resp.StatusCode == http.StatusPartialContent {
		crStart, crEnd, _, ok := parseContentRange(resp.Header.Get("Content-Range"))
		span := int64(-1)
		if ok {
			span = crEnd - crStart + 1
		}
		if !ok || crStart != offset || span <= 0 || (want >= 0 && want != span) {
			return restart(fmt.Sprintf("Content-Range %q does not start at resume offset %d", resp.Header.Get("Content-Range"), offset))
		}
		want = span
		appendResume = offset > 0
	}
	// Record the validator these bytes belong to before copying, so
	// an interrupted copy can resume version-checked. Best effort:
	// without it the exact Content-Range check above still applies.
	if v := responseValidator(resp.Header).ifRange(); v != "" {
		_ = os.WriteFile(validatorPath, []byte(v+"\n"), 0o600)
	} else {
		_ = os.Remove(validatorPath)
	}
	flags := os.O_CREATE | os.O_WRONLY
	if appendResume {
		flags |= os.O_APPEND
	} else {
		flags |= os.O_TRUNC
	}
	out, err := os.OpenFile(tmp, flags, 0o600)
	if err != nil {
		return err
	}
	copied, err := io.Copy(out, resp.Body)
	_ = out.Close()
	if err != nil {
		return err // .part + validator stay for a checked resume
	}
	if want >= 0 && copied != want {
		return fmt.Errorf("download %s: short read %d of %d bytes (partial kept for resume)", rawURL, copied, want)
	}
	if err := os.Rename(tmp, dest); err != nil {
		return err
	}
	_ = os.Remove(validatorPath)
	return nil
}

func ensureLlamaCLI() (string, error) {
	if p, err := exec.LookPath("llama-cli"); err == nil {
		return p, nil
	}
	vendor := filepath.Join(home(), "vendor")
	found := ""
	_ = filepath.Walk(vendor, func(path string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() && strings.HasPrefix(info.Name(), "llama-cli") {
			found = path
		}
		return nil
	})
	if found != "" {
		return found, nil
	}
	// Cached release archive but no extracted binary (isolated HOME
	// with a symlinked/copied vendor dir, or an interrupted extract):
	// unpack locally instead of hitting the network again.
	if archive := cachedLlamaArchive(vendor); archive != "" {
		if err := extractLlamaArchive(archive, vendor); err == nil {
			if p := findLlamaCLI(vendor); p != "" {
				return p, nil
			}
		} else {
			_ = os.Remove(archive) // corrupt/truncated: re-download below
		}
	}
	if err := downloadLlama(vendor); err != nil {
		return "", err
	}
	found = ""
	_ = filepath.Walk(vendor, func(path string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() && strings.HasPrefix(info.Name(), "llama-cli") {
			found = path
			_ = os.Chmod(path, 0o755)
		}
		return nil
	})
	if found != "" {
		return found, nil
	}
	return "", fmt.Errorf("llama-cli download did not produce a binary")
}

// findLlamaCLI locates an extracted llama-cli under vendor, or "".
func findLlamaCLI(vendor string) string {
	found := ""
	_ = filepath.Walk(vendor, func(path string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() && strings.HasPrefix(info.Name(), "llama-cli") {
			found = path
		}
		return nil
	})
	if found != "" {
		_ = os.Chmod(found, 0o755)
	}
	return found
}

// cachedLlamaArchive returns a previously downloaded llama.cpp
// release archive in vendor, or "".
func cachedLlamaArchive(vendor string) string {
	entries, err := os.ReadDir(vendor)
	if err != nil {
		return ""
	}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasPrefix(name, "llama-") {
			continue
		}
		if strings.HasSuffix(name, ".tar.gz") || strings.HasSuffix(name, ".zip") {
			if st, err := e.Info(); err == nil && st.Size() > 4 {
				return filepath.Join(vendor, name)
			}
		}
	}
	return ""
}

func extractLlamaArchive(archive, vendor string) error {
	if strings.HasSuffix(archive, ".zip") {
		return unzip(archive, vendor)
	}
	return untarGz(archive, vendor)
}

func runModel(m Model, prompt string) (string, error) {
	if !fallbackEligible(m) {
		if coli := os.Getenv("COLI_BIN"); coli != "" && os.Getenv("COLI_MODEL") != "" {
			if want := os.Getenv("COLI_MODEL_NAME"); want != "" && want != m.Name {
				return "", fmt.Errorf("fallback: Colibri is configured for %s, not %s; refusing to answer with another model", want, m.Name)
			}
			cmd := exec.Command(coli, "chat", "--model", os.Getenv("COLI_MODEL"))
			cmd.Stdin = strings.NewReader(prompt + "\n/bye\n")
			var out bytes.Buffer
			cmd.Stdout = &out
			if err := cmd.Run(); err != nil {
				return "", fmt.Errorf("fallback: Colibri failed: %w", err)
			}
			if strings.TrimSpace(out.String()) == "" {
				return "", fmt.Errorf("fallback: Colibri produced no output")
			}
			return strings.TrimSpace(out.String()), nil
		}
		return "", fallbackUnavailableError(m)
	}
	files, err := expandShardFiles(m.File)
	if err != nil {
		return "", err
	}
	if len(files) == 0 {
		files = []string{m.File}
	}
	dir := filepath.Join(home(), "models", fallbackModelDir(m))
	if len(files) == 1 {
		legacy := filepath.Join(home(), "models", filepath.Base(files[0]))
		if st, err := os.Stat(legacy); err == nil && st.Size() > 4 {
			dir = filepath.Join(home(), "models")
		}
	}
	// Persistent index, best-effort and offline-safe: reuse the
	// saved index, or build it from local files only. Never adds
	// network to the fallback path (index_wiring.go).
	ensureIndexBestEffort(m)
	for _, file := range files {
		shard := m
		shard.File = file
		dest := filepath.Join(dir, filepath.Base(file))
		if local, ok := localModelPath(shard); ok {
			techLogf("fallback: reusing local %s (no download)\n", local)
		} else {
			fmt.Fprintf(os.Stderr, "fallback: downloading %s (%.3f GB total model, budget %.1f GB) to %s\n", file, m.SizeGB, fallbackMaxGB(), dir)
		}
		if err := download(hfURL(shard), dest); err != nil {
			return "", err
		}
	}
	// Files are local now (reused or just downloaded): build the
	// index from their headers if it was missing, still zero
	// extra network, so the next native run/serve starts indexed.
	ensureIndexBestEffort(m)
	modelPath := filepath.Join(dir, filepath.Base(files[0]))
	cli, err := ensureLlamaCLI()
	if err != nil {
		return "", err
	}
	ngl := "0"
	if runtime.GOOS == "darwin" {
		ngl = "99"
	}
	plan := autoContextPlan(m, prompt, 0)
	ctx := fmt.Sprint(plan.ContextTokens)
	args := []string{"-m", modelPath, "-p", prompt, "-n", fmt.Sprint(maxNewFromEnv(128)), "-c", ctx, "-ngl", ngl, "--no-display-prompt", "--single-turn", "--flash-attn", "on", "--cache-type-k", plan.KVType, "--cache-type-v", plan.KVType}
	args = append(args, llamaSamplerArgs(samplerFromEnv())...)
	cmd := exec.Command(cli, args...)
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("%s", out.String())
	}
	text := out.String()
	recordLlamaTiming(text) // chat /stats: llama.cpp's own tok/s footer
	if idx := strings.LastIndex(text, "\n> "); idx >= 0 {
		text = text[idx+3:]
		if nl := strings.Index(text, "\n"); nl >= 0 {
			text = text[nl+1:]
		}
	}
	if idx := strings.Index(text, "[ Prompt:"); idx >= 0 {
		text = text[:idx]
	}
	answer := strings.TrimSpace(text)
	remember("user", prompt)
	remember("assistant", answer)
	return answer, nil
}

// nativeDecodeFunc is nativeDecode's signature; handlers take it as a
// parameter so CLI validation/context wiring is testable without a model.
type nativeDecodeFunc func(m Model, prompt string, maxNew int, plan ContextPlan) (string, error)

func maxNewFromEnv(def int) int {
	if v := os.Getenv("LIGHTLLAMA_MAX_NEW"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}
	return def
}

// nativeRunModel prints the context plan and passes that exact plan to
// the native decoder, which applies it to the KV cache (decode.go):
// the printed context/kv are the applied ones, not just a report.
func nativeRunModel(label string, m Model, prompt string, maxNew int, out io.Writer, decode nativeDecodeFunc) error {
	plan := autoContextPlan(m, prompt, 0)
	fmt.Fprintf(out, "%s model=%s context=%d kv=%s strategy=%s\n", label, m.Name, plan.ContextTokens, plan.KVType, plan.Strategy)
	text, err := decode(m, prompt, maxNew, plan)
	if err != nil {
		return err
	}
	fmt.Fprintln(out, text)
	remember("user", prompt)
	remember("assistant", text)
	return nil
}

const nativeRunUsage = "lightllama native-run <model> <prompt...>"

// runNativeRun implements `lightllama native-run <model> <prompt...>`.
// No args / unknown model are clear errors, never panics or a zero
// Model reaching the GGUF mapper.
func runNativeRun(args []string, out io.Writer, decode nativeDecodeFunc) error {
	if err := requireArgs(nativeRunUsage, args, 2); err != nil {
		return err
	}
	m, err := resolve(args[0])
	if err != nil {
		return err
	}
	return nativeRunModel("native-run", m, strings.Join(args[1:], " "), maxNewFromEnv(128), out, decode)
}

const helloUsage = "lightllama hello [model] [prompt...]"

// runHello implements `lightllama hello [model] [prompt...]`: the
// hello-world smoke test. Defaults to the smallest model and the
// prompt "hello"; an explicit model must resolve, so
// `hello no-existe` fails clearly instead of generating nothing.
func runHello(args []string, out io.Writer, decode nativeDecodeFunc) error {
	name, prompt := "qwen2.5:0.5b", "hello"
	if len(args) > 0 {
		name = args[0]
	}
	if len(args) > 1 {
		prompt = strings.Join(args[1:], " ")
	}
	m, err := resolve(name)
	if err != nil {
		return fmt.Errorf("%w\nusage: %s", err, helloUsage)
	}
	return nativeRunModel("hello", m, prompt, maxNewFromEnv(32), out, decode)
}

func usage() { usageTo(os.Stdout) }

func usageTo(w io.Writer) {
	fmt.Fprintln(w, "Usage: lightllama [command]")
	fmt.Fprintln(w, "Commands: run chat web list pull show rm cp create serve ps stop top search analyze fit capabilities fetch-experts engine inspect index index-bundle cache prewarm plan bench selftest context load-test fetch-decode memory compact search-memory native index-project project-search context-auto agent write-file doctor gpu-selftest arch-map native-run hello hello-compare tokenize metrics validate benchmark benchtest mlx update version")
	fmt.Fprintln(w, "Chat: lightllama run [--verbose|--debug] <model> [prompt...]  (clean replies + one live status line on stderr: phase/bar/layer/experts/chunk/cache/CDN/elapsed/ETA/tok/s; agent tools show leyendo/escribiendo/buscando fichero+ruta or ejecutando comando exacto (truncado seguro) with tool/cwd/elapsed/PID/exit, LIGHTLLAMA_STATUS=0 disables; in the REPL /debug toggles technical logs + per-reply stats, /stats shows TTFT, tok/s, tokens, RAM, network/SSD/compute split, CDN/cache, experts, engine, context/KV; LIGHTLLAMA_ENGINE=native|llama|mlx)")
	fmt.Fprintln(w, "Web: lightllama --web [model] | lightllama run <model> --web | lightllama chat <model> --web (local browser chat, projects, models and live telemetry)")
	fmt.Fprintln(w, "Top: lightllama top [--once] [--json] [--interval 1s] [--pid N] [--width N] [--no-color]  (htop-like live view from another terminal: per-core CPU bars (Linux), RAM/swap/disk/CDN/SSD bars, sessions, model/phase/layer/token/experts, current activity (agent tool file/command/cwd/elapsed/PID/exit, chunk/expert/CDN), queues, predictor, index, ETA; keys q/r/p/?/+/-/n/N; LIGHTLLAMA_TOP=0 disables publishing)")
	fmt.Fprintln(w, "Agent: lightllama agent <model> [--files <dir>] [--permission ask|auto|full] [prompt...]  (terminal agent, no DSH: model tools list/read/search/write/edit/shell over the granted dir; in run REPL /files:<dir> [task], /permission, /agent; progress+TTFT on stderr)")
	fmt.Fprintln(w, "Cache: lightllama cache | lightllama cache prune [--free 5GB] [--yes] | lightllama cache clean [--yes]  (prune/clean are dry-run without --yes; cache budget folds in free disk + reserve)")
}

func main() {
	if len(os.Args) < 2 {
		fmt.Println("LightLlama — Ollama-compatible, CDN-first, native dense/MoE engine")
		fmt.Println("Quickstart:")
		fmt.Println("  lightllama doctor")
		fmt.Println("  lightllama search qwen3")
		fmt.Println("  lightllama analyze qwen4:35b-a3b")
		fmt.Println("  lightllama run qwen2.5:0.5b \"Hola en una frase\"")
		fmt.Println("  lightllama serve   # Ollama/OpenAI APIs on http://127.0.0.1:11434")
		fmt.Println("  lightllama top     # live view of a running run/serve, from another terminal")
		fmt.Println("All commands: lightllama help")
		return
	}
	cmd := os.Args[1]
	args := os.Args[2:]
	if cmd == "chat" {cmd="run"}
	if cmd == "--web" {cmd="web"}
	if cmd == "--help" || cmd == "-h" || cmd == "help" {
		usage()
		return
	}
	// `prewarm --help` has its own detailed help; every other
	// command's leading --help/-h shows the general usage.
	if len(args) > 0 && (args[0] == "--help" || args[0] == "-h") &&
		cmd != "prewarm" && cmd != "warm-cache" && cmd != "benchmark" && cmd != "benchtest" && cmd != "metrics" && cmd != "index" && cmd != "index-bundle" && cmd != "update" && cmd != "cache" && cmd != "top" {
		usage()
		return
	}
	// Live telemetry for `lightllama top` in another terminal
	// (top.go/activity.go): long-running commands publish a
	// snapshot (counters + current activity) once a second;
	// short commands never do.
	telemetryCmd:=cmd
	if cmd=="web" {telemetryCmd="serve"}
	defer startTelemetryPublisher(telemetryCmd)()
	defer gpuStatsOnExit()
	switch cmd {
	case "--version", "-v", "version":
		must(requireExactArgs("lightllama version", args, 0))
		fmt.Println("lightllama version is", buildVersion())
	case "update", "upgrade", "self-update":
		must(runUpdateCommand(args, os.Stdout))
	case "list":
		if len(args) > 1 || (len(args) == 1 && args[0] != "--remote") {
			must(fmt.Errorf("usage: lightllama list [--remote]"))
		}
		remote := len(args) > 0 && args[0] == "--remote"
		entries, err := storedModelEntriesErr()
		must(err)
		installed := map[string]bool{}
		fmt.Printf("%-28s %10s %-14s %s\n", "NAME", "SIZE", "KIND", "MODIFIED")
		for _, e := range entries {
			installed[e.Name] = true
			fmt.Printf("%-28s %7.3f GB %-14s %s\n", e.Name, float64(e.Size)/1e9, e.Model.Kind, e.ModifiedAt.Format("2006-01-02 15:04"))
		}
		if len(entries) == 0 && !remote {
			fmt.Fprintln(os.Stderr, "No models pulled yet; DSH will see an empty list. Run: lightllama pull qwen2.5:0.5b")
		}
		if remote {
			names := []string{}
			for n := range aliases {
				if !installed[n] {
					names = append(names, n)
				}
			}
			sort.Strings(names)
			for _, n := range names {
				m := aliases[n]
				fmt.Printf("%-28s %7.3f GB %-14s %s\n", n, m.SizeGB, m.Kind, "remote")
			}
		}
	case "pull":
		// Alias, owner/repo:file.gguf, HF URL or direct .gguf URL:
		// maps every shard header from the CDN (no weight download),
		// derives capabilities and registers the model (catalog.go).
		must(runPullCommand(args, os.Stdout, inspectShardModel))
	case "show":
		must(requireExactArgs("lightllama show <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		data, _ := json.MarshalIndent(showModel(m), "", "  ")
		fmt.Println(string(data))
	case "rm":
		must(requireExactArgs("lightllama rm <model>", args, 1))
		must(removeModel(args[0]))
		fmt.Printf("deleted '%s'\n", args[0])
	case "cp":
		must(requireExactArgs("lightllama cp <model> <new-name>", args, 2))
		must(copyModel(args[0], args[1]))
		fmt.Printf("copied '%s' to '%s'\n", args[0], args[1])
	case "create":
		name, modelfile, err := parseCreateArgs(args)
		must(err)
		must(createModel(name, modelfile))
		fmt.Println("success")
	case "inspect":
		must(requireExactArgs("lightllama inspect <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		// Merged view over every shard: shard 1 alone misses the
		// tensors (and, for DeepSeek-V4.1-Flash, is only the
		// 5,782,365-byte header file).
		set, err := inspectShardModel(m)
		must(err)
		info := set.Merged
		out := struct {
			*GGUFInfo
			Shards          int      `json:"shards"`
			ShardFiles      []string `json:"shard_files"`
			TokenizerTokens int      `json:"tokenizer_tokens"`
			TokenizerMerges int      `json:"tokenizer_merges"`
		}{info, set.shardCount(), set.Files, len(info.TokenizerTokens), len(info.TokenizerMerges)}
		data, _ := json.MarshalIndent(out, "", "  ")
		fmt.Println(string(data))
	case "index":
		// Persistent model index (modelindex.go): tensor/expert
		// slices by heat class, optional coalesced fetch plan for
		// the critical+hot part; see index_cli.go / `index --help`.
		must(runIndexCommand(args, os.Stdout))
	case "index-bundle":
		// Pre-generated indexes shipped in indices/ (index_bundle.go):
		// list/fetch/verify/export/contribute, verified against the
		// manifest embedded in the binary.
		must(runIndexBundleCommand(args, os.Stdout))
	case "cache":
		// Status, plus safe cleanup: prune/clean are dry-run
		// unless --yes (cache_disk.go).
		must(runCacheCommand(args, os.Stdout))
	case "prewarm", "warm-cache":
		// Offline deterministic + LM-head cache warming, resumable
		// and byte-capped; see prewarm.go / `prewarm --help`.
		must(runPrewarmCommand(args, os.Stdout, os.Stderr))
	case "plan":
		must(requireExactArgs("lightllama plan <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		fmt.Println(enginePlan(m))
	case "bench":
		must(requireExactArgs("lightllama bench", args, 0))
		for _, name := range []string{"qwen2.5:0.5b", "qwen3.5:4b", "qwen4:35b-a3b", "deepseek-v4.1:flash"} {
			m, _ := resolve(name)
			start := time.Now()
			set, err := inspectShardModel(m)
			if err != nil {
				fmt.Printf("%s error=%v time=%.3fs\n", name, err, time.Since(start).Seconds())
				continue
			}
			info := set.Merged
			fmt.Printf("%s shards=%d tensors=%d metadata=%d expert_tensors=%d header=%d time=%.3fs\n", name, set.shardCount(), info.TensorCount, info.MetadataCount, info.ExpertTensors, info.HeaderBytes, time.Since(start).Seconds())
		}
	case "load-test":
		must(requireExactArgs("lightllama load-test <model>", args, 1))
		m, err := requireModelArg("lightllama load-test <model>", args)
		must(err)
		set, err := inspectShardModel(m)
		must(err)
		for _, st := range set.Tensors {
			if st.Tensor.Name == "token_embd.weight" || st.Tensor.Name == "output_norm.weight" {
				vals, hit, err := set.loadTensor(st.Tensor.Name)
				fmt.Printf("loaded %s shard=%d/%d type=%d dims=%v values=%d cache_hit=%v err=%v\n", st.Tensor.Name, st.Shard+1, set.shardCount(), st.Tensor.Type, st.Tensor.Dims, len(vals), hit, err)
				break
			}
		}
	case "fetch-decode":
		must(requireArgs("lightllama fetch-decode <model> [layer] [topk]", args, 1))
		// Router -> expert fetch -> MoE FFN, against the real remote GGUF.
		// Router weights and expert slices are real (CDN Range / SSD cache);
		// the hidden state is a labelled probe vector, not a token state,
		// so choices prove the path, not model behaviour.
		m, err := resolve(args[0])
		must(err)
		if len(args) > 3 {
			must(fmt.Errorf("usage: lightllama fetch-decode <model> [layer] [topk]"))
		}
		layer, topK := 0, 0
		if len(args) > 1 {
			layer, err = parseNonNegIntArg("lightllama fetch-decode <model> [layer] [topk]", "layer", args[1])
			must(err)
		}
		if len(args) > 2 {
			topK, err = parseNonNegIntArg("lightllama fetch-decode <model> [layer] [topk]", "topk", args[2])
			must(err)
		}
		set, err := inspectShardModel(m)
		must(err)
		info := set.Merged
		if topK <= 0 {
			topK = metadataInt(info, ".expert_used_count", 2)
		}
		routerW, hidden, nExpert, routerHit, err := set.loadRouterWeight(layer)
		must(err)
		x := probeHidden(hidden)
		choices := moeRoute(matvecParallel(routerW, x, nExpert, hidden), routerConfig{Renorm: true}, topK)
		fmt.Printf("fetch-decode model=%s layer=%d hidden=%d experts=%d topk=%d router_cache_hit=%v probe_hidden=deterministic-not-a-token\n", m.Name, layer, hidden, nExpert, topK, routerHit)
		fmt.Printf("router choices=%v\n", choices)
		raw, err := set.decodeFetchExperts(layer, choices)
		fmt.Printf("expert fetch bytes=%d slices=%d cache_hits=%d cache_misses=%d err=%v\n", raw.Bytes, raw.Slices, raw.CacheHits, raw.CacheMisses, err)
		must(err)
		out, _, stats, err := moeForward(x, routerW, nExpert, topK, layer, routerConfig{Renorm: true}, set.expertSource())
		if err != nil {
			fmt.Printf("moe forward blocked after fetch: bytes=%d cache_hits=%d err=%v\n", stats.Bytes, stats.CacheHits, err)
			break
		}
		fmt.Printf("moe forward ok out_norm=%.4f out[:4]=%v bytes=%d cache_hits=%d\n", vecNorm(out), out[:min(4, len(out))], stats.Bytes, stats.CacheHits)
	case "memory":
		must(requireExactArgs("lightllama memory", args, 0))
		fmt.Printf("records=%d path=%s\n", len(loadMemory()), memoryPath())
	case "compact":
		must(requireExactArgs("lightllama compact", args, 0))
		before, after := compactMemory()
		fmt.Printf("compacted memory %d -> %d records\n", before, after)
	case "search-memory":
		for _, r := range searchMemory(strings.Join(args, " "), 5) {
			fmt.Println(r.Role+":", r.Text)
		}
	case "native":
		must(requireExactArgs("lightllama native", args, 0))
		fmt.Println("LightLlama native engine: GGUF parser, weight loader, CDN/SSD expert fetch, kernels, forward block, sampler, RAG memory")
		fmt.Println(forwardSelfTest())
	case "index-project":
		must(requireExactArgs("lightllama index-project <dir>", args, 1))
		files, chunks, tokens, err := indexProject(args[0])
		must(err)
		fmt.Printf("indexed project=%s files=%d chunks=%d estimated_tokens=%d index=%s\n", args[0], files, chunks, tokens, projectIndexPath(args[0]))
	case "project-search":
		must(requireArgs("lightllama project-search <dir> <query...>", args, 1))
		for _, c := range searchProject(args[0], strings.Join(args[1:], " "), 5) {
			fmt.Printf("%s @%d\n%s\n", c.Path, c.Offset, c.Text[:min(500, len(c.Text))])
		}
	case "context-auto":
		m, err := requireModelArg("lightllama context-auto <model> [prompt...]", args)
		must(err)
		plan := autoContextPlan(m, strings.Join(args[1:], " "), 0)
		fmt.Printf("estimated=%d virtual=%d retrieved=%d context=%d output_reserve=%d kv=%s kv_est_mb=%d kv_budget_mb=%d strategy=%s\n", plan.EstimatedTokens, plan.VirtualTokens, plan.RetrievedTokens, plan.ContextTokens, plan.OutputReserve, plan.KVType, plan.KVBytesEst>>20, plan.KVBudgetBytes>>20, plan.Strategy)
	case "agent":
		if isLegacyAgentArgs(args) {
			// Legacy plan report: agent <existing-dir> <prompt...>
			out, err := runAgent(args[0], strings.Join(args[1:], " "))
			must(err)
			fmt.Println(out)
		} else {
			must(runTerminalAgentCommand(args))
		}
	case "write-file":
		must(requireArgs("lightllama write-file <dir> <path> <content...>", args, 2))
		must(safeWriteProjectFile(args[0], args[1], strings.Join(args[2:], " ")))
		fmt.Println("wrote", args[1])
	case "capabilities":
		must(requireExactArgs("lightllama capabilities <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		set, err := inspectShardModel(m)
		must(err)
		b, _ := json.MarshalIndent(detectModelCapabilities(set.Merged), "", "  ")
		fmt.Println(string(b))
	case "doctor":
		must(requireExactArgs("lightllama doctor", args, 0))
		fmt.Print(doctor())
	case "gpu-selftest":
		// Hardware gate: kernel ops vs CPU reference on the requested
		// backend (default: LIGHTLLAMA_BACKEND or auto). Explicit
		// metal/cuda/vulkan fails loudly if not executing on GPU.
		if len(args) > 1 {
			must(fmt.Errorf("usage: lightllama gpu-selftest [metal|cuda|vulkan|cpu|auto]"))
		}
		req := ""
		if len(args) == 1 {
			req = args[0]
		}
		must(runGPUSelfTest(os.Stdout, req))
	case "arch-map":
		must(requireExactArgs("lightllama arch-map <model>", args, 1))
		m, err := requireModelArg("lightllama arch-map <model>", args)
		must(err)
		set, err := inspectShardModel(m)
		must(err)
		info := set.Merged
		fmt.Printf("model=%s shards=%d tensors=%d experts=%d map=%v\n", m.Name, set.shardCount(), info.TensorCount, info.ExpertTensors, architectureMap(info))
	case "native-run":
		must(runNativeRun(args, os.Stdout, nativeDecode))
	case "hello":
		must(runHello(args, os.Stdout, nativeDecode))
	case "tokenize":
		must(runTokenize(args))
	case "metrics", "validate":
		// Validation/metrics harness: greedy bench (TTFT, tok/s,
		// RSS, SSD/CDN bytes per token, cache hit rate, repeat
		// determinism) and trace comparison vs a reference
		// (llama.cpp when available); see metrics.go, docs/metrics.md.
		if len(args) > 0 && (args[0] == "--help" || args[0] == "-h" || args[0] == "help") {
			fmt.Println(metricsUsage)
			break
		}
		must(runMetricsCommand(args, os.Stdout))
	case "benchmark":
		// Reproducible cold/warm benchmark: fresh process per run,
		// isolated empty cache home for cold, warm median excludes
		// cold; see benchmark.go, docs/benchmark.md.
		must(runBenchmarkCommand(args, os.Stdout))
	case "benchtest":
		must(runBenchtestCommand(args, os.Stdout, os.Stderr))
	case "mlx":
		must(runMLX(args))
	case "hello-compare":
		must(requireExactArgs("lightllama hello-compare", args, 0))
		for _, name := range []string{"qwen4:35b-a3b", "deepseek-v4.1:flash", "muse-glimmer:30b"} {
			m, _ := resolve(name)
			start := time.Now()
			set, err := inspectShardModel(m)
			plan := autoContextPlan(m, "hello world", 0)
			tensors, experts, shards := uint64(0), 0, 0
			if set != nil {
				tensors, experts, shards = set.Merged.TensorCount, set.Merged.ExpertTensors, set.shardCount()
			}
			fmt.Printf("%s size=%.3fGB kind=%s shards=%d tensors=%d experts=%d context=%d kv=%s time=%.3fs err=%v\n", name, m.SizeGB, m.Kind, shards, tensors, experts, plan.ContextTokens, plan.KVType, time.Since(start).Seconds(), err)
		}
	case "context":
		must(requireExactArgs("lightllama context", args, 0))
		fmt.Println("LightLlama context/memory policy")
		fmt.Println("context: automatic smallest tier fitting prompt + retrieved RAG + output reserve (LIGHTLLAMA_CONTEXT overrides, max 1048576); whole project/memory is virtual context served by RAG, not KV")
		fmt.Println("KV cache: q8_0 K/V by default, q4_0 when the KV RAM budget (25% RAM or LIGHTLLAMA_KV_BUDGET_MB) requires it; native cache is really quantized with sliding-window cap; flash attention on, mmap weights")
		fmt.Println("1M context estimate: depends on layers/KV heads/head dim; q8_0 halves KV vs f16, q4_0 quarters it with quality risk")
		fmt.Println("HormigaAI rule: weights SSD/CDN, hot experts SSD/RAM, context/KV in RAM, cold experts never resident")
	case "selftest":
		must(requireExactArgs("lightllama selftest", args, 0))
		fmt.Println(nativeSelfTest())
		fmt.Println(nativeSelfTest2())
		fmt.Println(forwardSelfTest())
		fmt.Println(moeSelfTest())
		fmt.Println(dequantSelfTest())
		fmt.Println(tokenizerSelfTest())
	case "engine":
		must(requireExactArgs("lightllama engine", args, 0))
		fmt.Println("llama.cpp: local runnable/cacheable models")
		fmt.Println("colibri: optional MoE backend via COLI_BIN and COLI_MODEL")
		fmt.Println("hormigaai: CDN map, chunk planner, SSD cache, memory policy")
	case "fetch-experts":
		must(requireExactArgs("lightllama fetch-experts <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		n, magic, err := remoteHeader(m)
		must(err)
		fmt.Printf("mapped %s: %d header bytes, magic %s\n", m.Name, n, magic)
		fmt.Println("Expert chunks are fetched on demand by HormigaAI chunk planner/store; set COLI_BIN/COLI_MODEL for Colibri MoE generation.")
	case "search":
		must(runSearchCommand(args, os.Stdout))
	case "analyze", "fit":
		must(runAnalyzeCommand(args, os.Stdout))
	case "ps":
		must(runPSArgsCommand(args, os.Stdout))
	case "stop":
		must(runStopArgsCommand(args, os.Stdout))
	case "run":
		// Ollama-style chat on the native engine (dense + MoE,
		// streaming, history, /bye); see chat.go for fallback rules.
		if webArgs, ok := splitWebFlag(args); ok {must(runWebCommand(webArgs))} else {must(runRunCommand(args))}
	case "web":
		must(runWebCommand(args))
	case "serve":
		must(serve(args))
	case "top":
		// htop-like live view of run/serve/... from another
		// terminal (top.go); --once/--json for scripts.
		must(runTopCommand(args, os.Stdout, os.Stdin))
	default:
		fmt.Fprintf(os.Stderr, "Error: unknown command %q\n", cmd)
		usageTo(os.Stderr)
		os.Exit(1)
	}
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}
}

// --- serve: Ollama + OpenAI compatible APIs --------------------------------

// serveRunner is runModel's signature; the mux takes it as a parameter
// so API validation is testable without downloading a model.
type serveRunner func(m Model, prompt string) (string, error)

const serveUsage = serveUsageFull

// splitHostPortArg parses a HOST[:PORT] value (env or --host). A bare
// host (including a bare IPv6 literal) keeps the current port; a
// scheme or path is a clear error, not a listen failure later.
func splitHostPortArg(value, host, port string) (string, string, error) {
	value = strings.TrimSpace(value)
	if value == "" {
		return "", "", fmt.Errorf("serve: empty host (usage: %s)", serveUsage)
	}
	if strings.Contains(value, "://") || strings.Contains(value, "/") {
		return "", "", fmt.Errorf("serve: host %q, want HOST[:PORT] without scheme/path (usage: %s)", value, serveUsage)
	}
	if h, p, err := net.SplitHostPort(value); err == nil {
		if h != "" {
			host = h
		}
		if p != "" {
			port = p
		}
		return host, port, nil
	}
	// No (valid) port part: bare hostname/IP, or bracketed IPv6.
	// A colon here means either a bare IPv6 literal or a malformed
	// HOST:PORT ("a:b:c" used to pass through and fail obscurely
	// at listen time).
	bracketed := strings.HasPrefix(value, "[")
	host = strings.TrimSuffix(strings.TrimPrefix(value, "["), "]")
	if host == "" || strings.ContainsAny(host, " \t") ||
		(strings.Contains(host, ":") && net.ParseIP(host) == nil) ||
		(bracketed && net.ParseIP(host) == nil) {
		return "", "", fmt.Errorf("serve: host %q, want HOST[:PORT] or an IPv6 literal (usage: %s)", value, serveUsage)
	}
	return host, port, nil
}

// parseServeArgs resolves host/port from LIGHTLLAMA_HOST / OLLAMA_HOST
// and --host/--port flags (both `--port N` and `--port=N`). Unknown
// arguments, missing values and out-of-range ports fail here, before
// anything is printed or listened on.
func parseServeArgs(args []string, getenv func(string) string) (host, port string, err error) {
	opts, err := parseServeOptions(args, getenv)
	return opts.Host, opts.Port, err
}

func serve(args []string) error {
	opts, err := parseServeOptions(args, os.Getenv)
	if err != nil {
		return err
	}
	// Listen before announcing: a busy/invalid address must not print
	// "serving" first, and --port 0 reports the real ephemeral port.
	// A busy implicit 11434 (Ollama/another daemon) falls back to
	// 11435+ with the exact DSH URL; an explicit port is respected.
	res, err := listenServe(opts)
	if err != nil {
		return err
	}
	if res.AlreadyRunning {
		base := clientBaseURL(res.Host, strconv.Itoa(res.Port))
		fmt.Printf("LightLlama is already running at %s (%s); not starting a duplicate.\n", base, res.Occupant.String())
		fmt.Print(dshConfigLines(base))
		if len(res.Probe.Models) > 0 {
			fmt.Printf("Models in DSH (/api/tags): %s\n", strings.Join(res.Probe.Models, ", "))
		}
		return nil
	}
	ln := res.Listener
	defer ln.Close()
	if res.Warning != "" {
		fmt.Fprintln(os.Stderr, res.Warning)
	}
	statePath, stateErr := writeServeState(res.Host, res.Port)
	if stateErr != nil {
		fmt.Fprintf(os.Stderr, "warning: could not record serve state (%v); ps/doctor discovery may miss this daemon\n", stateErr)
	} else {
		defer os.Remove(statePath)
	}
	addr := ln.Addr().String()
	base := clientBaseURL(res.Host, strconv.Itoa(res.Port))
	fmt.Printf("LightLlama serving on %s (bound %s)\n", base, addr)
	fmt.Print(dshConfigLines(base))
	if names := installedModelNames(); len(names) > 0 {
		fmt.Printf("Models in DSH (/api/tags, /v1/models): %s\n", strings.Join(names, ", "))
	} else {
		fmt.Println("Models in DSH: none pulled yet (lightllama pull <model>)")
	}
	srv := &http.Server{
		Handler:           newServeMuxBackend(newNativeServeBackend()),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
		// No WriteTimeout: generation can legitimately take minutes.
	}
	return srv.Serve(ln)
}

// writeAPIError emits the error shape each API family expects:
// OpenAI {"error":{message,type,code}}, Ollama {"error":message}.
func writeAPIError(w http.ResponseWriter, r *http.Request, status int, code, msg string) {
	if strings.HasPrefix(r.URL.Path, "/v1/") {
		typ := "invalid_request_error"
		if status >= 500 {
			typ = "server_error"
		}
		writeJSONStatus(w, status, map[string]any{"error": map[string]any{
			"message": msg, "type": typ, "param": nil, "code": code,
		}})
		return
	}
	writeJSONStatus(w, status, map[string]any{"error": msg})
}

// requireMethod enforces the endpoint's method (405 + Allow), instead
// of running generation for a stray GET.
func requireMethod(w http.ResponseWriter, r *http.Request, methods ...string) bool {
	for _, m := range methods {
		if r.Method == m {
			return true
		}
	}
	w.Header().Set("Allow", strings.Join(methods, ", "))
	writeAPIError(w, r, http.StatusMethodNotAllowed, "method_not_allowed",
		fmt.Sprintf("method %s not allowed, want %s", r.Method, strings.Join(methods, " or ")))
	return false
}

const maxServeBodyBytes = 32 << 20 // prompts can be large; unbounded is not ok

// decodeJSONBody decodes exactly one JSON value from the request
// body. Invalid JSON, wrong field types, an empty body and trailing
// data are all client errors (400; 413 over the size cap) — never a
// silently defaulted payload that starts a generation.
func decodeJSONBody(w http.ResponseWriter, r *http.Request, dst any) bool {
	r.Body = http.MaxBytesReader(w, r.Body, maxServeBodyBytes)
	dec := json.NewDecoder(r.Body)
	if err := dec.Decode(dst); err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeAPIError(w, r, http.StatusRequestEntityTooLarge, "request_too_large",
				fmt.Sprintf("request body over %d bytes", maxServeBodyBytes))
			return false
		}
		if errors.Is(err, io.EOF) {
			writeAPIError(w, r, http.StatusBadRequest, "invalid_json", "empty request body, want a JSON object")
			return false
		}
		writeAPIError(w, r, http.StatusBadRequest, "invalid_json", "invalid JSON: "+err.Error())
		return false
	}
	// A second value (or garbage) after the first is also invalid.
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		writeAPIError(w, r, http.StatusBadRequest, "invalid_json", "invalid JSON: trailing data after first JSON value")
		return false
	}
	return true
}

// flexibleText accepts a JSON string or an array of strings (OpenAI
// completions prompt / embeddings input forms), joined by newlines
// for prompt use. Anything else is a decode error -> 400.
type flexibleText string

func (f *flexibleText) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		*f = ""
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*f = flexibleText(s)
		return nil
	}
	var arr []string
	if err := json.Unmarshal(data, &arr); err == nil {
		*f = flexibleText(strings.Join(arr, "\n"))
		return nil
	}
	return fmt.Errorf("want a string or an array of strings")
}

// flexibleTextList is flexibleText keeping the items separate
// (embeddings: one vector per input).
type flexibleTextList []string

func (f *flexibleTextList) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		*f = nil
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*f = []string{s}
		return nil
	}
	var arr []string
	if err := json.Unmarshal(data, &arr); err == nil {
		*f = arr
		return nil
	}
	return fmt.Errorf("want a string or an array of strings")
}

// chatContent accepts a plain string or OpenAI content parts
// ([{"type":"text","text":"..."}, ...]); non-text parts contribute
// nothing instead of failing the whole request.
type chatContent string

func (c *chatContent) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		*c = ""
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*c = chatContent(s)
		return nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(data, &parts); err == nil {
		texts := []string{}
		for _, p := range parts {
			if p.Text != "" {
				texts = append(texts, p.Text)
			}
		}
		*c = chatContent(strings.Join(texts, "\n"))
		return nil
	}
	return fmt.Errorf("want a string or an array of content parts")
}

// serveModels returns installed (pulled/copied/created) models only,
// Ollama semantics: aliases appear after pull, from the persistent
// manifest, so DSH/Ollama clients see exactly what list shows.
func serveModels() []Model { return storedModels() }

// splitStreamChunks splits an answer for streaming without losing or
// inventing whitespace: concatenating the chunks reproduces it exact.
func splitStreamChunks(answer string) []string {
	if answer == "" {
		return []string{""}
	}
	var chunks []string
	start := 0
	for i, ch := range answer {
		if ch == ' ' || ch == '\n' || ch == '\t' {
			chunks = append(chunks, answer[start:i+1])
			start = i + 1
		}
	}
	if start < len(answer) {
		chunks = append(chunks, answer[start:])
	}
	return chunks
}

func writeJSON(w http.ResponseWriter, v any) { writeJSONStatus(w, http.StatusOK, v) }

func writeJSONStatus(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func downloadLlama(vendor string) error {
	wanted := ""
	switch runtime.GOOS + "/" + runtime.GOARCH {
	case "darwin/arm64":
		wanted = "bin-macos-arm64.tar.gz"
	case "darwin/amd64":
		wanted = "bin-macos-x64.tar.gz"
	case "linux/amd64":
		wanted = "bin-ubuntu-x64.tar.gz"
	case "linux/arm64":
		wanted = "bin-ubuntu-arm64.tar.gz"
	case "windows/amd64":
		wanted = "bin-win-cpu-x64.zip"
	default:
		return fmt.Errorf("unsupported platform %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	resp, err := http.Get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=1")
	if err != nil {
		archive := filepath.Join(vendor, "llama-b13707-"+wanted)
		if err := download("https://github.com/ggml-org/llama.cpp/releases/download/b13707/llama-b13707-"+wanted, archive); err != nil {
			return err
		}
		if strings.HasSuffix(archive, ".zip") {
			return unzip(archive, vendor)
		}
		return untarGz(archive, vendor)
	}
	defer resp.Body.Close()
	var releases []struct {
		Assets []struct {
			Name string `json:"name"`
			URL  string `json:"browser_download_url"`
		} `json:"assets"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&releases); err != nil || len(releases) == 0 {
		archive := filepath.Join(vendor, "llama-b13707-"+wanted)
		if err := download("https://github.com/ggml-org/llama.cpp/releases/download/b13707/llama-b13707-"+wanted, archive); err != nil {
			return err
		}
		if strings.HasSuffix(archive, ".zip") {
			return unzip(archive, vendor)
		}
		return untarGz(archive, vendor)
	}
	for _, asset := range releases[0].Assets {
		if strings.HasSuffix(asset.Name, wanted) {
			archive := filepath.Join(vendor, asset.Name)
			if err := download(asset.URL, archive); err != nil {
				return err
			}
			if strings.HasSuffix(archive, ".zip") {
				return unzip(archive, vendor)
			}
			return untarGz(archive, vendor)
		}
	}
	archive := filepath.Join(vendor, "llama-b13707-"+wanted)
	if err := download("https://github.com/ggml-org/llama.cpp/releases/download/b13707/llama-b13707-"+wanted, archive); err != nil {
		return err
	}
	if strings.HasSuffix(archive, ".zip") {
		return unzip(archive, vendor)
	}
	return untarGz(archive, vendor)
}

func untarGz(archive, dest string) error {
	f, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		target := filepath.Join(dest, hdr.Name)
		if hdr.FileInfo().IsDir() {
			_ = os.MkdirAll(target, 0o755)
			continue
		}
		if hdr.Typeflag == tar.TypeSymlink || hdr.Typeflag == tar.TypeLink {
			_ = os.MkdirAll(filepath.Dir(target), 0o755)
			_ = os.Remove(target)
			_ = os.Symlink(hdr.Linkname, target)
			continue
		}
		_ = os.MkdirAll(filepath.Dir(target), 0o755)
		out, err := os.Create(target)
		if err != nil {
			return err
		}
		_, _ = io.Copy(out, tr)
		_ = out.Close()
		_ = os.Chmod(target, hdr.FileInfo().Mode())
	}
}

func unzip(archive, dest string) error {
	r, err := zip.OpenReader(archive)
	if err != nil {
		return err
	}
	defer r.Close()
	for _, f := range r.File {
		target := filepath.Join(dest, f.Name)
		if f.FileInfo().IsDir() {
			_ = os.MkdirAll(target, 0o755)
			continue
		}
		_ = os.MkdirAll(filepath.Dir(target), 0o755)
		rc, err := f.Open()
		if err != nil {
			return err
		}
		out, err := os.Create(target)
		if err != nil {
			_ = rc.Close()
			return err
		}
		_, _ = io.Copy(out, rc)
		_ = out.Close()
		_ = rc.Close()
	}
	return nil
}

func embedding(text string) []float64 {
	sum := sha256.Sum256([]byte(text))
	out := make([]float64, 32)
	for i := range out {
		out[i] = float64(sum[i%len(sum)])/255.0 - 0.5
	}
	return out
}
