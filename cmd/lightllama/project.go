package main

// Project RAG: index many/large files, chunk on line boundaries, dedup,
// incremental re-index (unchanged files reuse their chunks), search with a
// relevance floor + per-file diversity, and choose context/KV automatically.
//
// Key correction: projectTokens is the size of the whole indexed corpus,
// NOT what enters the prompt. Only retrieved chunks do, so a huge project
// must not force a 1M context window: it becomes "virtual context" served
// by RAG, while the real window stays lean and fast.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

type ProjectChunk struct {
	Path      string    `json:"path"`
	Offset    int       `json:"offset"`
	Text      string    `json:"text"`
	Hash      string    `json:"hash"`
	Embedding []float32 `json:"embedding"`
	ModTime   int64     `json:"mtime,omitempty"`
	Size      int64     `json:"size,omitempty"`
}

type ContextPlan struct {
	EstimatedTokens int // prompt + retrieved RAG tokens (what is really sent)
	ContextTokens   int // real KV window chosen
	KVType          string
	Strategy        string
	VirtualTokens   int // prompt + whole indexed corpus (RAG-backed)
	RetrievedTokens int // budget reserved for retrieved chunks
	OutputReserve   int
	KVBytesEst      int64 // estimated KV RAM for ContextTokens
	KVBudgetBytes   int64
}

// retrievedBudget caps how many project/memory tokens may enter the prompt.
func retrievedBudget(projectTokens int) int {
	budget := 8192
	if v := os.Getenv("LIGHTLLAMA_RAG_TOKENS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			budget = n
		}
	}
	if projectTokens < budget {
		return projectTokens
	}
	return budget
}

func autoContextPlan(m Model, prompt string, projectTokens int) ContextPlan {
	promptTokens := estimateTokens(prompt)
	retrieved := retrievedBudget(projectTokens)
	need := promptTokens + retrieved
	virtual := promptTokens + projectTokens

	ctx := adaptiveContext(m, prompt)
	if os.Getenv("LIGHTLLAMA_CONTEXT") == "" {
		// Grow only as far as the real payload requires.
		if want := tierFor(need + outputReserve(tierFor(need))); want > ctx {
			ctx = want
		}
	}
	// KV quantization by RAM budget, not by corpus size: prefer q8_0
	// (near-lossless), drop to q4_0, then shrink the window if still over.
	budget := kvBudgetBytes()
	kv := "q8_0"
	if kvBytesPerToken(m, kv)*int64(ctx) > budget {
		kv = "q4_0"
	}
	for kvBytesPerToken(m, kv)*int64(ctx) > budget && ctx > 8192 {
		ctx /= 2
	}
	strategy := "lean KV + RAG memory"
	switch {
	case virtual > ctx && projectTokens > retrieved:
		strategy = fmt.Sprintf("virtual context %d tokens via project RAG + compacted memory; real window %d, KV %s", virtual, ctx, kv)
	case ctx >= 131072:
		strategy = "expanded context + RAG chunks, KV " + kv
	case kv == "q4_0":
		strategy = "KV q4_0 to fit RAM budget + compact RAG"
	}
	return ContextPlan{
		EstimatedTokens: need,
		ContextTokens:   ctx,
		KVType:          kv,
		Strategy:        strategy,
		VirtualTokens:   virtual,
		RetrievedTokens: retrieved,
		OutputReserve:   outputReserve(ctx),
		KVBytesEst:      kvBytesPerToken(m, kv) * int64(ctx),
		KVBudgetBytes:   budget,
	}
}

func canonicalRoot(root string) string {
	abs, err := filepath.Abs(root)
	if err != nil {
		abs = root
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		abs = resolved
	}
	return abs
}

func projectIndexPath(root string) string {
	sum := sha256.Sum256([]byte(canonicalRoot(root)))
	return filepath.Join(home(), "projects", hex.EncodeToString(sum[:8])+".jsonl")
}

var skipDirs = map[string]bool{
	".git": true, "node_modules": true, "vendor": true, "dist": true,
	"build": true, "target": true, ".next": true, "__pycache__": true,
	".venv": true, "venv": true, ".cache": true, "coverage": true,
}

// Never index secrets or generated/binary bulk into a prompt.
func skipFile(name string) bool {
	lower := strings.ToLower(name)
	if lower == "lightllama_plan.md" || strings.Contains(lower, ".bak.") ||
		strings.HasSuffix(lower, ".bak") || lower == ".env" || strings.HasPrefix(lower, ".env.") ||
		strings.Contains(lower, "credential") || strings.Contains(lower, "secret") ||
		lower == "id_rsa" || strings.HasPrefix(lower, "id_rsa.") {
		return true
	}
	for _, suf := range []string{
		".pem", ".key", ".p12", ".pfx", ".lock", ".min.js", ".min.css", ".map",
		".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip",
		".gz", ".tar", ".bin", ".exe", ".dll", ".so", ".dylib", ".gguf",
		".woff", ".woff2", ".ttf", ".mp3", ".mp4", ".wav",
	} {
		if strings.HasSuffix(lower, suf) {
			return true
		}
	}
	return lower == "package-lock.json" || lower == "yarn.lock" || lower == "pnpm-lock.yaml"
}

// loadIgnore reads simple .gitignore/.lightllamaignore patterns (names,
// dir/ prefixes and filepath globs; negations are ignored, not honoured).
func loadIgnore(root string) []string {
	var patterns []string
	for _, name := range []string{".gitignore", ".lightllamaignore"} {
		data, err := os.ReadFile(filepath.Join(root, name))
		if err != nil {
			continue
		}
		for _, line := range strings.Split(string(data), "\n") {
			line = strings.TrimSpace(line)
			if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "!") {
				continue
			}
			patterns = append(patterns, strings.Trim(line, "/"))
		}
	}
	return patterns
}

func ignored(rel string, patterns []string) bool {
	rel = filepath.ToSlash(rel)
	base := filepath.Base(rel)
	for _, p := range patterns {
		p = filepath.ToSlash(p)
		if p == rel || p == base || strings.HasPrefix(rel, p+"/") {
			return true
		}
		if ok, _ := filepath.Match(p, rel); ok {
			return true
		}
		if ok, _ := filepath.Match(p, base); ok {
			return true
		}
	}
	return false
}

// chunkText splits on line boundaries (~3000 chars, ~400 overlap) so chunks
// never cut a line or a UTF-8 rune in half. Offsets are byte offsets.
func chunkText(text string) [][2]int {
	const target, overlap = 3000, 400
	var spans [][2]int
	start := 0
	for start < len(text) {
		end := start + target
		if end >= len(text) {
			spans = append(spans, [2]int{start, len(text)})
			break
		}
		if nl := strings.LastIndex(text[start:end], "\n"); nl > target/2 {
			end = start + nl + 1
		} else {
			for end > start && text[end]&0xC0 == 0x80 { // UTF-8 boundary
				end--
			}
		}
		spans = append(spans, [2]int{start, end})
		next := end - overlap
		if nl := strings.Index(text[next:end], "\n"); nl >= 0 {
			next += nl + 1
		}
		if next <= start {
			next = end
		}
		start = next
	}
	return spans
}

func loadProjectChunks(root string) []ProjectChunk {
	data, err := os.ReadFile(projectIndexPath(root))
	if err != nil {
		return nil
	}
	var chunks []ProjectChunk
	for _, line := range strings.Split(string(data), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var c ProjectChunk
		if json.Unmarshal([]byte(line), &c) == nil {
			if len(c.Embedding) != embedDim {
				c.Embedding = embedText(c.Path + " " + c.Text)
			}
			chunks = append(chunks, c)
		}
	}
	return chunks
}

// indexProject (re)builds the index incrementally: files whose mtime+size
// match the previous index keep their chunks without being re-read/re-embedded.
func indexProject(root string) (int, int, int, error) {
	root = canonicalRoot(root)
	if st, err := os.Stat(root); err != nil || !st.IsDir() {
		return 0, 0, 0, fmt.Errorf("project root %s is not a directory", root)
	}
	patterns := loadIgnore(root)
	reusable := map[string][]ProjectChunk{}
	for _, c := range loadProjectChunks(root) {
		reusable[c.Path] = append(reusable[c.Path], c)
	}
	var chunks []ProjectChunk
	seen := map[string]bool{}
	files, tokens := 0, 0
	add := func(c ProjectChunk) {
		if seen[c.Hash] {
			return
		}
		seen[c.Hash] = true
		chunks = append(chunks, c)
	}
	err := filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return nil
		}
		rel, _ := filepath.Rel(root, path)
		if info.IsDir() {
			if path != root && (skipDirs[info.Name()] ||
				(strings.HasPrefix(info.Name(), ".") && info.Name() != ".github") ||
				ignored(rel, patterns)) {
				return filepath.SkipDir
			}
			return nil
		}
		if info.Size() > 5_000_000 || skipFile(info.Name()) || ignored(rel, patterns) {
			return nil
		}
		if old, ok := reusable[rel]; ok && len(old) > 0 &&
			old[0].ModTime == info.ModTime().Unix() && old[0].Size == info.Size() {
			files++
			for _, c := range old {
				tokens += estimateTokens(c.Text)
				add(c)
			}
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil || strings.ContainsRune(string(data), '\x00') {
			return nil
		}
		text := string(data)
		files++
		for _, span := range chunkText(text) {
			chunk := text[span[0]:span[1]]
			tokens += estimateTokens(chunk)
			if strings.TrimSpace(chunk) == "" {
				continue
			}
			sum := sha256.Sum256([]byte(rel + "\n" + strings.Join(strings.Fields(chunk), " ")))
			add(ProjectChunk{
				Path: rel, Offset: span[0], Text: chunk,
				Hash:      hex.EncodeToString(sum[:8]),
				Embedding: embedText(rel + " " + chunk),
				ModTime:   info.ModTime().Unix(), Size: info.Size(),
			})
		}
		return nil
	})
	if err != nil {
		return files, len(chunks), tokens, err
	}
	dir := filepath.Dir(projectIndexPath(root))
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return files, len(chunks), tokens, err
	}
	var b strings.Builder
	for _, c := range chunks {
		data, _ := json.Marshal(c)
		b.Write(data)
		b.WriteByte('\n')
	}
	tmp := projectIndexPath(root) + ".tmp"
	if err := os.WriteFile(tmp, []byte(b.String()), 0o600); err != nil {
		return files, len(chunks), tokens, err
	}
	return files, len(chunks), tokens, os.Rename(tmp, projectIndexPath(root))
}

func searchProject(root, query string, limit int) []ProjectChunk {
	if limit <= 0 {
		return nil
	}
	chunks := loadProjectChunks(root)
	q := embedText(query)
	type scored struct {
		c     ProjectChunk
		score float64
	}
	var hits []scored
	for _, c := range chunks {
		s := relevanceScore(query, q, c.Path+" "+c.Text, c.Embedding)
		if s >= minRelevance {
			hits = append(hits, scored{c, s})
		}
	}
	sort.SliceStable(hits, func(i, j int) bool { return hits[i].score > hits[j].score })
	// Diversity: at most 2 chunks per file so one big file cannot crowd out
	// the rest of the project.
	perFile := map[string]int{}
	var out []ProjectChunk
	for _, h := range hits {
		if perFile[h.c.Path] >= 2 {
			continue
		}
		perFile[h.c.Path]++
		out = append(out, h.c)
		if len(out) >= limit {
			break
		}
	}
	return out
}

// projectContext returns retrieved chunks inside a character budget
// (LIGHTLLAMA_PROJECT_CHARS, default 24000 ≈ 6k tokens).
func projectContext(root, query string) string {
	budget := 24000
	if v := os.Getenv("LIGHTLLAMA_PROJECT_CHARS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			budget = n
		}
	}
	var b strings.Builder
	for _, h := range searchProject(root, query, 8) {
		entry := fmt.Sprintf("\n--- %s @%d ---\n%s\n", h.Path, h.Offset, h.Text)
		if b.Len()+len(entry) > budget {
			entry = truncateRunes(entry, budget-b.Len())
		}
		if strings.TrimSpace(entry) == "" {
			break
		}
		b.WriteString(entry)
		if b.Len() >= budget {
			break
		}
	}
	return b.String()
}
