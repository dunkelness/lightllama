package main

// Adaptive context + conversation RAG memory.
//
// Whole conversation is stored locally (0600, atomic replace), deduplicated,
// compacted extractively and searched with a signed-hashing TF embedding
// (sublinear TF, ES/EN stopwords, word bigrams). Only relevant hits inside a
// character budget enter the prompt: previously the top-5 were injected even
// with zero similarity and without any size cap, which could blow the very
// context window the plan had just chosen.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"
)

const embedDim = 256

type MemoryRecord struct {
	ID        string    `json:"id"`
	Role      string    `json:"role"`
	Text      string    `json:"text"`
	CreatedAt time.Time `json:"created_at"`
	Embedding []float32 `json:"embedding,omitempty"`
	Compacted bool      `json:"compacted,omitempty"`
}

var contextTiers = []int{4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576}

func tierFor(need int) int {
	for _, t := range contextTiers {
		if need <= t {
			return t
		}
	}
	return contextTiers[len(contextTiers)-1]
}

// estimateTokens: ~4 chars/token for ASCII prose, denser for code symbols,
// digits and non-ASCII (Spanish accents, CJK). Heuristic, not a tokenizer.
func estimateTokens(text string) int {
	if text == "" {
		return 0
	}
	var score float64
	for _, r := range text {
		switch {
		case r < 128 && (unicode.IsLetter(r) || r == ' '):
			score += 0.25
		case unicode.IsDigit(r) || strings.ContainsRune("{}[]()<>_=+*/\\|@#$%^&;:", r):
			score += 0.5
		case r < 128:
			score += 0.33
		default:
			score += 0.66
		}
	}
	n := int(math.Ceil(score))
	if n < 1 {
		n = 1
	}
	return n
}

func outputReserve(ctx int) int {
	r := ctx / 8
	if r < 512 {
		r = 512
	}
	if r > 8192 {
		r = 8192
	}
	return r
}

// adaptiveContext picks the smallest tier that fits prompt + output reserve,
// with a model-size floor. LIGHTLLAMA_CONTEXT overrides (clamped 512..1M).
func adaptiveContext(m Model, prompt string) int {
	if v := os.Getenv("LIGHTLLAMA_CONTEXT"); v != "" {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n > 0 {
			if n < 512 {
				n = 512
			}
			if n > 1048576 {
				n = 1048576
			}
			return n
		}
	}
	floor := 8192
	if m.SizeGB > 1 {
		floor = 16384
	}
	if m.SizeGB > 4 {
		floor = 32768
	}
	if strings.Contains(m.Kind, "moe") {
		floor = 65536
	}
	need := estimateTokens(prompt)
	ctx := tierFor(need + outputReserve(tierFor(need)))
	if ctx < floor {
		ctx = floor
	}
	return ctx
}

func memoryPath() string {
	return filepath.Join(home(), "memory", "conversation.jsonl")
}

func loadMemory() []MemoryRecord {
	data, err := os.ReadFile(memoryPath())
	if err != nil {
		return nil
	}
	var out []MemoryRecord
	for _, line := range strings.Split(string(data), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var r MemoryRecord
		if json.Unmarshal([]byte(line), &r) == nil && strings.TrimSpace(r.Text) != "" {
			if len(r.Embedding) != embedDim { // legacy 128-dim or missing
				r.Embedding = embedText(r.Text)
			}
			out = append(out, r)
		}
	}
	return out
}

// saveMemory replaces the file atomically (tmp + rename) at 0600: a crash or
// a concurrent writer can no longer leave a truncated conversation.
func saveMemory(records []MemoryRecord) error {
	dir := filepath.Dir(memoryPath())
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	var b strings.Builder
	for _, r := range records {
		data, _ := json.Marshal(r)
		b.Write(data)
		b.WriteByte('\n')
	}
	tmp := memoryPath() + ".tmp"
	if err := os.WriteFile(tmp, []byte(b.String()), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, memoryPath())
}

func remember(role, text string) {
	text = strings.TrimSpace(text)
	if text == "" {
		return
	}
	sum := sha256.Sum256([]byte(role + "\n" + strings.ToLower(text)))
	id := hex.EncodeToString(sum[:8])
	records := loadMemory()
	for _, r := range records {
		if r.ID == id {
			return
		}
	}
	records = append(records, MemoryRecord{
		ID: id, Role: role, Text: text, CreatedAt: time.Now(),
		Embedding: embedText(text),
	})
	_ = saveMemory(records)
}

// --- embedding / search -------------------------------------------------

var stopwords = map[string]bool{
	"el": true, "la": true, "los": true, "las": true, "un": true, "una": true,
	"de": true, "del": true, "en": true, "y": true, "o": true, "que": true,
	"es": true, "se": true, "con": true, "por": true, "para": true, "al": true,
	"lo": true, "su": true, "como": true, "más": true, "pero": true, "si": true,
	"qué": true, "cómo": true, "cuál": true, "cuándo": true, "dónde": true,
	"quién": true, "usa": true, "what": true, "how": true, "why": true, "when": true,
	"the": true, "a": true, "an": true, "of": true, "to": true, "in": true,
	"is": true, "and": true, "or": true, "for": true, "on": true, "with": true,
}

func tokenizeWords(text string) []string {
	return strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' && r != '.'
	})
}

// embedText: signed feature hashing, sublinear TF, bigrams. Signed hashing
// keeps collisions from systematically inflating cosine similarity.
func embedText(text string) []float32 {
	out := make([]float32, embedDim)
	words := tokenizeWords(text)
	counts := map[string]int{}
	var kept []string
	for _, w := range words {
		if len([]rune(w)) < 2 || stopwords[w] {
			continue
		}
		counts[w]++
		kept = append(kept, w)
	}
	add := func(feat string, weight float64) {
		h := fnv.New32a()
		_, _ = h.Write([]byte(feat))
		sum := h.Sum32()
		sign := 1.0
		if sum>>31 == 1 {
			sign = -1
		}
		out[int(sum%embedDim)] += float32(sign * weight)
	}
	for w, n := range counts {
		add(w, 1+math.Log(float64(n)))
	}
	for i := 0; i+1 < len(kept); i++ {
		add(kept[i]+" "+kept[i+1], 0.5)
	}
	var norm float64
	for _, v := range out {
		norm += float64(v * v)
	}
	norm = math.Sqrt(norm)
	if norm > 0 {
		for i := range out {
			out[i] = float32(float64(out[i]) / norm)
		}
	}
	return out
}

func cosine(a, b []float32) float64 {
	var dot float64
	for i := range a {
		if i < len(b) {
			dot += float64(a[i] * b[i])
		}
	}
	return dot
}

// relevanceScore blends embedding cosine with exact term overlap, which is
// what actually matters for names, paths, error codes and identifiers.
func relevanceScore(query string, qEmb []float32, text string, emb []float32) float64 {
	score := cosine(qEmb, emb)
	qWords := map[string]bool{}
	for _, w := range tokenizeWords(query) {
		if len([]rune(w)) >= 2 && !stopwords[w] {
			qWords[w] = true
		}
	}
	if len(qWords) == 0 {
		return score
	}
	hit := 0
	seen := map[string]bool{}
	for _, w := range tokenizeWords(text) {
		if qWords[w] && !seen[w] {
			seen[w] = true
			hit++
		}
	}
	return score + 0.5*float64(hit)/float64(len(qWords))
}

const minRelevance = 0.15

func searchMemory(query string, limit int) []MemoryRecord {
	if limit <= 0 {
		return nil
	}
	q := embedText(query)
	records := loadMemory()
	type scored struct {
		r     MemoryRecord
		score float64
	}
	var hits []scored
	now := time.Now()
	for _, r := range records {
		s := relevanceScore(query, q, r.Text, r.Embedding)
		if s < minRelevance {
			continue
		}
		// Small recency tie-breaker (max +0.05, decays over ~30 days).
		ageDays := now.Sub(r.CreatedAt).Hours() / 24
		if ageDays >= 0 {
			s += 0.05 * math.Exp(-ageDays/30)
		}
		hits = append(hits, scored{r, s})
	}
	sort.SliceStable(hits, func(i, j int) bool { return hits[i].score > hits[j].score })
	if limit > len(hits) {
		limit = len(hits)
	}
	out := make([]MemoryRecord, limit)
	for i := range out {
		out[i] = hits[i].r
	}
	return out
}

// --- compaction ---------------------------------------------------------

func truncateRunes(s string, max int) string {
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	if max <= 0 {
		return ""
	}
	return string(r[:max])
}

// compactText keeps head, tail and the middle sentences that carry facts
// (digits, paths, URLs, code, decisions) instead of blindly cutting the
// middle out of the byte string (which also broke UTF-8).
func compactText(text string, maxRunes int) string {
	if len([]rune(text)) <= maxRunes {
		return text
	}
	head := truncateRunes(text, maxRunes/3)
	tailRunes := []rune(text)
	tail := string(tailRunes[len(tailRunes)-maxRunes/4:])
	var facts []string
	used := len([]rune(head)) + len([]rune(tail)) + 32
	for _, sent := range strings.FieldsFunc(text, func(r rune) bool { return r == '\n' || r == '.' }) {
		sent = strings.TrimSpace(sent)
		if len(sent) < 12 || strings.Contains(head, sent) || strings.Contains(tail, sent) {
			continue
		}
		interesting := strings.ContainsAny(sent, "0123456789") ||
			strings.Contains(sent, "/") || strings.Contains(sent, "http") ||
			strings.Contains(sent, "`") || strings.Contains(sent, "=")
		if !interesting {
			continue
		}
		if used+len([]rune(sent)) > maxRunes {
			break
		}
		facts = append(facts, sent)
		used += len([]rune(sent)) + 2
	}
	mid := ""
	if len(facts) > 0 {
		mid = "\n[hechos] " + strings.Join(facts, ". ") + "\n"
	}
	return head + "\n...[compacted]..." + mid + tail
}

func compactMemory() (int, int) {
	records := loadMemory()
	seen := map[string]bool{}
	var out []MemoryRecord
	for _, r := range records {
		key := strings.ToLower(strings.Join(strings.Fields(r.Text), " "))
		if key == "" || seen[key] {
			continue
		}
		seen[key] = true
		if len([]rune(r.Text)) > 2000 {
			r.Text = compactText(r.Text, 1500)
			r.Compacted = true
			r.Embedding = embedText(r.Text)
		}
		out = append(out, r)
	}
	_ = saveMemory(out)
	return len(records), len(out)
}

// ragContext injects only relevant memory, inside a character budget
// (LIGHTLLAMA_RAG_CHARS, default 6000), skipping a hit identical to the
// current prompt.
func ragContext(prompt string) string {
	budget := 6000
	if v := os.Getenv("LIGHTLLAMA_RAG_CHARS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			budget = n
		}
	}
	if budget == 0 {
		return prompt
	}
	hits := searchMemory(prompt, 5)
	var b strings.Builder
	used := 0
	for _, h := range hits {
		if strings.EqualFold(strings.TrimSpace(h.Text), strings.TrimSpace(prompt)) {
			continue
		}
		line := "- " + h.Role + ": " + truncateRunes(h.Text, 1200) + "\n"
		if used+len(line) > budget {
			line = truncateRunes(line, budget-used)
		}
		if strings.TrimSpace(line) == "" {
			break
		}
		if used == 0 {
			b.WriteString("Memoria relevante de conversaciones anteriores:\n")
		}
		b.WriteString(line)
		used += len(line)
		if used >= budget {
			break
		}
	}
	if used == 0 {
		return prompt
	}
	return fmt.Sprintf("%s\nPetición actual:\n%s", b.String(), prompt)
}
