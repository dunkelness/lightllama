package main

// Adaptive context + conversation RAG memory.
//
// Whole conversation is stored locally, deduplicated, compacted and searched
// with TF-IDF embeddings. Context window adapts to model size, RAM and task:
// small models get fast context, huge context is opt-in / memory-backed.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

type MemoryRecord struct {
	ID        string    `json:"id"`
	Role      string    `json:"role"`
	Text      string    `json:"text"`
	CreatedAt time.Time `json:"created_at"`
	Embedding []float32 `json:"embedding,omitempty"`
	Compacted bool      `json:"compacted,omitempty"`
}

func adaptiveContext(m Model, prompt string) int {
	if v := os.Getenv("LIGHTLLAMA_CONTEXT"); v != "" {
		var n int
		if _, err := fmt.Sscan(v, &n); err == nil && n > 0 {
			return n
		}
	}
	// Fast default, grows with model/task. RAG carries long memory, KV stays lean.
	ctx := 8192
	if m.SizeGB > 1 {
		ctx = 16384
	}
	if m.SizeGB > 4 {
		ctx = 32768
	}
	if strings.Contains(m.Kind, "moe") {
		ctx = 65536
	}
	if len(prompt) > 20000 {
		ctx = 131072
	}
	if len(prompt) > 100000 {
		ctx = 262144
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
		if json.Unmarshal([]byte(line), &r) == nil {
			out = append(out, r)
		}
	}
	return out
}

func saveMemory(records []MemoryRecord) error {
	_ = os.MkdirAll(filepath.Dir(memoryPath()), 0o755)
	var b strings.Builder
	for _, r := range records {
		data, _ := json.Marshal(r)
		b.Write(data)
		b.WriteByte('\n')
	}
	return os.WriteFile(memoryPath(), []byte(b.String()), 0o644)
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
		Embedding: embedTFIDF(text, 128),
	})
	_ = saveMemory(records)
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

func searchMemory(query string, limit int) []MemoryRecord {
	q := embedTFIDF(query, 128)
	records := loadMemory()
	sort.Slice(records, func(i, j int) bool {
		return cosine(q, records[i].Embedding) > cosine(q, records[j].Embedding)
	})
	if limit > len(records) {
		limit = len(records)
	}
	return records[:limit]
}

func compactMemory() (int, int) {
	records := loadMemory()
	seen := map[string]bool{}
	var out []MemoryRecord
	for _, r := range records {
		key := strings.ToLower(strings.Join(strings.Fields(r.Text), " "))
		if seen[key] {
			continue
		}
		seen[key] = true
		if len(r.Text) > 2000 {
			r.Text = r.Text[:1000] + "\n...[compacted]...\n" + r.Text[len(r.Text)-500:]
			r.Compacted = true
			r.Embedding = embedTFIDF(r.Text, 128)
		}
		out = append(out, r)
	}
	_ = saveMemory(out)
	return len(records), len(out)
}

func ragContext(prompt string) string {
	hits := searchMemory(prompt, 5)
	if len(hits) == 0 {
		return prompt
	}
	var b strings.Builder
	b.WriteString("Memoria relevante de conversaciones anteriores:\n")
	for _, h := range hits {
		b.WriteString("- " + h.Role + ": " + h.Text + "\n")
	}
	b.WriteString("\nPetición actual:\n" + prompt)
	return b.String()
}
