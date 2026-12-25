package main

// Project RAG: index many/large files, chunk, dedup, compact, search, and
// automatically choose context/KV quantization so the user never picks it.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type ProjectChunk struct {
	Path      string    `json:"path"`
	Offset    int       `json:"offset"`
	Text      string    `json:"text"`
	Hash      string    `json:"hash"`
	Embedding []float32 `json:"embedding"`
}

type ContextPlan struct {
	EstimatedTokens int
	ContextTokens   int
	KVType          string
	Strategy        string
}

func estimateTokens(text string) int { return len(text)/4 + 1 }

func autoContextPlan(m Model, prompt string, projectTokens int) ContextPlan {
	need := estimateTokens(prompt) + projectTokens
	ctx := adaptiveContext(m, prompt)
	kv := "q8_0"
	strategy := "lean KV + RAG memory"
	if need > ctx {
		ctx = 131072
		strategy = "expand context + RAG chunks"
	}
	if need > 131072 {
		ctx = 262144
		kv = "q4_0"
		strategy = "quantize KV q4_0 + compact RAG"
	}
	if need > 262144 {
		ctx = 1048576
		kv = "q4_0"
		strategy = "1M virtual context: RAG/project index + compacted memory + q4_0 KV"
	}
	return ContextPlan{need, ctx, kv, strategy}
}

func projectIndexPath(root string) string {
	sum := sha256.Sum256([]byte(root))
	return filepath.Join(home(), "projects", hex.EncodeToString(sum[:8])+".jsonl")
}

func indexProject(root string) (int, int, int, error) {
	var chunks []ProjectChunk
	seen := map[string]bool{}
	files, tokens := 0, 0
	err := filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err != nil || info.IsDir() {
			if info != nil && info.IsDir() && (info.Name() == ".git" || info.Name() == "node_modules" || info.Name() == "vendor") {
				return filepath.SkipDir
			}
			return nil
		}
		if info.Size() > 5_000_000 {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return nil
		}
		text := string(data)
		if strings.ContainsRune(text, '\x00') {
			return nil
		}
		files++
		tokens += estimateTokens(text)
		rel, _ := filepath.Rel(root, path)
		for offset := 0; offset < len(text); offset += 3000 {
			end := offset + 3500
			if end > len(text) {
				end = len(text)
			}
			chunk := text[offset:end]
			sum := sha256.Sum256([]byte(strings.ToLower(strings.Join(strings.Fields(chunk), " "))))
			hash := hex.EncodeToString(sum[:8])
			if seen[hash] {
				continue
			}
			seen[hash] = true
			chunks = append(chunks, ProjectChunk{rel, offset, chunk, hash, embedTFIDF(rel+" "+chunk, 128)})
		}
		return nil
	})
	if err != nil {
		return files, len(chunks), tokens, err
	}
	_ = os.MkdirAll(filepath.Dir(projectIndexPath(root)), 0o755)
	var b strings.Builder
	for _, c := range chunks {
		data, _ := json.Marshal(c)
		b.Write(data)
		b.WriteByte('\n')
	}
	return files, len(chunks), tokens, os.WriteFile(projectIndexPath(root), []byte(b.String()), 0o644)
}

func searchProject(root, query string, limit int) []ProjectChunk {
	data, err := os.ReadFile(projectIndexPath(root))
	if err != nil {
		return nil
	}
	var chunks []ProjectChunk
	for _, line := range strings.Split(string(data), "\n") {
		var c ProjectChunk
		if json.Unmarshal([]byte(line), &c) == nil {
			chunks = append(chunks, c)
		}
	}
	q := embedTFIDF(query, 128)
	sort.Slice(chunks, func(i, j int) bool { return cosine(q, chunks[i].Embedding) > cosine(q, chunks[j].Embedding) })
	if limit > len(chunks) {
		limit = len(chunks)
	}
	return chunks[:limit]
}

func projectContext(root, query string) string {
	hits := searchProject(root, query, 8)
	var b strings.Builder
	for _, h := range hits {
		b.WriteString(fmt.Sprintf("\n--- %s @%d ---\n%s\n", h.Path, h.Offset, h.Text))
	}
	return b.String()
}
