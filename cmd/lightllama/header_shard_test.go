package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
)

// Regression tests for the DeepSeek-V4.1-Flash shard 1/5 header block:
// that shard is a 5,782,365-byte header-only file, so the second 4MiB
// Range legitimately returns 1,588,061 bytes to EOF. fetchRange used to
// reject it as a short read and inspectModel swallowed the error,
// surfacing as "tokenizer.ggml.merges truncated" at 4MiB.

func headerTestGGUF(t *testing.T) []byte {
	t.Helper()
	var buf bytes.Buffer
	w := func(v any) {
		if err := binary.Write(&buf, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) {
		w(uint64(len(s)))
		buf.WriteString(s)
	}
	buf.WriteString("GGUF")
	w(uint32(3)) // version
	w(uint64(1)) // tensors
	w(uint64(5)) // metadata entries
	str("general.architecture")
	w(uint32(8))
	str("deepseek4")
	str("split.no")
	w(uint32(4))
	w(uint32(0))
	str("split.count")
	w(uint32(4))
	w(uint32(5))
	str("tokenizer.ggml.tokens")
	w(uint32(9))
	w(uint32(8)) // string elements
	tokens := []string{"<unk>", "h", "o", "ho", "Ġhola"}
	w(uint64(len(tokens)))
	for _, tok := range tokens {
		str(tok)
	}
	str("tokenizer.ggml.merges")
	w(uint32(9))
	w(uint32(8))
	merges := []string{"h o", "Ġ hola"}
	w(uint64(len(merges)))
	for _, merge := range merges {
		str(merge)
	}
	str("token_embd.weight")
	w(uint32(2))
	w(uint64(4))
	w(uint64(6))
	w(uint32(0)) // F32
	w(uint64(0)) // offset
	// Pad to the default 32-byte alignment, as a real header-only
	// shard ends right at DataStart.
	for buf.Len()%32 != 0 {
		buf.WriteByte(0)
	}
	return buf.Bytes()
}

// headerTestRangeServer serves data with correct 206/Content-Range
// semantics, clamping the span at EOF like the HF CDN.
func headerTestRangeServer(t *testing.T, data []byte) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		var start, end int64
		if _, err := fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-%d", &start, &end); err != nil {
			rw.WriteHeader(http.StatusBadRequest)
			return
		}
		if start >= int64(len(data)) {
			rw.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
			return
		}
		if end >= int64(len(data)) {
			end = int64(len(data)) - 1
		}
		rw.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, len(data)))
		rw.Header().Set("Content-Length", strconv.FormatInt(end-start+1, 10))
		rw.WriteHeader(http.StatusPartialContent)
		_, _ = rw.Write(data[start : end+1])
	}))
}

func TestParseContentRange(t *testing.T) {
	for _, tc := range []struct {
		h               string
		start, end, tot int64
		ok              bool
	}{
		{"bytes 4194304-5782364/5782365", 4194304, 5782364, 5782365, true},
		{"bytes 0-99/*", 0, 99, -1, true},
		{"", 0, 0, 0, false},
		{"bytes */5782365", 0, 0, 0, false},
		{"bytes 10-5/100", 0, 0, 0, false},
		{"bytes 0-100/100", 0, 0, 0, false},
		{"items 0-9/100", 0, 0, 0, false},
	} {
		start, end, tot, ok := parseContentRange(tc.h)
		if ok != tc.ok || (ok && (start != tc.start || end != tc.end || tot != tc.tot)) {
			t.Errorf("parseContentRange(%q)=%d,%d,%d,%v want %d,%d,%d,%v", tc.h, start, end, tot, ok, tc.start, tc.end, tc.tot, tc.ok)
		}
	}
}

func TestFetchRangeEOFShortRead(t *testing.T) {
	data := headerTestGGUF(t)
	srv := headerTestRangeServer(t, data)
	defer srv.Close()

	// Span running past EOF: short slice to the last byte, no error.
	tail, err := fetchRange(srv.URL, int64(len(data))-10, 4096)
	if err != nil || len(tail) != 10 || !bytes.Equal(tail, data[len(data)-10:]) {
		t.Fatalf("EOF range: %d bytes err=%v", len(tail), err)
	}
	// Exact span still exact.
	head, err := fetchRange(srv.URL, 0, 64)
	if err != nil || !bytes.Equal(head, data[:64]) {
		t.Fatalf("exact range: %d bytes err=%v", len(head), err)
	}
}

func TestFetchRangeShortNonEOFRejected(t *testing.T) {
	// Server claims a 1000-byte file but only ever sends 10 bytes of
	// the requested span: a truncated transfer, never EOF.
	srv := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		rw.Header().Set("Content-Range", "bytes 0-9/1000")
		rw.Header().Set("Content-Length", "10")
		rw.WriteHeader(http.StatusPartialContent)
		_, _ = rw.Write(make([]byte, 10))
	}))
	defer srv.Close()
	if _, err := fetchRange(srv.URL, 0, 100); err == nil || !strings.Contains(err.Error(), "short read") {
		t.Fatalf("short non-EOF range err=%v, want short read error", err)
	}
}

func TestInspectHeaderMergesCrossingEOF(t *testing.T) {
	data := headerTestGGUF(t)
	srv := headerTestRangeServer(t, data)
	defer srv.Close()
	// Tiny steps force tokenizer merges to cross many Range boundaries
	// and the final chunk to be EOF-short, as at DeepSeek's 4MiB edge.
	info, err := inspectHeader(func(start, length int64) ([]byte, error) {
		return fetchRange(srv.URL, start, length)
	}, 37)
	if err != nil {
		t.Fatal(err)
	}
	if len(info.TokenizerTokens) != 5 || len(info.TokenizerMerges) != 2 ||
		info.TokenizerMerges[0] != "h o" || info.TokenizerMerges[1] != "Ġ hola" {
		t.Fatalf("tokens=%v merges=%v", info.TokenizerTokens, info.TokenizerMerges)
	}
	if info.Metadata["split.count"] != "5" || info.Metadata["general.architecture"] != "deepseek4" {
		t.Fatalf("metadata=%v", info.Metadata)
	}
	if info.TensorCount != 1 || len(info.Tensors) != 1 || info.DataStart != int64(len(data)) {
		t.Fatalf("tensors=%d/%d data_start=%d file=%d", info.TensorCount, len(info.Tensors), info.DataStart, len(data))
	}
}

func TestInspectHeaderFetchErrorNotMaskedAsTruncated(t *testing.T) {
	data := headerTestGGUF(t)
	calls := 0
	_, err := inspectHeader(func(start, length int64) ([]byte, error) {
		calls++
		if calls == 1 {
			return data[:37], nil
		}
		return nil, fmt.Errorf("CDN range fetch status=429 Too Many Requests")
	}, 37)
	if err == nil || errors.Is(err, errTruncatedGGUF) || !strings.Contains(err.Error(), "429") {
		t.Fatalf("err=%v, want the real fetch error, not truncated-header", err)
	}
}

// The merged multi-shard view must reach architecture assembly: an MLA
// tensor living in shard 2 is seen and refused by name, instead of the
// old shard-1-only load failing later at a wrong offset.
func TestLoadArchModelShardsSeesLaterShardTensors(t *testing.T) {
	m := Model{Name: "deepseek-v4.1:flash", Repo: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", File: shardTestQwenFile}
	shard0 := &GGUFInfo{
		Version: 3, TensorCount: 2, DataStart: 4096, HeaderBytes: 4096,
		Metadata: map[string]string{
			"general.architecture": "deepseek4",
			"split.no":             "0",
			"split.count":          "2",
			"split.tensors.count":  "3",
			// unsloth alignment padding: length varies per shard and
			// must not conflict in the merge (real DeepSeek shards).
			"unsloth.reflink_pad": strings.Repeat(" ", 128),
		},
		Tensors: []TensorInfo{
			{Name: "token_embd.weight", Dims: []uint64{4, 6}, Type: 0, Offset: 0},
			{Name: "output_norm.weight", Dims: []uint64{4}, Type: 0, Offset: 96},
		},
	}
	shard1 := &GGUFInfo{
		Version: 3, TensorCount: 1, DataStart: 1024, HeaderBytes: 1024,
		Metadata: map[string]string{
			"split.no":            "1",
			"split.count":         "2",
			"split.tensors.count": "3",
			"unsloth.reflink_pad": strings.Repeat(" ", 512),
		},
		Tensors: []TensorInfo{
			{Name: "blk.0.attn_kv_a_mqa.weight", Dims: []uint64{4, 4}, Type: 0, Offset: 0},
		},
	}
	set, err := mergeShardInfos(m, []*GGUFInfo{shard0, shard1})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := set.Merged.Metadata["unsloth.reflink_pad"]; ok {
		t.Fatal("reflink_pad must not land in merged metadata")
	}
	if _, err := loadArchModelShards(set); err == nil ||
		!strings.Contains(err.Error(), "blk.0.attn_kv_a_mqa.weight") ||
		!strings.Contains(err.Error(), "MLA") {
		t.Fatalf("loadArchModelShards err=%v, want named MLA refusal from shard 2 tensor", err)
	}
}
