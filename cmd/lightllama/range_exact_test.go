package main

// Regression tests for the verifier exactness gates of 2026-12-26:
// a 206 is only the requested weights when its Content-Range covers
// exactly the asked span (or a proven EOF tail), If-Range pins later
// fetches to the version earlier fetches saw, and tensor geometry
// never wraps or truncates a partial ggml block. All offline.

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestFetchRangeRejectsInexactContentRange(t *testing.T) {
	cases := map[string]struct {
		contentRange  string
		contentLength string // "" = let Go set it from the body
		body          string
	}{
		"wrong start, right length": {"bytes 100-103/1000", "", "abcd"},
		"span longer than asked":    {"bytes 0-7/1000", "", "abcdefgh"},
		"span shorter, not EOF":     {"bytes 0-1/1000", "", "ab"},
		"missing header":            {"", "", "abcd"},
		"malformed header":          {"bytes 0 - 3/1000", "", "abcd"},
		"signed header":             {"bytes +0-3/1000", "", "abcd"},
		"content-length disagrees":  {"bytes 0-3/1000", "8", "abcd"},
		"total hides EOF claim":     {"bytes 0-1/*", "", "ab"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.contentRange != "" {
					w.Header().Set("Content-Range", tc.contentRange)
				}
				if tc.contentLength != "" {
					w.Header().Set("Content-Length", tc.contentLength)
				}
				w.WriteHeader(http.StatusPartialContent)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()
			if data, err := fetchRange(srv.URL+"/m.gguf", 0, 4); err == nil {
				t.Fatalf("inexact range accepted: %q", data)
			}
		})
	}
}

// The legitimate shapes must keep working: exact span, EOF tail, and
// a total the server hides ("*") on an exact span.
func TestFetchRangeAcceptsExactAndEOFTail(t *testing.T) {
	data := []byte("0123456789")
	srv := headerTestRangeServer(t, data)
	defer srv.Close()
	got, err := fetchRange(srv.URL, 2, 4)
	if err != nil || string(got) != "2345" {
		t.Fatalf("exact: %q err=%v", got, err)
	}
	got, err = fetchRange(srv.URL, 8, 100)
	if err != nil || string(got) != "89" {
		t.Fatalf("eof tail: %q err=%v", got, err)
	}
	star := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Range", "bytes 0-3/*")
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write([]byte("abcd"))
	}))
	defer star.Close()
	if got, err = fetchRange(star.URL, 0, 4); err != nil || string(got) != "abcd" {
		t.Fatalf("star total exact: %q err=%v", got, err)
	}
}

// If-Range: the validator learned from the first fetch is sent on
// the next, and a file that changed behind the URL (server answers
// 200 to the If-Range request, or 206 with a different strong ETag
// ignoring If-Range) is refused instead of mixing versions.
func TestFetchRangeIfRangePinsVersion(t *testing.T) {
	data := cdnTestData(4096)
	var etag atomic.Value
	etag.Store(`"v1"`)
	var sawIfRange atomic.Value
	sawIfRange.Store("")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawIfRange.Store(r.Header.Get("If-Range"))
		if ir := r.Header.Get("If-Range"); ir != "" && ir != etag.Load().(string) {
			w.Header().Set("ETag", etag.Load().(string))
			w.WriteHeader(http.StatusOK) // RFC: validator mismatch -> full body
			_, _ = w.Write(data)
			return
		}
		w.Header().Set("ETag", etag.Load().(string))
		http.ServeContent(w, r, "m.gguf", time.Unix(0, 0), bytes.NewReader(data))
	}))
	defer srv.Close()
	url := srv.URL + "/m.gguf"
	if _, err := fetchRange(url, 0, 16); err != nil {
		t.Fatal(err)
	}
	if got := sawIfRange.Load().(string); got != "" {
		t.Fatalf("first fetch sent If-Range %q before learning a validator", got)
	}
	if _, err := fetchRange(url, 16, 16); err != nil {
		t.Fatal(err)
	}
	if got := sawIfRange.Load().(string); got != `"v1"` {
		t.Fatalf("second fetch If-Range=%q, want learned strong ETag", got)
	}
	etag.Store(`"v2"`) // same URL, new bytes
	if _, err := fetchRange(url, 32, 16); err == nil ||
		!strings.Contains(err.Error(), "changed") {
		t.Fatalf("changed file accepted: err=%v", err)
	}
}

// A server that ignores If-Range but reveals a different strong
// ETag on the 206 is caught by the validator comparison.
func TestFetchRangeRejectsValidatorChangeOn206(t *testing.T) {
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		w.Header().Set("ETag", fmt.Sprintf(`"v%d"`, n))
		w.Header().Set("Content-Range", "bytes 0-3/1000")
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write([]byte("abcd"))
	}))
	defer srv.Close()
	url := srv.URL + "/m.gguf"
	if _, err := fetchRange(url, 0, 4); err != nil {
		t.Fatal(err)
	}
	if _, err := fetchRange(url, 0, 4); err == nil ||
		!strings.Contains(err.Error(), "validator changed") {
		t.Fatalf("206 with new ETag accepted: err=%v", err)
	}
}

func TestTensorBytesOverflowAndAlignment(t *testing.T) {
	cases := []struct {
		name string
		t    TensorInfo
		want uint64
	}{
		{"exact Q8_0", TensorInfo{Dims: []uint64{64, 64}, Type: 8}, 64 * 64 / 32 * 34},
		{"partial block", TensorInfo{Dims: []uint64{100}, Type: 8}, 0},
		{"partial block, total multiple only via rows", TensorInfo{Dims: []uint64{100, 32}, Type: 8}, 100 * 32 / 32 * 34},
		{"zero dim", TensorInfo{Dims: []uint64{0, 64}, Type: 8}, 0},
		{"elems overflow uint64", TensorInfo{Dims: []uint64{1 << 32, 1 << 32}, Type: 0}, 0},
		{"bytes overflow int64", TensorInfo{Dims: []uint64{31, 1 << 58}, Type: 8}, 0},
		{"F32 bytes overflow int64", TensorInfo{Dims: []uint64{1 << 62}, Type: 0}, 0},
		{"unknown type", TensorInfo{Dims: []uint64{256}, Type: 99}, 0},
		{"scalar F32", TensorInfo{Dims: nil, Type: 0}, 4},
		{"scalar quantized", TensorInfo{Dims: nil, Type: 8}, 0},
	}
	for _, tc := range cases {
		if got := tensorBytes(tc.t); got != tc.want {
			t.Errorf("%s: tensorBytes=%d want %d", tc.name, got, tc.want)
		}
		if got := tensorBytes(tc.t); got > math.MaxInt64 {
			t.Errorf("%s: tensorBytes %d overflows int64 cast", tc.name, got)
		}
	}
	if n := tensorElements(TensorInfo{Dims: []uint64{1 << 32, 1 << 32}}); n != 0 {
		t.Errorf("tensorElements overflow = %d, want 0", n)
	}
	// Offset overflow must not wrap to a fetchable start.
	st := shardTensor{Tensor: TensorInfo{Name: "x", Offset: math.MaxUint64}, DataStart: 32}
	if st.absOffset() != -1 {
		t.Errorf("absOffset overflow = %d, want -1", st.absOffset())
	}
	if _, err := tensorAbsStart(&GGUFInfo{DataStart: 32}, st.Tensor); err == nil {
		t.Error("tensorAbsStart accepted overflowing offset")
	}
}

// general.alignment is load-bearing (it sets DataStart): invalid
// values fail the parse instead of silently defaulting to 32.
func TestParseGGUFAlignmentValidation(t *testing.T) {
	build := func(alignment string) []byte {
		var buf bytes.Buffer
		w := func(v any) { _ = binary.Write(&buf, binary.LittleEndian, v) }
		str := func(s string) { w(uint64(len(s))); buf.WriteString(s) }
		buf.WriteString("GGUF")
		w(uint32(3))
		w(uint64(0)) // tensors
		if alignment == "" {
			w(uint64(0)) // metadata
			return buf.Bytes()
		}
		w(uint64(1))
		str("general.alignment")
		w(uint32(4)) // uint32
		var v uint32
		_, _ = fmt.Sscanf(alignment, "%d", &v)
		w(v)
		return buf.Bytes()
	}
	if info, err := parseGGUF(build("")); err != nil || info.DataStart%32 != 0 {
		t.Fatalf("absent alignment: data_start=%v err=%v", info, err)
	}
	if info, err := parseGGUF(build("64")); err != nil || info.DataStart%64 != 0 {
		t.Fatalf("alignment 64: data_start=%v err=%v", info, err)
	}
	for _, bad := range []string{"0", "24", "3", "2097152"} {
		if _, err := parseGGUF(build(bad)); err == nil {
			t.Errorf("alignment %s accepted", bad)
		}
	}
}

// Download resume: If-Range from the sidecar, exact Content-Range
// start, and a changed file rewrites whole instead of appending.
func TestDownloadResumeIfRangeAndExactRange(t *testing.T) {
	data := cdnTestData(10000)
	var etag atomic.Value
	etag.Store(`"v1"`)
	var sawIfRange atomic.Value
	sawIfRange.Store("")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawIfRange.Store(r.Header.Get("If-Range"))
		w.Header().Set("ETag", etag.Load().(string))
		http.ServeContent(w, r, "m.gguf", time.Unix(0, 0), bytes.NewReader(data))
	}))
	defer srv.Close()
	dir := t.TempDir()
	dest := filepath.Join(dir, "m.gguf")

	// Interrupted first download: partial + validator sidecar.
	if err := os.WriteFile(dest+".part", data[:4000], 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dest+".part.validator", []byte(`"v1"`+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := download(srv.URL+"/m.gguf", dest); err != nil {
		t.Fatal(err)
	}
	if got := sawIfRange.Load().(string); got != `"v1"` {
		t.Fatalf("resume If-Range=%q, want sidecar validator", got)
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("resumed file differs: %d bytes err=%v", len(got), err)
	}
	if _, err := os.Stat(dest + ".part.validator"); !os.IsNotExist(err) {
		t.Fatalf("validator sidecar left behind: %v", err)
	}

	// Changed file: partial from v1, server now v2. If-Range
	// mismatch -> 200 -> whole rewrite, never an appended mix.
	_ = os.Remove(dest)
	etag.Store(`"v2"`)
	if err := os.WriteFile(dest+".part", []byte("OLD-PREFIX"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dest+".part.validator", []byte(`"v1"`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := download(srv.URL+"/m.gguf", dest); err != nil {
		t.Fatal(err)
	}
	got, err = os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("changed-file download is a mix: %d bytes err=%v", len(got), err)
	}

	// A 206 whose Content-Range does not start at the resume offset
	// discards the partial and restarts whole.
	_ = os.Remove(dest)
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Range") != "" {
			w.Header().Set("Content-Range", "bytes 0-9999/10000")
			w.WriteHeader(http.StatusPartialContent)
			_, _ = w.Write(data)
			return
		}
		_, _ = w.Write(data)
	}))
	defer bad.Close()
	if err := os.WriteFile(dest+".part", data[:4000], 0o600); err != nil {
		t.Fatal(err)
	}
	if err := download(bad.URL+"/m.gguf", dest); err != nil {
		t.Fatal(err)
	}
	got, err = os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("wrong-range resume file differs: %d bytes err=%v", len(got), err)
	}
}
