package main

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestProgressBarDeterminateAndIndeterminate(t *testing.T) {
	if got := progressBar(0, 10, 0); got != "[░░░░░░░░░░]" {
		t.Errorf("0%% bar = %q", got)
	}
	if got := progressBar(0.5, 10, 0); got != "[█████░░░░░]" {
		t.Errorf("50%% bar = %q", got)
	}
	if got := progressBar(1, 10, 0); got != "[██████████]" {
		t.Errorf("100%% bar = %q", got)
	}
	if got := progressBar(2, 10, 0); got != "[██████████]" {
		t.Errorf("over-100%% bar = %q (must clamp)", got)
	}
	// Indeterminate: moves with tick, never full, never empty-ish.
	a, b := progressBar(-1, 16, 0), progressBar(-1, 16, 5)
	if a == b {
		t.Errorf("indeterminate bar does not move: %q", a)
	}
	if strings.Count(a, "█") == 0 || strings.Count(a, "█") >= 16 {
		t.Errorf("indeterminate bar = %q", a)
	}
}

func TestFormatGenStatusPrefillAndDecode(t *testing.T) {
	prefill := formatGenStatus(genStatusInput{
		Prefix: "[agent] step 2/20", Model: "qwen4:35b-a3b",
		Phase: "prefill", IOPhase: "CDN", Frac: 0.42,
		Layer: 11, Layers: 40, PromptPos: 30, PromptTokens: 72,
		Experts: []int{3, 7, 9}, CacheHits: 94, CacheMisses: 6,
		CDNBytes: 340 << 20, CDNRateBps: 2.1 * (1 << 20),
		Elapsed: 65 * time.Second, ETA: 80 * time.Second, ETAKnown: true,
	}, 0)
	for _, want := range []string{
		"[agent] step 2/20", "qwen4:35b-a3b", "prefill/CDN", "42%",
		"layer 12/40", "prompt 30/72", "experts[3,7,9]",
		"cache 94% (94✓/6)", "cdn 340.0 MiB", "elapsed 1m05s", "ETA 1m20s",
	} {
		if !strings.Contains(prefill, want) {
			t.Errorf("prefill status missing %q:\n%s", want, prefill)
		}
	}
	if strings.Contains(prefill, "\n") || strings.Contains(prefill, "waiting") {
		t.Errorf("status must be one line without waiting spam: %q", prefill)
	}

	decode := formatGenStatus(genStatusInput{
		Model: "qwen4:35b-a3b", Phase: "decode", IOPhase: "cache",
		Frac: 6.0 / 512, Layer: 4, Layers: 40,
		Generated: 6, MaxNew: 512, Elapsed: 40 * time.Second,
		TokPerS: 0.15, TokKnown: true, ETA: 3373 * time.Second, ETAKnown: true,
	}, 1)
	for _, want := range []string{"decode/cache", "layer 5/40", "token 6/512", "0.15 tok/s", "ETA 56m13s"} {
		if !strings.Contains(decode, want) {
			t.Errorf("decode status missing %q:\n%s", want, decode)
		}
	}

	// Unknowns are omitted, never invented: no %, no layer, no ETA.
	loading := formatGenStatus(genStatusInput{
		Model: "m", Phase: "loading", Frac: -1, Layer: -1,
		Elapsed: 3 * time.Second,
	}, 2)
	for _, banned := range []string{"%", "layer", "ETA", "tok/s", "experts"} {
		if strings.Contains(loading, banned) {
			t.Errorf("loading status invents %q: %s", banned, loading)
		}
	}
}

func TestGenProgressFrac(t *testing.T) {
	if f := genProgressFrac("prefill", 36, 0, 72, -1, 0, 0, 0); f != 0.5 {
		t.Errorf("prefill frac = %v", f)
	}
	// Running chunk counts layer-by-layer: 0 done + chunk 40 at
	// layer 20/40 of 80 prompt = 0.25.
	if f := genProgressFrac("prefill", 0, 40, 80, 20, 40, 0, 0); f != 0.25 {
		t.Errorf("prefill chunk frac = %v", f)
	}
	if f := genProgressFrac("decode", 0, 0, 0, -1, 0, 128, 512); f != 0.25 {
		t.Errorf("decode frac = %v", f)
	}
	for _, phase := range []string{"loading", "generating", "idle", ""} {
		if f := genProgressFrac(phase, 1, 1, 2, 1, 2, 1, 2); f != -1 {
			t.Errorf("%s frac = %v, want indeterminate", phase, f)
		}
	}
}

func TestStatusLineOneLineNoSpam(t *testing.T) {
	t.Setenv("LIGHTLLAMA_STATUS", "1") // force onto a buffer
	var buf bytes.Buffer
	live := startLiveStatus(&buf, 10*time.Millisecond, func(tick int) string {
		return "frame"
	})
	time.Sleep(55 * time.Millisecond)
	live.Printf("permanent\n")
	live.Stop()
	out := buf.String()
	// Identical frames dedupe to a single render; permanent line
	// prints once; Stop erases. No newline-terminated waiting spam.
	if n := strings.Count(out, "frame"); n != 1 {
		t.Errorf("identical frames rendered %d times:\n%q", n, out)
	}
	if !strings.Contains(out, "\r\x1b[2Kframe") || !strings.Contains(out, "permanent\n") {
		t.Errorf("status output = %q", out)
	}
	if strings.Count(out, "\n") != 1 {
		t.Errorf("only the permanent line may end in newline: %q", out)
	}
}

func TestStatusLineDisabledOnPipe(t *testing.T) {
	t.Setenv("LIGHTLLAMA_STATUS", "")
	var buf bytes.Buffer
	live := startLiveStatus(&buf, time.Millisecond, func(tick int) string {
		return "frame"
	})
	time.Sleep(20 * time.Millisecond)
	live.Stop()
	if buf.Len() != 0 {
		t.Errorf("pipe got status spam: %q", buf.String())
	}
	// Permanent lines still print on pipes.
	live.Printf("permanent\n")
	if buf.String() != "permanent\n" {
		t.Errorf("permanent line on pipe = %q", buf.String())
	}
	t.Setenv("LIGHTLLAMA_STATUS", "0")
	if statusLineEnabled(&buf) {
		t.Error("LIGHTLLAMA_STATUS=0 must disable")
	}
}

func TestFormatDownloadStatus(t *testing.T) {
	got := formatDownloadStatus("downloading x.tar.gz", 5<<20, 10<<20, 2*time.Second, 0)
	for _, want := range []string{"downloading x.tar.gz", "50%", "5.0 MiB/10.0 MiB", "ETA 2s", "elapsed 2s"} {
		if !strings.Contains(got, want) {
			t.Errorf("download status missing %q: %s", want, got)
		}
	}
	unknown := formatDownloadStatus("downloading x", 5<<20, -1, time.Second, 0)
	if strings.Contains(unknown, "%") || strings.Contains(unknown, "ETA") {
		t.Errorf("unknown-total download invents %%/ETA: %s", unknown)
	}
}

func TestUpdateGetWithProgressReportsBytes(t *testing.T) {
	payload := bytes.Repeat([]byte("x"), 200<<10)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "204800")
		_, _ = w.Write(payload)
	}))
	defer srv.Close()
	u := &updater{apiBase: srv.URL, client: srv.Client()}
	var lastDone, lastTotal int64
	calls := 0
	body, status, err := u.getWithProgress(context.Background(), srv.URL+"/asset", 1<<20,
		func(done, total int64) { lastDone, lastTotal, calls = done, total, calls+1 })
	if err != nil || status != http.StatusOK || len(body) != len(payload) {
		t.Fatalf("getWithProgress: status=%d len=%d err=%v", status, len(body), err)
	}
	if calls == 0 || lastDone != int64(len(payload)) || lastTotal != int64(len(payload)) {
		t.Errorf("progress calls=%d done=%d total=%d", calls, lastDone, lastTotal)
	}
}

func TestPullVisualSummary(t *testing.T) {
	cliTestEnv(t)
	spec := "https://huggingface.co/acme/tiny-llama-GGUF/resolve/main/tiny-Q4_K_M.gguf"
	inspect := func(m Model) (*shardSet, error) { return catalogTestSet(t, m, nil), nil }
	var out bytes.Buffer
	if err := runPullCommand([]string{spec}, &out, inspect); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"✓ pulled", "100%", "weights downloaded: no", "next: lightllama run", "success"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("pull output missing %q:\n%s", want, out.String())
		}
	}
	if strings.Contains(out.String(), "\r") {
		t.Errorf("pull to a pipe must not contain CR status spam:\n%q", out.String())
	}
}

func TestGenStatusSpeedVisibleAtNarrowWidth(t *testing.T) {
	line := formatGenStatus(genStatusInput{
		Prefix: "[agent] step 2/20", Model: "qwen4:35b-a3b", Phase: "decode",
		RecentTokPerS: 2.5, RecentKnown: true, TokPerS: 2.1, TokKnown: true,
		Experts: []int{1,2,3,4,5,6,7,8},
	}, 0)
	visible := truncateStatusRunes(line, 79)
	for _, want := range []string{"2.50 tok/s now", "2.10 tok/s avg"} {
		if !strings.Contains(visible, want) {
			t.Fatalf("rate %q hidden in %q", want, visible)
		}
	}
}

func TestChatSpeedSummary(t *testing.T) {
	got := formatChatSpeed(&turnStats{DecodeTokPerS: 2.5, GeneratedTokens: 32, TTFT: 3*time.Second, TTFTKnown: true})
	for _, want := range []string{"2.50 tok/s avg", "0.40 s/tok", "32 tokens", "TTFT 3s"} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in %q", want, got)
		}
	}
}
