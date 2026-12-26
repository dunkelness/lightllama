package main

// `lightllama benchmark <model>` — reproducible cold/warm benchmark.
//
// Why a separate command when `metrics bench` exists: metrics bench
// repeats inside one process (run 1 may be cold, the rest share RAM
// and SSD), which is right for validation but mixes cache states.
// benchmark runs every repetition as a FRESH PROCESS (cold RAM/KV
// each time) against a controlled cache home:
//
//   --mode cold-warm (default): isolated EMPTY LIGHTLLAMA_HOME;
//       run 1 = cold (empty SSD cache, CDN fetch included), then
//       --repeat warm runs against the cache run 1 populated.
//       The user's real cache is never touched or deleted.
//   --mode cold: isolated empty home, the single cold run only.
//   --mode warm: the existing cache home as found; --repeat runs,
//       labelled warm-as-found (state recorded, not assumed empty).
//
// --home DIR pins the isolated home (kept afterwards for inspection
// or a later warm rerun); for cold modes it must be empty or not
// exist — benchmark refuses a non-empty "cold" home rather than
// deleting anything. Without --home the isolated home is a temp dir
// removed at the end (--keep-home keeps it and prints the path).
//
// Each child is `metrics bench --repeat 1 --logits none --json`
// (greedy, temperature 0, raw prompt by default), so per-run numbers
// are exactly the metrics harness numbers: TTFT (generation and
// incl. session load), decode/overall tok/s, sampled RSS, cache
// hits/misses/hit-rate, CDN/served/SSD bytes and MB/token. The
// parent adds what a process cannot measure about itself: wall time
// and child peak RSS from wait4 rusage (real RSS on Linux AND
// macOS, where /proc sampling is unavailable), plus cache-dir bytes
// before/after each run. Warm medians exclude the cold run, always.
// Protocol and published numbers: docs/benchmark.md.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

const benchmarkUsage = `usage:
  lightllama benchmark <model> [--mode cold-warm|cold|warm] [--repeat R]
      [--prompt TEXT] [--chat] [--max-new N] [--home DIR] [--keep-home]
      [--json|--markdown]
Cold = fresh process + empty isolated cache home (CDN fetch included);
warm = fresh process + populated SSD cache. Default cold-warm: 1 cold
run + R warm repeats (default R=3), greedy, raw prompt "hello",
--max-new 16. --chat uses the chat template instead of the raw prompt.
--home DIR pins the isolated home (cold modes require it empty);
--keep-home keeps the temp home. The real cache is never deleted.
Per run: TTFT (incl. load), total, tok/s, child peak RSS (rusage),
CDN MB and MB/token, SSD delta, cache hit rate. Warm median excludes
the cold run. See docs/benchmark.md.`

type benchmarkOptions struct {
	Model, Prompt, Mode, Home string
	Raw, KeepHome             bool
	JSON, Markdown            bool
	MaxNew, Repeat            int
}

func parseBenchmarkArgs(args []string) (benchmarkOptions, error) {
	o := benchmarkOptions{Prompt: "hello", Mode: "cold-warm", Raw: true, MaxNew: 16, Repeat: 3}
	var positional []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		next := func() (string, error) {
			if i+1 >= len(args) {
				return "", fmt.Errorf("benchmark: %s needs a value\n%s", a, benchmarkUsage)
			}
			i++
			return args[i], nil
		}
		var err error
		var v string
		switch a {
		case "--chat":
			o.Raw = false
		case "--raw":
			o.Raw = true
		case "--json":
			o.JSON = true
		case "--markdown":
			o.Markdown = true
		case "--keep-home":
			o.KeepHome = true
		case "--prompt":
			if o.Prompt, err = next(); err != nil {
				return o, err
			}
		case "--mode":
			if o.Mode, err = next(); err != nil {
				return o, err
			}
		case "--home":
			if o.Home, err = next(); err != nil {
				return o, err
			}
		case "--max-new", "--repeat":
			if v, err = next(); err != nil {
				return o, err
			}
			n, cerr := strconv.Atoi(v)
			if cerr != nil || n < 1 {
				return o, fmt.Errorf("benchmark: %s %q (want positive integer)", a, v)
			}
			if a == "--max-new" {
				o.MaxNew = n
			} else {
				o.Repeat = n
			}
		default:
			if strings.HasPrefix(a, "--") {
				return o, fmt.Errorf("benchmark: unknown flag %s\n%s", a, benchmarkUsage)
			}
			positional = append(positional, a)
		}
	}
	if len(positional) != 1 {
		return o, fmt.Errorf("benchmark: want exactly one model\n%s", benchmarkUsage)
	}
	o.Model = positional[0]
	switch o.Mode {
	case "cold-warm", "cold", "warm":
	default:
		return o, fmt.Errorf("benchmark: --mode %q (want cold-warm|cold|warm)", o.Mode)
	}
	if o.JSON && o.Markdown {
		return o, fmt.Errorf("benchmark: --json and --markdown are mutually exclusive")
	}
	return o, nil
}

// benchmarkChildResult is one fresh-process metrics bench run.
type benchmarkChildResult struct {
	Report            metricsReport
	WallSeconds       float64
	ChildPeakRSSBytes int64 // wait4 rusage; 0 when unavailable (Windows)
}

// benchmarkRunner executes one repetition against cacheHome. Injected
// in tests; production spawns this binary.
type benchmarkRunner func(o benchmarkOptions, cacheHome string) (benchmarkChildResult, error)

func runBenchmarkChild(o benchmarkOptions, cacheHome string) (benchmarkChildResult, error) {
	exe, err := os.Executable()
	if err != nil {
		return benchmarkChildResult{}, err
	}
	argv := []string{"metrics", "bench", o.Model,
		"--prompt", o.Prompt, "--max-new", strconv.Itoa(o.MaxNew),
		"--repeat", "1", "--logits", "none", "--json"}
	if o.Raw {
		argv = append(argv, "--raw")
	}
	cmd := exec.Command(exe, argv...)
	cmd.Env = append(os.Environ(), "LIGHTLLAMA_HOME="+cacheHome)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	start := time.Now()
	runErr := cmd.Run()
	res := benchmarkChildResult{WallSeconds: time.Since(start).Seconds()}
	if cmd.ProcessState != nil {
		res.ChildPeakRSSBytes = childPeakRSSBytes(cmd.ProcessState)
	}
	if runErr != nil {
		tail := strings.TrimSpace(stderr.String())
		if len(tail) > 500 {
			tail = tail[len(tail)-500:]
		}
		return res, fmt.Errorf("benchmark child %v: %w: %s", argv, runErr, tail)
	}
	if err := json.Unmarshal(stdout.Bytes(), &res.Report); err != nil {
		return res, fmt.Errorf("benchmark: parse child metrics JSON: %w", err)
	}
	if len(res.Report.Runs) != 1 {
		return res, fmt.Errorf("benchmark: child reported %d runs, want 1", len(res.Report.Runs))
	}
	return res, nil
}

type benchmarkRun struct {
	Label             string        `json:"label"` // cold | warm-N | warm-as-found-N
	WallSeconds       float64       `json:"wall_s"`
	ChildPeakRSSBytes int64         `json:"child_peak_rss_bytes,omitempty"`
	CacheBytesBefore  int64         `json:"cache_bytes_before"`
	CacheBytesAfter   int64         `json:"cache_bytes_after"`
	CacheDeltaBytes   int64         `json:"cache_delta_bytes"`
	LoadSeconds       float64       `json:"load_s"`
	Run               metricsRun    `json:"run"`
	Report            metricsReport `json:"report"`
}

type benchmarkReport struct {
	Model             string         `json:"model"`
	Mode              string         `json:"mode"`
	Prompt            string         `json:"prompt"`
	RawPrompt         bool           `json:"raw_prompt"`
	MaxNew            int            `json:"max_new"`
	Version           string         `json:"version"`
	StartedAt         string         `json:"started_at"`
	OSArch            string         `json:"os_arch"`
	CPUs              int            `json:"cpus"`
	CacheHome         string         `json:"cache_home"`
	CacheHomeKept     bool           `json:"cache_home_kept"`
	Deterministic     bool           `json:"deterministic"`
	Runs              []benchmarkRun `json:"runs"`
	WarmRuns          int            `json:"warm_runs"`
	WarmMedianTTFT    float64        `json:"warm_median_ttft_incl_load_s,omitempty"`
	WarmMedianDecode  float64        `json:"warm_median_decode_tok_s,omitempty"`
	WarmMedianOverall float64        `json:"warm_median_overall_tok_s,omitempty"`
	WarmMedianRSS     float64        `json:"warm_median_child_peak_rss_bytes,omitempty"`
	WarmMedianCDNMB   float64        `json:"warm_median_cdn_mb_per_token,omitempty"`
	WarmMedianHitRate float64        `json:"warm_median_cache_hit_rate,omitempty"`
}

// dirBytes is cacheDirBytes for an arbitrary home (the child's home
// may not be this process's home()).
func dirBytes(root string) int64 {
	var total int64
	_ = filepath.Walk(root, func(_ string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() {
			total += info.Size()
		}
		return nil
	})
	return total
}

// benchmarkPlan is the labelled run sequence for a mode: cold first
// (never averaged into warm), then warm repeats.
func benchmarkPlan(o benchmarkOptions) []string {
	switch o.Mode {
	case "cold":
		return []string{"cold"}
	case "warm":
		labels := make([]string, o.Repeat)
		for i := range labels {
			labels[i] = fmt.Sprintf("warm-as-found-%d", i+1)
		}
		return labels
	default: // cold-warm
		labels := []string{"cold"}
		for i := 0; i < o.Repeat; i++ {
			labels = append(labels, fmt.Sprintf("warm-%d", i+1))
		}
		return labels
	}
}

func runBenchmark(o benchmarkOptions, runner benchmarkRunner, out io.Writer) error {
	rep := benchmarkReport{
		Model: o.Model, Mode: o.Mode, Prompt: o.Prompt, RawPrompt: o.Raw,
		MaxNew: o.MaxNew, Version: buildVersion(),
		StartedAt: time.Now().UTC().Format(time.RFC3339),
		OSArch:    runtime.GOOS + "/" + runtime.GOARCH, CPUs: runtime.NumCPU(),
		Deterministic: true,
	}
	cacheHome := o.Home
	switch {
	case o.Mode == "warm" && cacheHome == "":
		cacheHome = home()
		rep.CacheHomeKept = true
	case o.Mode == "warm":
		rep.CacheHomeKept = true
	case cacheHome != "":
		// Cold modes: the home must start empty. Refuse, never delete.
		if entries, err := os.ReadDir(cacheHome); err == nil && len(entries) > 0 {
			return fmt.Errorf("benchmark: --home %s is not empty; a cold run needs an empty home (nothing was deleted)", cacheHome)
		}
		if err := os.MkdirAll(cacheHome, 0o755); err != nil {
			return err
		}
		rep.CacheHomeKept = true
	default:
		tmp, err := os.MkdirTemp("", "lightllama-benchmark-*")
		if err != nil {
			return err
		}
		cacheHome = tmp
		rep.CacheHomeKept = o.KeepHome
		if !o.KeepHome {
			defer os.RemoveAll(tmp)
		}
	}
	rep.CacheHome = cacheHome

	var firstTokens []int
	for _, label := range benchmarkPlan(o) {
		before := dirBytes(filepath.Join(cacheHome, "cache"))
		child, err := runner(o, cacheHome)
		if err != nil {
			return fmt.Errorf("benchmark %s run: %w", label, err)
		}
		after := dirBytes(filepath.Join(cacheHome, "cache"))
		run := child.Report.Runs[0]
		run.CacheState = label
		rep.Runs = append(rep.Runs, benchmarkRun{
			Label: label, WallSeconds: child.WallSeconds,
			ChildPeakRSSBytes: child.ChildPeakRSSBytes,
			CacheBytesBefore:  before, CacheBytesAfter: after,
			CacheDeltaBytes: after - before,
			LoadSeconds:     child.Report.LoadSeconds,
			Run:             run, Report: child.Report,
		})
		if firstTokens == nil {
			firstTokens = run.Tokens
		} else if !equalInts(firstTokens, run.Tokens) {
			rep.Deterministic = false
		}
	}

	// Warm median: warm-labelled runs only; the cold run is reported
	// on its own row and never averaged in.
	var ttft, decode, overall, rss, cdnMB, hit []float64
	for _, r := range rep.Runs {
		if !strings.HasPrefix(r.Label, "warm") {
			continue
		}
		rep.WarmRuns++
		if r.Run.TTFTInclLoadSecs > 0 {
			ttft = append(ttft, r.Run.TTFTInclLoadSecs)
		}
		if r.Run.DecodeTokPerS > 0 {
			decode = append(decode, r.Run.DecodeTokPerS)
		}
		if r.Run.OverallTokPerS > 0 {
			overall = append(overall, r.Run.OverallTokPerS)
		}
		if r.ChildPeakRSSBytes > 0 {
			rss = append(rss, float64(r.ChildPeakRSSBytes))
		}
		cdnMB = append(cdnMB, r.Run.CDNMBPerToken)
		hit = append(hit, r.Run.CacheHitRate)
	}
	rep.WarmMedianTTFT = medianFloat(ttft)
	rep.WarmMedianDecode = medianFloat(decode)
	rep.WarmMedianOverall = medianFloat(overall)
	rep.WarmMedianRSS = medianFloat(rss)
	rep.WarmMedianCDNMB = medianFloat(cdnMB)
	rep.WarmMedianHitRate = medianFloat(hit)

	switch {
	case o.JSON:
		data, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Fprintln(out, string(data))
	case o.Markdown:
		printBenchmarkMarkdown(out, &rep)
	default:
		printBenchmarkText(out, &rep)
	}
	return nil
}

func mib(b float64) float64 { return b / (1024 * 1024) }

func printBenchmarkText(out io.Writer, rep *benchmarkReport) {
	fmt.Fprintf(out, "benchmark model=%s mode=%s prompt=%q raw=%v max_new=%d version=%s os_arch=%s cpus=%d cache_home=%s kept=%v deterministic=%v started_at=%s\n",
		rep.Model, rep.Mode, rep.Prompt, rep.RawPrompt, rep.MaxNew, rep.Version, rep.OSArch, rep.CPUs, rep.CacheHome, rep.CacheHomeKept, rep.Deterministic, rep.StartedAt)
	for _, r := range rep.Runs {
		fmt.Fprintf(out, "%s: wall_s=%.3f load_s=%.3f ttft_s=%.3f ttft_incl_load_s=%.3f total_s=%.3f generated=%d decode_tok_s=%.3f overall_tok_s=%.3f child_peak_rss_bytes=%d sampled_peak_rss_bytes=%d cache_hits=%d cache_misses=%d cache_hit_rate=%.3f cdn_bytes=%d cdn_mb_per_token=%.4f served_mb_per_token=%.4f ssd_delta_bytes=%d cache_delta_bytes=%d text=%q\n",
			r.Label, r.WallSeconds, r.LoadSeconds, r.Run.TTFTSeconds, r.Run.TTFTInclLoadSecs, r.Run.TotalSeconds,
			r.Run.Generated, r.Run.DecodeTokPerS, r.Run.OverallTokPerS, r.ChildPeakRSSBytes, r.Run.PeakRSSBytes,
			r.Run.CacheHits, r.Run.CacheMisses, r.Run.CacheHitRate, r.Run.CDNBytes, r.Run.CDNMBPerToken,
			r.Run.ServedMBPerToken, r.Run.SSDDirDelta, r.CacheDeltaBytes, r.Run.Text)
	}
	if rep.WarmRuns > 0 {
		fmt.Fprintf(out, "warm_median runs=%d ttft_incl_load_s=%.3f decode_tok_s=%.3f overall_tok_s=%.3f child_peak_rss_mib=%.1f cdn_mb_per_token=%.4f cache_hit_rate=%.3f (cold run excluded)\n",
			rep.WarmRuns, rep.WarmMedianTTFT, rep.WarmMedianDecode, rep.WarmMedianOverall,
			mib(rep.WarmMedianRSS), rep.WarmMedianCDNMB, rep.WarmMedianHitRate)
	}
}

func printBenchmarkMarkdown(out io.Writer, rep *benchmarkReport) {
	fmt.Fprintf(out, "Benchmark `%s` mode=%s raw_prompt=%v prompt=%q max_new=%d, %s %s, version %s, %s. Cold and warm never averaged.\n\n",
		rep.Model, rep.Mode, rep.RawPrompt, rep.Prompt, rep.MaxNew, rep.OSArch, rep.StartedAt, rep.Version, "greedy temp 0")
	fmt.Fprintln(out, "| Run | TTFT incl. load (s) | Total (s) | Tokens | Decode tok/s | Overall tok/s | Peak RSS (MiB) | CDN (MB) | CDN MB/token | SSD delta (MB) | Cache hit |")
	fmt.Fprintln(out, "|---|---|---|---|---|---|---|---|---|---|---|")
	for _, r := range rep.Runs {
		rss := float64(r.ChildPeakRSSBytes)
		if rss == 0 {
			rss = float64(r.Run.PeakRSSBytes)
		}
		fmt.Fprintf(out, "| %s | %.3f | %.3f | %d | %.3f | %.3f | %.1f | %.2f | %.4f | %.2f | %.1f%% |\n",
			r.Label, r.Run.TTFTInclLoadSecs, r.Run.TotalSeconds, r.Run.Generated,
			r.Run.DecodeTokPerS, r.Run.OverallTokPerS, mib(rss),
			float64(r.Run.CDNBytes)/1e6, r.Run.CDNMBPerToken,
			float64(r.CacheDeltaBytes)/1e6, r.Run.CacheHitRate*100)
	}
	if rep.WarmRuns > 0 {
		fmt.Fprintf(out, "| **warm median (n=%d)** | **%.3f** | | | **%.3f** | **%.3f** | **%.1f** | | **%.4f** | | **%.1f%%** |\n",
			rep.WarmRuns, rep.WarmMedianTTFT, rep.WarmMedianDecode, rep.WarmMedianOverall,
			mib(rep.WarmMedianRSS), rep.WarmMedianCDNMB, rep.WarmMedianHitRate*100)
	}
}

func runBenchmarkCommand(args []string, out io.Writer) error {
	if len(args) > 0 && (args[0] == "--help" || args[0] == "-h" || args[0] == "help") {
		fmt.Fprintln(out, benchmarkUsage)
		return nil
	}
	o, err := parseBenchmarkArgs(args)
	if err != nil {
		return err
	}
	return runBenchmark(o, runBenchmarkChild, out)
}
