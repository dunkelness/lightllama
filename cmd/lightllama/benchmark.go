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
// incl. resolve+session load+encode), decode/overall tok/s, sampled
// RSS, cache hits/misses/hit-rate, CDN/served/SSD bytes and
// MB/token, plus the phase breakdown (resolve / session_load =
// header+tokenizer+trunk / prompt_encode / prefill_first_token =
// trunk+experts+lm-head+compute / decode_rest). The parent adds
// what a process cannot measure about itself: wall time and child
// peak RSS from wait4 rusage (real RSS on Linux AND macOS, where
// /proc sampling is unavailable), cache-dir bytes before/after each
// run, and incl-load CDN totals (load-phase fetches included).
// Warm medians exclude the cold run, always, and carry min/max.
//
// Cold isolation is enforced, not assumed: the child environment is
// sanitized (every inherited LIGHTLLAMA_*/OLLAMA_*/COLI_* knob is
// stripped — LIGHTLLAMA_LOCAL_MODELS or LIGHTLLAMA_EXPERT_TRACE_PRIOR
// would otherwise serve/seed from outside the isolated home and
// silently warm the "cold" run), HOME/XDG/TMPDIR point inside the
// isolated home for cold modes, a cold home equal to the real
// LIGHTLLAMA_HOME is refused, and a local .gguf model path is
// refused in cold modes unless --allow-local-model (then the report
// marks cold_valid=false). Knobs the user wants measured are passed
// explicitly with --env KEY=VAL (LIGHTLLAMA_* only, isolation
// breakers rejected) and recorded in the report. If the cold run
// still records local hits, cold_valid=false with a warning.
// --timeout bounds each child (giant-model mode): on timeout/error
// the partial report is still printed, the failed run is recorded
// with its cache delta, and the command exits non-zero.
// Protocol and published numbers: docs/benchmark.md.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

const benchmarkUsage = `usage:
  lightllama benchmark <model> [--mode cold-warm|cold|warm] [--repeat R]
      [--prompt TEXT] [--chat] [--max-new N] [--home DIR] [--keep-home]
      [--timeout SECONDS] [--env KEY=VAL ...] [--allow-local-model]
      [--json|--markdown]
Cold = fresh process + empty isolated cache home (CDN fetch included);
warm = fresh process + populated SSD cache. Default cold-warm: 1 cold
run + R warm repeats (default R=3), greedy, raw prompt "hello",
--max-new 16. --chat uses the chat template instead of the raw prompt.
--home DIR pins the isolated home (cold modes require it empty);
--keep-home keeps the temp home. The real cache is never deleted.
Child env is sanitized (inherited LIGHTLLAMA_* stripped; HOME/XDG
isolated in cold modes): pass measured knobs explicitly, e.g.
--env LIGHTLLAMA_MEM_LIMIT_MB=4096. --timeout bounds each child
(giant models: --max-new 4 --timeout 1800); a timed-out run still
prints the partial report and exits non-zero.
Per run: TTFT (incl. load), phase breakdown, total, tok/s, child
peak RSS (rusage), CDN bytes/fetches incl. load, MB/token, SSD
delta, cache hit rate, local hits. Warm median+range excludes the
cold run. See docs/benchmark.md.`

type benchmarkOptions struct {
	Model, Prompt, Mode, Home string
	Raw, KeepHome             bool
	JSON, Markdown            bool
	AllowLocalModel           bool
	MaxNew, Repeat            int
	TimeoutSeconds            int // per child; 0 = unbounded
	Env                       map[string]string
}

// benchmarkEnvBreakers would serve or seed weights from outside the
// isolated home (or move the home itself): never allowed via --env.
var benchmarkEnvBreakers = map[string]bool{
	"LIGHTLLAMA_HOME": true, "LIGHTLLAMA_LOCAL_MODELS": true,
	"LIGHTLLAMA_EXPERT_TRACE_PRIOR": true, "LIGHTLLAMA_EXPERT_TRACE": true,
}

func parseBenchmarkEnvFlag(v string, into map[string]string) error {
	k, val, ok := strings.Cut(v, "=")
	if !ok || k == "" || strings.ContainsAny(val, "\n\r\x00") {
		return fmt.Errorf("benchmark: --env %q (want KEY=VAL)", v)
	}
	if benchmarkEnvBreakers[k] {
		return fmt.Errorf("benchmark: --env %s breaks cold isolation and is refused", k)
	}
	if !strings.HasPrefix(k, "LIGHTLLAMA_") && k != "GOMEMLIMIT" && k != "GOMAXPROCS" {
		return fmt.Errorf("benchmark: --env %s (only LIGHTLLAMA_*, GOMEMLIMIT, GOMAXPROCS may be pinned)", k)
	}
	into[k] = val
	return nil
}

func parseBenchmarkArgs(args []string) (benchmarkOptions, error) {
	o := benchmarkOptions{Prompt: "hello", Mode: "cold-warm", Raw: true, MaxNew: 16, Repeat: 3, Env: map[string]string{}}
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
		case "--allow-local-model":
			o.AllowLocalModel = true
		case "--env":
			if v, err = next(); err != nil {
				return o, err
			}
			if err := parseBenchmarkEnvFlag(v, o.Env); err != nil {
				return o, err
			}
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
		case "--max-new", "--repeat", "--timeout":
			if v, err = next(); err != nil {
				return o, err
			}
			n, cerr := strconv.Atoi(v)
			if cerr != nil || n < 1 {
				return o, fmt.Errorf("benchmark: %s %q (want positive integer)", a, v)
			}
			switch a {
			case "--max-new":
				o.MaxNew = n
			case "--repeat":
				o.Repeat = n
			case "--timeout":
				o.TimeoutSeconds = n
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
	// Sanity caps: a benchmark is a bounded measurement, not a soak
	// test; giant models use small --max-new plus --timeout.
	if o.MaxNew > 1024 || o.Repeat > 20 || o.TimeoutSeconds > 86400 {
		return o, fmt.Errorf("benchmark: --max-new <= 1024, --repeat <= 20, --timeout <= 86400 (got %d/%d/%d)", o.MaxNew, o.Repeat, o.TimeoutSeconds)
	}
	if o.Mode != "warm" && !o.AllowLocalModel && isLocalGGUFSpec(o.Model) {
		return o, fmt.Errorf("benchmark: model %q is a local .gguf path; a cold run would serve weights from disk, not the CDN (use --mode warm, or --allow-local-model to measure it labelled cold_valid=false)", o.Model)
	}
	return o, nil
}

// isLocalGGUFSpec reports whether the model argument itself names a
// local file (absolute or relative .gguf path), which localModelPath
// would serve in place regardless of the isolated cache home.
func isLocalGGUFSpec(model string) bool {
	return strings.HasSuffix(strings.ToLower(model), ".gguf") &&
		(filepath.IsAbs(model) || strings.Contains(model, "/") || strings.Contains(model, `\`))
}

// benchmarkChildResult is one fresh-process metrics bench run.
type benchmarkChildResult struct {
	Report            metricsReport
	WallSeconds       float64
	ChildPeakRSSBytes int64 // wait4 rusage; 0 when unavailable (Windows)
	TimedOut          bool
	GPUDispatch       string // child stderr counter line, opt-in
}

// benchmarkRunner executes one repetition against cacheHome. Injected
// in tests; production spawns this binary.
type benchmarkRunner func(o benchmarkOptions, cacheHome string) (benchmarkChildResult, error)

// benchmarkChildEnv builds the child's environment from base:
// inherited LIGHTLLAMA_*/OLLAMA_*/COLI_* knobs are stripped (they
// change numbers or break isolation), then LIGHTLLAMA_HOME and the
// explicitly pinned --env knobs are set. With isolateHome (cold
// modes, or a pinned --home), HOME/XDG_*/TMPDIR/HF_HOME also point
// inside the isolated home so no other cache can warm the run.
// Proxy variables and HF_TOKEN pass through (CDN access may need
// them); their presence is recorded in the report, never values of
// secrets. Pure: fixture-tested.
func benchmarkChildEnv(base []string, cacheHome string, pinned map[string]string, isolateHome bool) []string {
	strip := func(k string) bool {
		if strings.HasPrefix(k, "LIGHTLLAMA_") || strings.HasPrefix(k, "OLLAMA_") || strings.HasPrefix(k, "COLI_") {
			return true
		}
		if isolateHome {
			switch k {
			case "HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "TMPDIR", "HF_HOME", "TRANSFORMERS_CACHE":
				return true
			}
		}
		return false
	}
	out := make([]string, 0, len(base)+8)
	for _, kv := range base {
		k, _, ok := strings.Cut(kv, "=")
		if ok && !strip(k) {
			out = append(out, kv)
		}
	}
	out = append(out, "LIGHTLLAMA_HOME="+cacheHome)
	if isolateHome {
		homeDir := filepath.Join(cacheHome, ".benchmark-home")
		out = append(out,
			"HOME="+homeDir,
			"XDG_CACHE_HOME="+filepath.Join(homeDir, ".cache"),
			"XDG_DATA_HOME="+filepath.Join(homeDir, ".local", "share"),
			"XDG_CONFIG_HOME="+filepath.Join(homeDir, ".config"),
			"TMPDIR="+filepath.Join(homeDir, "tmp"),
			"HF_HOME="+filepath.Join(homeDir, ".cache", "huggingface"),
		)
	}
	keys := make([]string, 0, len(pinned))
	for k := range pinned {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		out = append(out, k+"="+pinned[k])
	}
	return out
}

func benchmarkIsolateHome(o benchmarkOptions) bool {
	return o.Mode != "warm" || o.Home != ""
}

// benchmarkGPUDispatch extracts only the child counter footer, not
// arbitrary stderr (which may contain unrelated diagnostics).
func benchmarkGPUDispatch(stderr string) string {
	var result string
	for _, line := range strings.Split(stderr, "\n") {
		if v, ok := strings.CutPrefix(strings.TrimSpace(line), "gpu-dispatch: "); ok {
			result = v
		}
	}
	return result
}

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
	ctx := context.Background()
	var cancel context.CancelFunc
	if o.TimeoutSeconds > 0 {
		ctx, cancel = context.WithTimeout(ctx, time.Duration(o.TimeoutSeconds)*time.Second)
		defer cancel()
	}
	cmd := exec.CommandContext(ctx, exe, argv...)
	cmd.Env = benchmarkChildEnv(os.Environ(), cacheHome, o.Env, benchmarkIsolateHome(o))
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	start := time.Now()
	runErr := cmd.Run()
	res := benchmarkChildResult{WallSeconds: time.Since(start).Seconds()}
	if o.Env["LIGHTLLAMA_GPU_STATS"] == "1" {
		res.GPUDispatch = benchmarkGPUDispatch(stderr.String())
		if res.GPUDispatch == "" {
			res.GPUDispatch = "no child dispatch counters emitted"
		}
	}
	if cmd.ProcessState != nil {
		res.ChildPeakRSSBytes = childPeakRSSBytes(cmd.ProcessState)
	}
	if runErr != nil {
		tail := strings.TrimSpace(stderr.String())
		if len(tail) > 500 {
			tail = tail[len(tail)-500:]
		}
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			res.TimedOut = true
			return res, fmt.Errorf("benchmark child timed out after %ds (bounded mode; cache state at kill is in the report): %s", o.TimeoutSeconds, tail)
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
	Label             string  `json:"label"` // cold | warm-N | warm-as-found-N
	WallSeconds       float64 `json:"wall_s"`
	ChildPeakRSSBytes int64   `json:"child_peak_rss_bytes,omitempty"`
	PeakRSSBestBytes  int64   `json:"peak_rss_best_bytes,omitempty"` // max(rusage, sampled, VmHWM, load sampler)
	CacheBytesBefore  int64   `json:"cache_bytes_before"`
	CacheBytesAfter   int64   `json:"cache_bytes_after"`
	CacheDeltaBytes   int64   `json:"cache_delta_bytes"`
	LoadSeconds       float64 `json:"load_s"`
	// Incl-load totals: load phases + generation phases. The old
	// generation-only cdn_bytes understated cold cost by every
	// header/tokenizer/trunk fetch during session load.
	CDNBytesInclLoad      int64          `json:"cdn_bytes_incl_load"`
	CDNFetchesInclLoad    int64          `json:"cdn_fetches_incl_load"`
	CDNMBPerTokenInclLoad float64        `json:"cdn_mb_per_token_incl_load,omitempty"`
	CacheHitRateInclLoad  float64        `json:"cache_hit_rate_incl_load"`
	LocalHitsInclLoad     int64          `json:"local_hits_incl_load"`
	Phases                []metricsPhase `json:"phases,omitempty"` // load phases + run phases
	Error                 string         `json:"error,omitempty"`
	TimedOut              bool           `json:"timed_out,omitempty"`
	GPUDispatch           string         `json:"gpu_dispatch,omitempty"`
	Run                   metricsRun     `json:"run"`
	Report                metricsReport  `json:"report"`
}

type benchmarkReport struct {
	Model           string            `json:"model"`
	Mode            string            `json:"mode"`
	Prompt          string            `json:"prompt"`
	RawPrompt       bool              `json:"raw_prompt"`
	MaxNew          int               `json:"max_new"`
	Version         string            `json:"version"`
	StartedAt       string            `json:"started_at"`
	OSArch          string            `json:"os_arch"`
	CPUs            int               `json:"cpus"`
	CacheHome       string            `json:"cache_home"`
	CacheHomeKept   bool              `json:"cache_home_kept"`
	Env             map[string]string `json:"env,omitempty"` // pinned --env knobs (inherited LIGHTLLAMA_* stripped)
	TimeoutSeconds  int               `json:"timeout_s,omitempty"`
	ProxyEnvPresent []string          `json:"proxy_env_present,omitempty"` // names only
	HFTokenPresent  bool              `json:"hf_token_present,omitempty"`
	LoadAvg1Start   float64           `json:"loadavg1_start,omitempty"`
	LoadAvg1End     float64           `json:"loadavg1_end,omitempty"`
	GOMAXPROCS      int               `json:"gomaxprocs"`
	// ColdValid is set only when a cold run happened: false means
	// local weights served part of it (not a pure CDN-cold number).
	ColdValid         *bool          `json:"cold_valid,omitempty"`
	Warnings          []string       `json:"warnings,omitempty"`
	Error             string         `json:"error,omitempty"` // set on partial (failed/timed-out) reports
	Deterministic     bool           `json:"deterministic"`
	Runs              []benchmarkRun `json:"runs"`
	WarmRuns          int            `json:"warm_runs"`
	WarmMedianTTFT    float64        `json:"warm_median_ttft_incl_load_s,omitempty"`
	WarmTTFTMin       float64        `json:"warm_ttft_incl_load_min_s,omitempty"`
	WarmTTFTMax       float64        `json:"warm_ttft_incl_load_max_s,omitempty"`
	WarmMedianDecode  float64        `json:"warm_median_decode_tok_s,omitempty"`
	WarmDecodeMin     float64        `json:"warm_decode_min_tok_s,omitempty"`
	WarmDecodeMax     float64        `json:"warm_decode_max_tok_s,omitempty"`
	WarmMedianOverall float64        `json:"warm_median_overall_tok_s,omitempty"`
	WarmMedianRSS     float64        `json:"warm_median_peak_rss_best_bytes,omitempty"`
	WarmMedianCDNMB   float64        `json:"warm_median_cdn_mb_per_token_incl_load,omitempty"`
	WarmMedianHitRate float64        `json:"warm_median_cache_hit_rate_incl_load,omitempty"`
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
		GOMAXPROCS: runtime.GOMAXPROCS(0), LoadAvg1Start: loadAvg1(),
		Env: o.Env, TimeoutSeconds: o.TimeoutSeconds,
		HFTokenPresent: os.Getenv("HF_TOKEN") != "",
		Deterministic:  true,
	}
	for _, k := range []string{"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"} {
		if os.Getenv(k) != "" {
			rep.ProxyEnvPresent = append(rep.ProxyEnvPresent, k)
		}
	}
	if len(rep.ProxyEnvPresent) > 0 {
		rep.Warnings = append(rep.Warnings, "proxy env present ("+strings.Join(rep.ProxyEnvPresent, ",")+"): CDN path is proxied")
	}
	cacheHome := o.Home
	switch {
	case o.Mode == "warm" && cacheHome == "":
		cacheHome = home()
		rep.CacheHomeKept = true
	case o.Mode == "warm":
		rep.CacheHomeKept = true
	case cacheHome != "":
		// Cold modes: never the real home (its cache/models would
		// warm the run, and benchmark must not write there as "cold").
		if abs, err := filepath.Abs(cacheHome); err == nil {
			if realAbs, err := filepath.Abs(home()); err == nil && abs == realAbs {
				return fmt.Errorf("benchmark: --home %s is the real LIGHTLLAMA_HOME; a cold run needs an isolated empty home (nothing was touched)", cacheHome)
			}
		}
		// The home must start empty. Refuse, never delete.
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
	if benchmarkIsolateHome(o) {
		// HOME/XDG/TMPDIR targets for the sanitized child env.
		for _, sub := range []string{".benchmark-home/tmp", ".benchmark-home/.cache", ".benchmark-home/.config", ".benchmark-home/.local/share"} {
			if err := os.MkdirAll(filepath.Join(cacheHome, filepath.FromSlash(sub)), 0o755); err != nil {
				return err
			}
		}
	}
	if o.Mode != "warm" {
		rep.Warnings = append(rep.Warnings, "cold is n=1 by construction: report it as a single cold sample, never averaged with warm")
	}

	var firstTokens []int
	var runErr error
	for _, label := range benchmarkPlan(o) {
		before := dirBytes(filepath.Join(cacheHome, "cache"))
		if label == "cold" && before != 0 {
			// Belt and braces: the empty-home check above makes
			// this unreachable unless something raced us.
			return fmt.Errorf("benchmark: cold cache dir already holds %d bytes; refusing to label this cold", before)
		}
		child, err := runner(o, cacheHome)
		after := dirBytes(filepath.Join(cacheHome, "cache"))
		br := benchmarkRun{
			Label: label, WallSeconds: child.WallSeconds,
			ChildPeakRSSBytes: child.ChildPeakRSSBytes,
			CacheBytesBefore:  before, CacheBytesAfter: after,
			CacheDeltaBytes: after - before,
			LoadSeconds:     child.Report.LoadSeconds,
			TimedOut:        child.TimedOut,
			GPUDispatch:     child.GPUDispatch,
			Report:          child.Report,
		}
		if len(child.Report.Runs) == 1 {
			run := child.Report.Runs[0]
			run.CacheState = label
			br.Run = run
			br.Phases = append(append([]metricsPhase(nil), child.Report.Phases...), run.Phases...)
			tot := sumMetricsPhases(br.Phases)
			br.CDNBytesInclLoad = tot.CDNBytes
			br.CDNFetchesInclLoad = tot.CDNFetches
			br.CacheHitRateInclLoad = tot.CacheHitRate
			br.LocalHitsInclLoad = tot.LocalHits
			if run.Generated > 0 {
				br.CDNMBPerTokenInclLoad = float64(tot.CDNBytes) / 1e6 / float64(run.Generated)
			}
			br.PeakRSSBestBytes = child.ChildPeakRSSBytes
			for _, rss := range []int64{run.PeakRSSBytes, run.HWMBytes, child.Report.LoadPeakRSSBytes} {
				if rss > br.PeakRSSBestBytes {
					br.PeakRSSBestBytes = rss
				}
			}
			if firstTokens == nil {
				firstTokens = run.Tokens
			} else if !equalInts(firstTokens, run.Tokens) {
				rep.Deterministic = false
			}
			if label == "cold" {
				valid := tot.LocalHits == 0 && child.Report.LocalModelPath == ""
				rep.ColdValid = &valid
				if !valid {
					rep.Warnings = append(rep.Warnings, fmt.Sprintf("cold run served %d local hits (local_model_path=%q): NOT a pure CDN-cold number", tot.LocalHits, child.Report.LocalModelPath))
				}
			}
			if strings.HasPrefix(label, "warm") && tot.CDNBytes > 0 {
				rep.Warnings = append(rep.Warnings, fmt.Sprintf("%s still fetched %d CDN bytes incl. load: cache was not fully warm for this prompt", label, tot.CDNBytes))
			}
			rep.Warnings = append(rep.Warnings, child.Report.Warnings...)
		}
		if err != nil {
			// Bounded/giant mode: keep the failed run (wall, RSS,
			// cache delta at kill) and print the partial report;
			// later labels would measure a different cache state.
			br.Error = err.Error()
			rep.Runs = append(rep.Runs, br)
			runErr = fmt.Errorf("benchmark %s run: %w", label, err)
			rep.Error = runErr.Error()
			break
		}
		rep.Runs = append(rep.Runs, br)
	}
	rep.LoadAvg1End = loadAvg1()

	// Warm median: warm-labelled runs only; the cold run is reported
	// on its own row and never averaged in.
	var ttft, decode, overall, rss, cdnMB, hit []float64
	for _, r := range rep.Runs {
		if !strings.HasPrefix(r.Label, "warm") || r.Error != "" {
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
		if r.PeakRSSBestBytes > 0 {
			rss = append(rss, float64(r.PeakRSSBestBytes))
		}
		cdnMB = append(cdnMB, r.CDNMBPerTokenInclLoad)
		hit = append(hit, r.CacheHitRateInclLoad)
	}
	rep.WarmMedianTTFT = medianFloat(ttft)
	rep.WarmTTFTMin, rep.WarmTTFTMax = spreadFloat(ttft)
	rep.WarmMedianDecode = medianFloat(decode)
	rep.WarmDecodeMin, rep.WarmDecodeMax = spreadFloat(decode)
	rep.WarmMedianOverall = medianFloat(overall)
	rep.WarmMedianRSS = medianFloat(rss)
	rep.WarmMedianCDNMB = medianFloat(cdnMB)
	rep.WarmMedianHitRate = medianFloat(hit)
	if rep.WarmRuns > 0 && rep.WarmRuns < 3 {
		rep.Warnings = append(rep.Warnings, fmt.Sprintf("warm median over n=%d: use --repeat >= 3 for a publishable median+range", rep.WarmRuns))
	}
	// Child warnings repeat per run; dedupe for the headline list
	// (per-run reports keep their own copies).
	seen := map[string]bool{}
	deduped := rep.Warnings[:0]
	for _, w := range rep.Warnings {
		if !seen[w] {
			seen[w] = true
			deduped = append(deduped, w)
		}
	}
	rep.Warnings = deduped

	switch {
	case o.JSON:
		data, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Fprintln(out, string(data))
	case o.Markdown:
		printBenchmarkMarkdown(out, &rep)
	default:
		printBenchmarkText(out, &rep)
	}
	return runErr
}

func mib(b float64) float64 { return b / (1024 * 1024) }

func printBenchmarkText(out io.Writer, rep *benchmarkReport) {
	coldValid := "n/a"
	if rep.ColdValid != nil {
		coldValid = strconv.FormatBool(*rep.ColdValid)
	}
	fmt.Fprintf(out, "benchmark model=%s mode=%s prompt=%q raw=%v max_new=%d timeout_s=%d env=%v version=%s os_arch=%s cpus=%d gomaxprocs=%d loadavg1_start=%.2f loadavg1_end=%.2f cache_home=%s kept=%v deterministic=%v cold_valid=%s started_at=%s\n",
		rep.Model, rep.Mode, rep.Prompt, rep.RawPrompt, rep.MaxNew, rep.TimeoutSeconds, rep.Env, rep.Version, rep.OSArch, rep.CPUs, rep.GOMAXPROCS, rep.LoadAvg1Start, rep.LoadAvg1End, rep.CacheHome, rep.CacheHomeKept, rep.Deterministic, coldValid, rep.StartedAt)
	for _, r := range rep.Runs {
		fmt.Fprintf(out, "%s: wall_s=%.3f load_s=%.3f ttft_s=%.3f ttft_incl_load_s=%.3f total_s=%.3f generated=%d decode_tok_s=%.3f overall_tok_s=%.3f child_peak_rss_bytes=%d peak_rss_best_bytes=%d sampled_peak_rss_bytes=%d load_peak_rss_bytes=%d cache_hits=%d cache_misses=%d local_hits_incl_load=%d cache_hit_rate_incl_load=%.3f cdn_bytes=%d cdn_bytes_incl_load=%d cdn_fetches_incl_load=%d cdn_mb_per_token_incl_load=%.4f served_mb_per_token=%.4f ssd_delta_bytes=%d cache_delta_bytes=%d timed_out=%v error=%q text=%q\n",
			r.Label, r.WallSeconds, r.LoadSeconds, r.Run.TTFTSeconds, r.Run.TTFTInclLoadSecs, r.Run.TotalSeconds,
			r.Run.Generated, r.Run.DecodeTokPerS, r.Run.OverallTokPerS, r.ChildPeakRSSBytes, r.PeakRSSBestBytes, r.Run.PeakRSSBytes, r.Report.LoadPeakRSSBytes,
			r.Run.CacheHits, r.Run.CacheMisses, r.LocalHitsInclLoad, r.CacheHitRateInclLoad, r.Run.CDNBytes, r.CDNBytesInclLoad, r.CDNFetchesInclLoad,
			r.CDNMBPerTokenInclLoad, r.Run.ServedMBPerToken, r.Run.SSDDirDelta, r.CacheDeltaBytes, r.TimedOut, r.Error, r.Run.Text)
		if r.GPUDispatch != "" {
			fmt.Fprintf(out, "gpu-dispatch %s: %s\n", r.Label, r.GPUDispatch)
		}
		for _, ph := range r.Phases {
			printMetricsPhase(out, r.Label, ph)
		}
	}
	for _, w := range rep.Warnings {
		fmt.Fprintf(out, "warning: %s\n", w)
	}
	if rep.Error != "" {
		fmt.Fprintf(out, "error: %s (partial report above)\n", rep.Error)
	}
	if rep.WarmRuns > 0 {
		fmt.Fprintf(out, "warm_median runs=%d ttft_incl_load_s=%.3f ttft_range_s=[%.3f,%.3f] decode_tok_s=%.3f decode_range_tok_s=[%.3f,%.3f] overall_tok_s=%.3f peak_rss_best_mib=%.1f cdn_mb_per_token_incl_load=%.4f cache_hit_rate_incl_load=%.3f (cold run excluded)\n",
			rep.WarmRuns, rep.WarmMedianTTFT, rep.WarmTTFTMin, rep.WarmTTFTMax, rep.WarmMedianDecode, rep.WarmDecodeMin, rep.WarmDecodeMax, rep.WarmMedianOverall,
			mib(rep.WarmMedianRSS), rep.WarmMedianCDNMB, rep.WarmMedianHitRate)
	}
}

func printBenchmarkMarkdown(out io.Writer, rep *benchmarkReport) {
	fmt.Fprintf(out, "Benchmark `%s` mode=%s raw_prompt=%v prompt=%q max_new=%d timeout_s=%d, %s %s, version %s, %s. Cold and warm never averaged; CDN incl. session load.\n\n",
		rep.Model, rep.Mode, rep.RawPrompt, rep.Prompt, rep.MaxNew, rep.TimeoutSeconds, rep.OSArch, rep.StartedAt, rep.Version, "greedy temp 0")
	fmt.Fprintln(out, "| Run | TTFT incl. load (s) | Total (s) | Tokens | Decode tok/s | Overall tok/s | Peak RSS (MiB) | CDN incl. load (MB) | CDN fetches | CDN MB/token | SSD delta (MB) | Cache hit incl. load | Local hits |")
	fmt.Fprintln(out, "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
	for _, r := range rep.Runs {
		label := r.Label
		if r.Error != "" {
			label += " (FAILED)"
		}
		fmt.Fprintf(out, "| %s | %.3f | %.3f | %d | %.3f | %.3f | %.1f | %.2f | %d | %.4f | %.2f | %.1f%% | %d |\n",
			label, r.Run.TTFTInclLoadSecs, r.Run.TotalSeconds, r.Run.Generated,
			r.Run.DecodeTokPerS, r.Run.OverallTokPerS, mib(float64(r.PeakRSSBestBytes)),
			float64(r.CDNBytesInclLoad)/1e6, r.CDNFetchesInclLoad, r.CDNMBPerTokenInclLoad,
			float64(r.CacheDeltaBytes)/1e6, r.CacheHitRateInclLoad*100, r.LocalHitsInclLoad)
	}
	if rep.WarmRuns > 0 {
		fmt.Fprintf(out, "| **warm median (n=%d, TTFT range %.3f-%.3f s)** | **%.3f** | | | **%.3f** | **%.3f** | **%.1f** | | | **%.4f** | | **%.1f%%** | |\n",
			rep.WarmRuns, rep.WarmTTFTMin, rep.WarmTTFTMax, rep.WarmMedianTTFT, rep.WarmMedianDecode, rep.WarmMedianOverall,
			mib(rep.WarmMedianRSS), rep.WarmMedianCDNMB, rep.WarmMedianHitRate*100)
	}
	// Phase breakdown: where cold TTFT actually went.
	fmt.Fprintln(out, "\n| Run | Phase | Seconds | CDN (MB) | CDN fetches | Cache hit | Local hits |")
	fmt.Fprintln(out, "|---|---|---|---|---|---|---|")
	for _, r := range rep.Runs {
		for _, ph := range r.Phases {
			fmt.Fprintf(out, "| %s | %s | %.3f | %.2f | %d | %.1f%% | %d |\n",
				r.Label, ph.Name, ph.Seconds, float64(ph.CDNBytes)/1e6, ph.CDNFetches, ph.CacheHitRate*100, ph.LocalHits)
		}
	}
	for _, r := range rep.Runs {
		if r.GPUDispatch != "" {
			fmt.Fprintf(out, "\nGPU dispatch (%s): %s\n", r.Label, r.GPUDispatch)
		}
	}
	for _, w := range rep.Warnings {
		fmt.Fprintf(out, "\n> Warning: %s\n", w)
	}
	if rep.Error != "" {
		fmt.Fprintf(out, "\n> Error (partial report): %s\n", rep.Error)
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
