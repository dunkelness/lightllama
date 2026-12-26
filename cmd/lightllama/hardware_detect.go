package main

// Unified hardware detection: CPU SIMD/cores/RAM plus the GPU stacks
// this machine might offer (Metal, NVIDIA CUDA, AMD ROCm, Vulkan),
// and the conservative backend choice that follows from it.
//
// Honesty rules, same as backend.go / internal/gpu:
//   - Detection is not execution. A detected GPU says a stack looks
//     present; it never claims a LightLlama kernel ran on it.
//   - KernelValidated is set only from a caller-supplied
//     hwMeasurement marked Validated (e.g. a gpu-selftest / bench
//     result produced on this machine). Detection alone, env vars,
//     loader libraries and marketing names never set it.
//   - The choice is CPU unless a GPU is detected AND its kernel
//     binding is compiled into this binary AND that binding has a
//     resident-buffer path AND a validated measurement says it is
//     faster than the measured CPU baseline (or no CPU baseline was
//     supplied, which the reason then states). ROCm has no kernel
//     binding in internal/gpu today, and the CUDA/Vulkan bindings
//     have no resident path yet, so both are detected and reported
//     but never chosen until those facts change; the probe carries
//     compiled/resident as injectable facts so the choice logic
//     does not need rewriting when they do.
//
// Everything environment-shaped goes through hwProbe so the whole
// report is unit-testable on a GPU-less VM with fake tool output,
// fake sysfs and fake env. detectHardware() is the real-probe,
// no-measurements entry point and therefore always chooses CPU.

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/dunkelness/lightllama/internal/gpu"
)

// Backend kinds used across the report. "rocm" is detection-only
// today (no internal/gpu kind); the rest mirror gpu.Kind strings.
const (
	hwBackendCPU    = "cpu"
	hwBackendMetal  = "metal"
	hwBackendCUDA   = "cuda"
	hwBackendROCm   = "rocm"
	hwBackendVulkan = "vulkan"
)

// hwEvidence grades how a GPU stack was detected, weakest first.
// A hint (env var, loader library, tool binary that failed to run)
// never makes Detected true on its own.
type hwEvidence string

const (
	hwEvidenceNone         hwEvidence = "none"
	hwEvidenceHint         hwEvidence = "hint"
	hwEvidencePresent      hwEvidence = "present"       // device node / sysfs / platform guarantee
	hwEvidenceToolVerified hwEvidence = "tool-verified" // vendor tool enumerated a device
)

func (e hwEvidence) rank() int {
	switch e {
	case hwEvidenceHint:
		return 1
	case hwEvidencePresent:
		return 2
	case hwEvidenceToolVerified:
		return 3
	}
	return 0
}

// hwCPUInfo is the CPU side of the report. Zero counts/bytes mean
// "not probed on this platform", never a guess.
type hwCPUInfo struct {
	Model             string   `json:"model,omitempty"`
	Arch              string   `json:"arch"`
	LogicalCores      int      `json:"logical_cores"`
	PhysicalCores     int      `json:"physical_cores,omitempty"` // 0 = unknown
	PerfCores         int      `json:"perf_cores,omitempty"`     // Apple P-cores; 0 = unknown/n-a
	Workers           int      `json:"workers"`                  // computeWorkers budget (GOMAXPROCS/env)
	SIMD              string   `json:"simd"`                     // kernel set this binary actually dispatches
	SIMDWidthF32      int      `json:"simd_width_f32"`           // f32 lanes per vector op (1 = scalar)
	Features          []string `json:"features,omitempty"`       // CPU features seen (cpuinfo/baseline), not all have kernels
	RAMBytes          int64    `json:"ram_bytes,omitempty"`      // 0 = unknown (e.g. windows: no pure-Go probe)
	RAMAvailableBytes int64    `json:"ram_available_bytes,omitempty"`
	RAMSource         string   `json:"ram_source,omitempty"`
}

// hwGPUInfo is one GPU stack's detection result. The report always
// carries all four kinds in metal/cuda/rocm/vulkan order so shape
// is stable for JSON consumers.
type hwGPUInfo struct {
	Kind            string     `json:"kind"`
	Vendor          string     `json:"vendor,omitempty"`
	Name            string     `json:"name,omitempty"`
	Detected        bool       `json:"detected"`
	Evidence        hwEvidence `json:"evidence"`
	VRAMBytes       int64      `json:"vram_bytes,omitempty"` // largest single device; 0 = unknown/unified
	UnifiedMemory   bool       `json:"unified_memory,omitempty"`
	Compiled        bool       `json:"compiled"`         // kernel binding compiled into this binary
	ResidentCapable bool       `json:"resident_capable"` // compiled AND binding keeps weights resident
	KernelValidated bool       `json:"kernel_validated"` // only from a validated hwMeasurement
	Detail          string     `json:"detail"`
	Sources         []string   `json:"sources,omitempty"`
}

// hwMeasurement is caller-supplied performance evidence, typically
// from gpu-selftest/bench on this machine. Validated means the
// backend's output was correctness-checked against the CPU
// reference on this hardware; a bare timing without that check
// must leave it false and will not move the choice off CPU.
type hwMeasurement struct {
	Backend      string  `json:"backend"` // cpu|metal|cuda|rocm|vulkan
	Validated    bool    `json:"validated"`
	TokensPerSec float64 `json:"tokens_per_sec"`
	Samples      int     `json:"samples"`
	Source       string  `json:"source,omitempty"` // e.g. "gpu-selftest metal 2026-12-26"
}

// usable reports whether the measurement carries any speed signal.
func (m hwMeasurement) usable() bool { return m.Samples >= 1 && m.TokensPerSec > 0 }

// hwChoice is the backend decision plus why every detected GPU was
// or was not picked. Measured is true only when validated
// measurements actually decided it; otherwise Conservative is true
// and Backend is cpu.
type hwChoice struct {
	Backend      string   `json:"backend"`
	Measured     bool     `json:"measured"`
	Conservative bool     `json:"conservative"`
	Reason       string   `json:"reason"`
	Rejected     []string `json:"rejected,omitempty"` // one entry per GPU not chosen, with the reason
}

// hwReport is the full detection result.
type hwReport struct {
	OS     string      `json:"os"`
	Arch   string      `json:"arch"`
	CPU    hwCPUInfo   `json:"cpu"`
	GPUs   []hwGPUInfo `json:"gpus"`
	Choice hwChoice    `json:"choice"`
}

// hwProbe abstracts every environment touch so detection is
// testable without the hardware. Nil funcs are treated as
// "absent/failing" by detectHardwareWith, so tests only fill the
// fields a case exercises.
type hwProbe struct {
	goos, goarch string
	numCPU       func() int
	gomaxprocs   func() int
	workers      func() int
	getenv       func(string) string
	lookupEnv    func(string) (string, bool) // distinguishes unset from set-but-empty (CUDA_VISIBLE_DEVICES="")
	lookPath     func(string) (string, error)
	stat         func(string) error
	readFile     func(string) ([]byte, error)
	readDir      func(string) ([]string, error) // entry names only
	run          func(name string, args ...string) (string, error)
	simdName     func() string
	compiled     func() []string        // kernel kinds compiled into this binary
	resident     func(kind string) bool // binding design keeps weights resident
	hostRAM      func() (memBytes int64, perfCores int)
}

func (p hwProbe) withDefaults() hwProbe {
	if p.numCPU == nil {
		p.numCPU = func() int { return 0 }
	}
	if p.gomaxprocs == nil {
		p.gomaxprocs = func() int { return 0 }
	}
	if p.workers == nil {
		p.workers = func() int { return 0 }
	}
	if p.getenv == nil {
		p.getenv = func(string) string { return "" }
	}
	if p.lookupEnv == nil {
		p.lookupEnv = func(string) (string, bool) { return "", false }
	}
	if p.lookPath == nil {
		p.lookPath = func(name string) (string, error) { return "", fmt.Errorf("%s not on PATH (unprobed)", name) }
	}
	if p.stat == nil {
		p.stat = func(path string) error { return fmt.Errorf("%s absent (unprobed)", path) }
	}
	if p.readFile == nil {
		p.readFile = func(path string) ([]byte, error) { return nil, fmt.Errorf("%s unreadable (unprobed)", path) }
	}
	if p.readDir == nil {
		p.readDir = func(path string) ([]string, error) { return nil, fmt.Errorf("%s unreadable (unprobed)", path) }
	}
	if p.run == nil {
		p.run = func(name string, args ...string) (string, error) {
			return "", fmt.Errorf("%s not run (unprobed)", name)
		}
	}
	if p.simdName == nil {
		p.simdName = func() string { return "go scalar (unprobed)" }
	}
	if p.compiled == nil {
		p.compiled = func() []string { return nil }
	}
	if p.resident == nil {
		p.resident = func(string) bool { return false }
	}
	if p.hostRAM == nil {
		p.hostRAM = func() (int64, int) { return 0, 0 }
	}
	return p
}

// realHWProbe wires the probe to this machine. Tool runs are
// time-boxed and output-capped: detection must never hang doctor
// or a startup path on a wedged driver tool.
func realHWProbe() hwProbe {
	return hwProbe{
		goos: runtime.GOOS, goarch: runtime.GOARCH,
		numCPU:     runtime.NumCPU,
		gomaxprocs: func() int { return runtime.GOMAXPROCS(0) },
		workers:    computeWorkers,
		getenv:     os.Getenv,
		lookupEnv:  os.LookupEnv,
		lookPath:   exec.LookPath,
		stat: func(path string) error {
			_, err := os.Stat(path)
			return err
		},
		readFile: os.ReadFile,
		readDir: func(path string) ([]string, error) {
			entries, err := os.ReadDir(path)
			if err != nil {
				return nil, err
			}
			names := make([]string, 0, len(entries))
			for _, e := range entries {
				names = append(names, e.Name())
			}
			return names, nil
		},
		run: func(name string, args ...string) (string, error) {
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			out, err := exec.CommandContext(ctx, name, args...).CombinedOutput()
			if len(out) > 1<<20 {
				out = out[:1<<20]
			}
			return string(out), err
		},
		simdName: simdName,
		compiled: func() []string {
			kinds := gpu.CompiledKinds()
			out := make([]string, 0, len(kinds))
			for _, k := range kinds {
				out = append(out, string(k))
			}
			return out
		},
		// Mirrors internal/gpu today: the Metal binding implements
		// resident buffers, CUDA/Vulkan do not yet, ROCm has no
		// binding at all. Update here when that changes.
		resident: func(kind string) bool { return kind == hwBackendMetal },
		hostRAM:  hostProfile,
	}
}

// detectHardware probes this machine with no measurements, so the
// choice is always the conservative CPU route.
func detectHardware() hwReport { return detectHardwareWith(realHWProbe(), nil) }

// detectHardwareMeasured is detectHardware plus caller-supplied
// validated measurements (gpu-selftest/bench) for the choice.
func detectHardwareMeasured(measurements []hwMeasurement) hwReport {
	return detectHardwareWith(realHWProbe(), measurements)
}

// detectHardwareWith is the testable core: probe + measurements in,
// full report out. It performs no I/O beyond the probe.
func detectHardwareWith(p hwProbe, measurements []hwMeasurement) hwReport {
	p = p.withDefaults()
	compiled := map[string]bool{}
	for _, k := range p.compiled() {
		compiled[strings.ToLower(strings.TrimSpace(k))] = true
	}
	cards := hwDRMCards(p)
	gpus := []hwGPUInfo{
		hwDetectMetal(p),
		hwDetectCUDA(p, cards),
		hwDetectROCm(p, cards),
		hwDetectVulkan(p, cards),
	}
	for i := range gpus {
		gpus[i].Compiled = compiled[gpus[i].Kind]
		gpus[i].ResidentCapable = gpus[i].Compiled && p.resident(gpus[i].Kind)
		for _, m := range measurements {
			if m.Backend == gpus[i].Kind && m.Validated && m.usable() {
				gpus[i].KernelValidated = true
			}
		}
	}
	return hwReport{
		OS: p.goos, Arch: p.goarch,
		CPU:    hwDetectCPU(p),
		GPUs:   gpus,
		Choice: chooseHWBackend(gpus, measurements),
	}
}

// String is the one-line doctor summary.
func (r hwReport) String() string {
	parts := make([]string, 0, len(r.GPUs))
	for _, g := range r.GPUs {
		state := "not-detected"
		if g.Detected {
			state = "detected/" + string(g.Evidence)
		}
		extra := ""
		if g.Compiled {
			extra += ",compiled"
		}
		if g.ResidentCapable {
			extra += ",resident"
		}
		if g.KernelValidated {
			extra += ",kernel-validated"
		}
		parts = append(parts, fmt.Sprintf("%s=%s%s", g.Kind, state, extra))
	}
	return fmt.Sprintf("hw=%s/%s cpu=%q cores=%d physical=%d workers=%d simd=%s ram=%d gpu=[%s] choice=%s (%s)",
		r.OS, r.Arch, r.CPU.Model, r.CPU.LogicalCores, r.CPU.PhysicalCores, r.CPU.Workers,
		r.CPU.SIMD, r.CPU.RAMBytes, strings.Join(parts, "; "), r.Choice.Backend, r.Choice.Reason)
}

// --- choice ---------------------------------------------------------------

// chooseHWBackend picks the fastest eligible GPU by validated
// measurement, else CPU. Eligible means detected + compiled +
// resident-capable + validated measurement; anything less is
// reported in Rejected with the exact missing piece instead of
// being silently skipped or optimistically chosen.
func chooseHWBackend(gpus []hwGPUInfo, measurements []hwMeasurement) hwChoice {
	byBackend := map[string]hwMeasurement{}
	for _, m := range measurements {
		m.Backend = strings.ToLower(strings.TrimSpace(m.Backend))
		if prev, ok := byBackend[m.Backend]; !ok || m.TokensPerSec > prev.TokensPerSec {
			byBackend[m.Backend] = m
		}
	}
	// CPU speed baseline: correctness is the reference itself, so a
	// usable timing counts without the Validated flag.
	cpuMeas, hasCPU := byBackend[hwBackendCPU]
	if hasCPU && !cpuMeas.usable() {
		hasCPU = false
	}

	priority := map[string]int{hwBackendMetal: 0, hwBackendCUDA: 1, hwBackendROCm: 2, hwBackendVulkan: 3}
	var best *hwGPUInfo
	var bestMeas hwMeasurement
	reject := map[string]string{}
	for i := range gpus {
		g := &gpus[i]
		m, hasMeas := byBackend[g.Kind]
		var missing []string
		if !g.Detected {
			missing = append(missing, "not detected ("+g.Detail+")")
		}
		if !g.Compiled {
			missing = append(missing, "no kernel binding compiled into this binary")
		} else if !g.ResidentCapable {
			missing = append(missing, "binding has no resident-buffer path yet (per-launch re-upload dispatch is not used)")
		}
		switch {
		case !hasMeas:
			missing = append(missing, "no validated measurement on this hardware (detection is not execution)")
		case !m.Validated:
			missing = append(missing, "measurement not correctness-validated")
		case !m.usable():
			missing = append(missing, "measurement unusable (needs samples>=1 and tokens/sec>0)")
		}
		if len(missing) > 0 {
			if g.Detected || hasMeas {
				reject[g.Kind] = strings.Join(missing, "; ")
			}
			continue
		}
		if best == nil || m.TokensPerSec > bestMeas.TokensPerSec ||
			(m.TokensPerSec == bestMeas.TokensPerSec && priority[g.Kind] < priority[best.Kind]) {
			if best != nil {
				reject[best.Kind] = fmt.Sprintf("validated at %.2f tok/s, slower than %s at %.2f tok/s",
					bestMeas.TokensPerSec, g.Kind, m.TokensPerSec)
			}
			best, bestMeas = g, m
			delete(reject, g.Kind)
		} else {
			reject[g.Kind] = fmt.Sprintf("validated at %.2f tok/s, slower than %s at %.2f tok/s",
				m.TokensPerSec, best.Kind, bestMeas.TokensPerSec)
		}
	}

	choice := hwChoice{Backend: hwBackendCPU, Conservative: true}
	switch {
	case best != nil && (!hasCPU || bestMeas.TokensPerSec > cpuMeas.TokensPerSec):
		choice.Backend, choice.Measured, choice.Conservative = best.Kind, true, false
		choice.Reason = fmt.Sprintf("%s validated at %.2f tok/s over %d sample(s)%s",
			best.Kind, bestMeas.TokensPerSec, bestMeas.Samples, hwMeasSource(bestMeas))
		if hasCPU {
			choice.Reason += fmt.Sprintf(", faster than measured CPU %.2f tok/s", cpuMeas.TokensPerSec)
		} else {
			choice.Reason += "; no CPU baseline supplied, optimality vs CPU unproven"
		}
	case best != nil:
		choice.Measured, choice.Conservative = true, false
		choice.Reason = fmt.Sprintf("CPU measured %.2f tok/s, at least as fast as validated %s %.2f tok/s",
			cpuMeas.TokensPerSec, best.Kind, bestMeas.TokensPerSec)
		reject[best.Kind] = fmt.Sprintf("validated at %.2f tok/s but not faster than measured CPU %.2f tok/s",
			bestMeas.TokensPerSec, cpuMeas.TokensPerSec)
	default:
		choice.Reason = "conservative CPU SIMD: no GPU is detected + compiled + resident-capable + validated by measurement on this hardware"
		if hasCPU {
			choice.Reason += fmt.Sprintf(" (CPU baseline %.2f tok/s supplied)", cpuMeas.TokensPerSec)
		}
	}
	for _, kind := range []string{hwBackendMetal, hwBackendCUDA, hwBackendROCm, hwBackendVulkan} {
		if why, ok := reject[kind]; ok {
			choice.Rejected = append(choice.Rejected, kind+": "+why)
		}
	}
	return choice
}

func hwMeasSource(m hwMeasurement) string {
	if strings.TrimSpace(m.Source) == "" {
		return ""
	}
	return " (" + m.Source + ")"
}

// --- CPU ------------------------------------------------------------------

func hwDetectCPU(p hwProbe) hwCPUInfo {
	simd := p.simdName()
	cpu := hwCPUInfo{
		Arch:         p.goarch,
		LogicalCores: p.numCPU(),
		SIMD:         simd,
		SIMDWidthF32: hwSIMDWidth(simd),
	}
	cpu.Workers = p.workers()
	if cpu.Workers <= 0 {
		cpu.Workers = p.gomaxprocs()
	}
	if cpu.Workers <= 0 {
		cpu.Workers = cpu.LogicalCores
	}

	features := map[string]bool{}
	// Arch baselines Go itself guarantees, plus what the dispatched
	// kernel proves usable (AVX here means CPUID + OS YMM state).
	switch p.goarch {
	case "amd64":
		features["sse2"] = true
	case "arm64":
		features["neon"] = true
	}
	if strings.Contains(simd, "avx") {
		features["avx"] = true
	}

	memBytes, perfCores := p.hostRAM()
	cpu.PerfCores = perfCores
	switch p.goos {
	case "linux":
		if data, err := p.readFile("/proc/cpuinfo"); err == nil {
			model, physical, feats, logical := parseHWCPUInfo(string(data))
			cpu.Model, cpu.PhysicalCores = model, physical
			if cpu.LogicalCores <= 0 {
				cpu.LogicalCores = logical
			}
			for _, f := range feats {
				features[f] = true
			}
		}
		if data, err := p.readFile("/proc/meminfo"); err == nil {
			total, avail := parseHWMeminfo(string(data))
			cpu.RAMAvailableBytes = avail
			if memBytes <= 0 && total > 0 {
				memBytes = total
				cpu.RAMSource = "/proc/meminfo MemTotal (cgroup cap unapplied)"
			}
		}
		if memBytes > 0 && cpu.RAMSource == "" {
			cpu.RAMSource = "/proc/meminfo MemTotal capped by cgroup limit"
		}
	case "darwin":
		if out, err := p.run("sysctl", "-n", "machdep.cpu.brand_string"); err == nil {
			cpu.Model = strings.TrimSpace(out)
		}
		if out, err := p.run("sysctl", "-n", "hw.physicalcpu"); err == nil {
			cpu.PhysicalCores, _ = strconv.Atoi(strings.TrimSpace(out))
		}
		if memBytes > 0 {
			cpu.RAMSource = "sysctl hw.memsize"
		}
	case "windows":
		cpu.Model = strings.TrimSpace(p.getenv("PROCESSOR_IDENTIFIER"))
		if cpu.LogicalCores <= 0 {
			cpu.LogicalCores, _ = strconv.Atoi(strings.TrimSpace(p.getenv("NUMBER_OF_PROCESSORS")))
		}
	}
	cpu.RAMBytes = memBytes
	if cpu.RAMBytes <= 0 {
		cpu.RAMSource = "unknown (no pure-Go RAM probe on " + p.goos + ")"
	}
	if cpu.Model == "" && p.goos == "darwin" && p.goarch == "arm64" {
		cpu.Model = "Apple Silicon"
	}
	cpu.Features = hwOrderedFeatures(features)
	return cpu
}

func hwSIMDWidth(simd string) int {
	switch {
	case strings.Contains(simd, "avx"), strings.Contains(simd, "neon"):
		return 8
	case strings.Contains(simd, "sse2"):
		return 4
	}
	return 1 // scalar / off / unknown arch
}

// Canonical feature order for stable reports.
var hwFeatureOrder = []string{
	"sse2", "sse3", "ssse3", "sse4_1", "sse4_2", "avx", "avx2", "fma",
	"avx512f", "avx512bw", "avx512vl",
	"neon", "dotprod", "sve", "sve2", "bf16", "i8mm",
}

func hwOrderedFeatures(set map[string]bool) []string {
	var out []string
	for _, f := range hwFeatureOrder {
		if set[f] {
			out = append(out, f)
		}
	}
	return out
}

// parseHWCPUInfo extracts model, physical core count, known
// features and logical count from /proc/cpuinfo (x86 and arm64
// shapes). Physical cores come from unique (physical id, core id)
// pairs, falling back to per-socket "cpu cores".
func parseHWCPUInfo(body string) (model string, physical int, features []string, logical int) {
	known := map[string]bool{}
	for _, f := range hwFeatureOrder {
		known[f] = true
	}
	featSet := map[string]bool{}
	boardModel := "" // arm64 "Model" line; x86 "model" is a number, ignored
	corePairs := map[string]bool{}
	socketCores := map[string]int{}
	var physID, coreID string
	flush := func() {
		if physID != "" && coreID != "" {
			corePairs[physID+"/"+coreID] = true
		}
		physID, coreID = "", ""
	}
	for _, line := range strings.Split(body, "\n") {
		key, val, ok := strings.Cut(line, ":")
		if !ok {
			if strings.TrimSpace(line) == "" {
				flush()
			}
			continue
		}
		key, val = strings.ToLower(strings.TrimSpace(key)), strings.TrimSpace(val)
		switch key {
		case "processor":
			logical++
		case "model name":
			if model == "" {
				model = val
			}
		case "model": // arm64 board line; x86 value is numeric ("17")
			if boardModel == "" {
				if _, err := strconv.Atoi(val); err != nil {
					boardModel = val
				}
			}
		case "physical id":
			physID = val
		case "core id":
			coreID = val
		case "cpu cores":
			if n, err := strconv.Atoi(val); err == nil && physID != "" {
				socketCores[physID] = n
			}
		case "flags", "features":
			for _, f := range strings.Fields(strings.ToLower(val)) {
				switch f {
				case "asimd":
					f = "neon"
				case "asimddp":
					f = "dotprod"
				}
				if known[f] {
					featSet[f] = true
				}
			}
		}
	}
	flush()
	physical = len(corePairs)
	if physical == 0 {
		for _, n := range socketCores {
			physical += n
		}
	}
	if model == "" {
		model = boardModel
	}
	return model, physical, hwOrderedFeatures(featSet), logical
}

// parseHWMeminfo returns MemTotal and MemAvailable in bytes.
func parseHWMeminfo(body string) (total, available int64) {
	for _, line := range strings.Split(body, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		kb, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			total = kb << 10
		case "MemAvailable:":
			available = kb << 10
		}
	}
	return total, available
}

// --- shared GPU helpers ---------------------------------------------------

// hwDRMCard is one /sys/class/drm/cardN with its PCI vendor and,
// for AMD, total VRAM from mem_info_vram_total.
type hwDRMCard struct {
	Card      string
	VendorID  int
	VRAMBytes int64
}

func hwDRMCards(p hwProbe) []hwDRMCard {
	if p.goos != "linux" {
		return nil
	}
	names, err := p.readDir("/sys/class/drm")
	if err != nil {
		return nil
	}
	sort.Strings(names)
	var cards []hwDRMCard
	for _, name := range names {
		if !hwIsDRMCardName(name) {
			continue
		}
		card := hwDRMCard{Card: name}
		if data, err := p.readFile("/sys/class/drm/" + name + "/device/vendor"); err == nil {
			if id, err := strconv.ParseInt(strings.TrimSpace(string(data)), 0, 64); err == nil {
				card.VendorID = int(id)
			}
		}
		if data, err := p.readFile("/sys/class/drm/" + name + "/device/mem_info_vram_total"); err == nil {
			card.VRAMBytes, _ = strconv.ParseInt(strings.TrimSpace(string(data)), 10, 64)
		}
		cards = append(cards, card)
	}
	return cards
}

// hwIsDRMCardName matches card0, card1, ... but not connectors
// (card0-HDMI-A-1) or render nodes.
func hwIsDRMCardName(name string) bool {
	if !strings.HasPrefix(name, "card") || len(name) == len("card") {
		return false
	}
	for _, r := range name[len("card"):] {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func hwVendorName(id int) string {
	switch id {
	case 0x1002:
		return "AMD"
	case 0x10de:
		return "NVIDIA"
	case 0x8086:
		return "Intel"
	case 0x106b:
		return "Apple"
	case 0x13b5:
		return "ARM"
	case 0x5143:
		return "Qualcomm"
	}
	return ""
}

func hwCardsByVendor(cards []hwDRMCard, vendorID int) []hwDRMCard {
	var out []hwDRMCard
	for _, c := range cards {
		if c.VendorID == vendorID {
			out = append(out, c)
		}
	}
	return out
}

// hwEnvHidden reports whether a *_VISIBLE_DEVICES variable is set
// to a value that hides every device ("" or "-1").
func hwEnvHidden(p hwProbe, names ...string) (string, bool) {
	for _, name := range names {
		if v, set := p.lookupEnv(name); set {
			if t := strings.TrimSpace(v); t == "" || t == "-1" {
				return name + "=" + strconv.Quote(v), true
			}
		}
	}
	return "", false
}

// --- Metal ----------------------------------------------------------------

func hwDetectMetal(p hwProbe) hwGPUInfo {
	g := hwGPUInfo{Kind: hwBackendMetal, Vendor: "Apple", Evidence: hwEvidenceNone}
	if p.goos != "darwin" {
		g.Detail = "Metal requires macOS; this is " + p.goos + "/" + p.goarch
		return g
	}
	name := ""
	if out, err := p.run("sysctl", "-n", "machdep.cpu.brand_string"); err == nil {
		name = strings.TrimSpace(out)
	}
	g.Detected = true
	g.Sources = []string{"GOOS/GOARCH=" + p.goos + "/" + p.goarch}
	if p.goarch == "arm64" {
		g.Evidence = hwEvidencePresent
		g.UnifiedMemory = true
		g.Name = name
		if g.Name == "" {
			g.Name = "Apple Silicon GPU"
		}
		g.Detail = "Apple Silicon darwin/arm64: Metal GPU with unified memory (VRAM not separate from RAM); kernel execution unproven until gpu-selftest metal passes on this Mac"
	} else {
		// Intel Macs on supported macOS have Metal, but a pure-Go
		// probe cannot name the GPU or prove it usable: hint-grade.
		g.Evidence = hwEvidenceHint
		g.Name = name
		g.Detail = "darwin/" + p.goarch + ": Metal is part of supported macOS, but GPU model/usability unprobed (arm64 is the target platform)"
	}
	return g
}

// --- NVIDIA CUDA ----------------------------------------------------------

type hwSMIGPU struct {
	Name      string
	VRAMBytes int64
}

// parseHWNvidiaSMI parses `nvidia-smi --query-gpu=name,memory.total
// --format=csv,noheader,nounits` (memory in MiB), tolerating the
// `nvidia-smi -L` shape too.
func parseHWNvidiaSMI(body string) []hwSMIGPU {
	var out []hwSMIGPU
	for _, line := range strings.Split(body, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "No devices") {
			continue
		}
		if strings.HasPrefix(line, "GPU ") && strings.Contains(line, ":") {
			// GPU 0: NVIDIA GeForce RTX 4070 (UUID: GPU-...)
			rest := strings.TrimSpace(line[strings.Index(line, ":")+1:])
			if i := strings.Index(rest, " (UUID:"); i >= 0 {
				rest = rest[:i]
			}
			if rest != "" {
				out = append(out, hwSMIGPU{Name: rest})
			}
			continue
		}
		name, mem, ok := strings.Cut(line, ",")
		name = strings.TrimSpace(name)
		if !ok || name == "" || strings.EqualFold(name, "name") {
			continue
		}
		g := hwSMIGPU{Name: name}
		if mib, err := strconv.ParseFloat(strings.TrimSpace(mem), 64); err == nil && mib > 0 {
			g.VRAMBytes = int64(mib) << 20
		}
		out = append(out, g)
	}
	return out
}

func hwDetectCUDA(p hwProbe, cards []hwDRMCard) hwGPUInfo {
	g := hwGPUInfo{Kind: hwBackendCUDA, Vendor: "NVIDIA", Evidence: hwEvidenceNone}
	if p.goos == "darwin" {
		g.Detail = "no NVIDIA CUDA on modern macOS"
		return g
	}
	hiddenBy, hidden := hwEnvHidden(p, "CUDA_VISIBLE_DEVICES")
	if v, set := p.lookupEnv("CUDA_VISIBLE_DEVICES"); set && !hidden {
		g.Sources = append(g.Sources, "CUDA_VISIBLE_DEVICES="+strings.TrimSpace(v))
		g.Evidence = hwEvidenceHint
	}
	for _, env := range []string{"CUDA_PATH", "CUDA_HOME"} {
		if v := strings.TrimSpace(p.getenv(env)); v != "" {
			g.Sources = append(g.Sources, env+"="+v)
			if g.Evidence.rank() < hwEvidenceHint.rank() {
				g.Evidence = hwEvidenceHint
			}
		}
	}

	var notes []string
	if path, err := p.lookPath("nvidia-smi"); err == nil {
		out, runErr := p.run(path, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
		gpus := parseHWNvidiaSMI(out)
		if runErr == nil && len(gpus) > 0 {
			g.Detected, g.Evidence = true, hwEvidenceToolVerified
			g.Name = gpus[0].Name
			for _, d := range gpus {
				if d.VRAMBytes > g.VRAMBytes {
					g.VRAMBytes = d.VRAMBytes
				}
			}
			g.Sources = append(g.Sources, "nvidia-smi at "+path)
			notes = append(notes, fmt.Sprintf("nvidia-smi enumerated %d GPU(s), largest VRAM %d bytes", len(gpus), g.VRAMBytes))
		} else {
			// Binary without a working driver proves nothing.
			if g.Evidence.rank() < hwEvidenceHint.rank() {
				g.Evidence = hwEvidenceHint
			}
			g.Sources = append(g.Sources, "nvidia-smi at "+path+" (query failed)")
			notes = append(notes, "nvidia-smi present but query enumerated no GPU (driver unproven)")
		}
	}
	if p.goos == "linux" {
		for _, dev := range []string{"/dev/nvidia0", "/dev/nvidiactl"} {
			if p.stat(dev) == nil {
				g.Detected = true
				if g.Evidence.rank() < hwEvidencePresent.rank() {
					g.Evidence = hwEvidencePresent
				}
				g.Sources = append(g.Sources, dev+" present")
				break
			}
		}
		for _, c := range hwCardsByVendor(cards, 0x10de) {
			g.Detected = true
			if g.Evidence.rank() < hwEvidencePresent.rank() {
				g.Evidence = hwEvidencePresent
			}
			g.Sources = append(g.Sources, "/sys/class/drm/"+c.Card+" vendor 0x10de")
		}
	}
	switch {
	case hidden:
		// Devices may exist but CUDA apps cannot see them: not
		// detected for execution purposes, name kept for context.
		g.Detected = false
		g.Evidence = hwEvidenceHint
		g.Detail = "hidden by " + hiddenBy + "; CUDA apps see no device"
		if len(notes) > 0 {
			g.Detail += " (" + strings.Join(notes, "; ") + ")"
		}
	case g.Detected:
		g.Detail = strings.Join(notes, "; ")
		if g.Detail == "" {
			g.Detail = "NVIDIA device present; CUDA runtime/kernel execution unproven"
		}
	case g.Evidence == hwEvidenceHint:
		g.Detail = "CUDA hints only (" + strings.Join(g.Sources, ", ") + "); no device enumerated"
	default:
		g.Detail = "no nvidia-smi device, /dev/nvidia* node or NVIDIA DRM card found"
	}
	return g
}

// --- AMD ROCm -------------------------------------------------------------

type hwROCmGPU struct {
	Name string
	GFX  string // e.g. gfx1030
}

// parseHWRocminfo extracts GPU agents from rocminfo output,
// skipping CPU agents. Marketing Name wins over the gfx codename.
func parseHWRocminfo(body string) []hwROCmGPU {
	var out []hwROCmGPU
	var name, marketing, deviceType string
	flush := func() {
		if deviceType == "GPU" || (deviceType == "" && strings.HasPrefix(name, "gfx")) {
			g := hwROCmGPU{Name: marketing, GFX: name}
			if g.Name == "" || g.Name == "N/A" {
				g.Name = name
			}
			if g.Name != "" {
				out = append(out, g)
			}
		}
		name, marketing, deviceType = "", "", ""
	}
	for _, line := range strings.Split(body, "\n") {
		trimmed := strings.TrimSpace(line)
		if rest, ok := strings.CutPrefix(trimmed, "Agent "); ok {
			if _, err := strconv.Atoi(strings.TrimSpace(rest)); err == nil {
				flush()
				continue
			}
		}
		key, val, ok := strings.Cut(trimmed, ":")
		if !ok {
			continue
		}
		switch strings.TrimSpace(key) {
		case "Name":
			if name == "" {
				name = strings.TrimSpace(val)
			}
		case "Marketing Name":
			if marketing == "" {
				marketing = strings.TrimSpace(val)
			}
		case "Device Type":
			deviceType = strings.TrimSpace(val)
		}
	}
	flush()
	return out
}

func hwDetectROCm(p hwProbe, cards []hwDRMCard) hwGPUInfo {
	g := hwGPUInfo{Kind: hwBackendROCm, Vendor: "AMD", Evidence: hwEvidenceNone}
	if p.goos == "darwin" {
		g.Detail = "no ROCm on macOS"
		return g
	}
	hiddenBy, hidden := hwEnvHidden(p, "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")
	for _, env := range []string{"ROCM_PATH", "HIP_PATH"} {
		if v := strings.TrimSpace(p.getenv(env)); v != "" {
			g.Sources = append(g.Sources, env+"="+v)
			g.Evidence = hwEvidenceHint
		}
	}
	var notes []string
	if path, err := p.lookPath("rocminfo"); err == nil {
		out, runErr := p.run(path)
		gpus := parseHWRocminfo(out)
		if runErr == nil && len(gpus) > 0 {
			g.Detected, g.Evidence = true, hwEvidenceToolVerified
			g.Name = gpus[0].Name
			g.Sources = append(g.Sources, "rocminfo at "+path)
			notes = append(notes, fmt.Sprintf("rocminfo enumerated %d GPU agent(s), first %s (%s)",
				len(gpus), gpus[0].Name, gpus[0].GFX))
		} else {
			if g.Evidence.rank() < hwEvidenceHint.rank() {
				g.Evidence = hwEvidenceHint
			}
			g.Sources = append(g.Sources, "rocminfo at "+path+" (no GPU agent enumerated)")
			notes = append(notes, "rocminfo present but enumerated no GPU agent (ROCm runtime unproven)")
		}
	}
	if p.goos == "linux" {
		if p.stat("/dev/kfd") == nil {
			g.Detected = true
			if g.Evidence.rank() < hwEvidencePresent.rank() {
				g.Evidence = hwEvidencePresent
			}
			g.Sources = append(g.Sources, "/dev/kfd present (ROCm kernel driver)")
		}
		for _, c := range hwCardsByVendor(cards, 0x1002) {
			g.Detected = true
			if g.Evidence.rank() < hwEvidencePresent.rank() {
				g.Evidence = hwEvidencePresent
			}
			if c.VRAMBytes > g.VRAMBytes {
				g.VRAMBytes = c.VRAMBytes
			}
			g.Sources = append(g.Sources, "/sys/class/drm/"+c.Card+" vendor 0x1002")
		}
		if g.Detected && g.Evidence == hwEvidencePresent {
			notes = append(notes, "AMD GPU present in sysfs//dev/kfd; ROCm runtime unproven without rocminfo")
		}
	}
	switch {
	case hidden:
		g.Detected = false
		g.Evidence = hwEvidenceHint
		g.Detail = "hidden by " + hiddenBy + "; ROCm/HIP apps see no device"
		if len(notes) > 0 {
			g.Detail += " (" + strings.Join(notes, "; ") + ")"
		}
	case g.Detected:
		g.Detail = strings.Join(notes, "; ")
		if g.Detail == "" {
			g.Detail = "AMD GPU present; ROCm kernel execution unproven (no ROCm binding in this binary)"
		}
	case g.Evidence == hwEvidenceHint:
		g.Detail = "ROCm hints only (" + strings.Join(g.Sources, ", ") + "); no GPU agent enumerated"
	default:
		g.Detail = "no rocminfo GPU agent, /dev/kfd or AMD DRM card found"
	}
	return g
}

// --- Vulkan ---------------------------------------------------------------

type hwVulkanGPU struct {
	Name       string
	Vendor     string
	DeviceType string
}

// parseHWVulkaninfo extracts physical devices from `vulkaninfo
// --summary` (and the full form's deviceName/vendorID lines).
func parseHWVulkaninfo(body string) []hwVulkanGPU {
	var out []hwVulkanGPU
	var cur hwVulkanGPU
	flush := func() {
		if cur.Name != "" {
			out = append(out, cur)
		}
		cur = hwVulkanGPU{}
	}
	for _, line := range strings.Split(body, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "GPU") && strings.HasSuffix(trimmed, ":") && cur.Name != "" {
			flush()
			continue
		}
		key, val, ok := strings.Cut(trimmed, "=")
		if !ok {
			continue
		}
		key, val = strings.TrimSpace(key), strings.TrimSpace(val)
		switch key {
		case "deviceName":
			if cur.Name != "" {
				flush()
			}
			cur.Name = val
		case "vendorID":
			if id, err := strconv.ParseInt(val, 0, 64); err == nil {
				cur.Vendor = hwVendorName(int(id))
			}
		case "deviceType":
			cur.DeviceType = val
		}
	}
	flush()
	return out
}

// hwVulkanUsable filters software rasterizers: llvmpipe/CPU devices
// are not GPU execution.
func hwVulkanUsable(devices []hwVulkanGPU) []hwVulkanGPU {
	var out []hwVulkanGPU
	for _, d := range devices {
		if strings.Contains(d.DeviceType, "CPU") || strings.Contains(strings.ToLower(d.Name), "llvmpipe") {
			continue
		}
		out = append(out, d)
	}
	return out
}

func hwDetectVulkan(p hwProbe, cards []hwDRMCard) hwGPUInfo {
	g := hwGPUInfo{Kind: hwBackendVulkan, Evidence: hwEvidenceNone}
	if v := strings.TrimSpace(p.getenv("VK_ICD_FILENAMES")); v != "" {
		g.Sources = append(g.Sources, "VK_ICD_FILENAMES="+v)
		g.Evidence = hwEvidenceHint
	}
	var notes []string
	if path, err := p.lookPath("vulkaninfo"); err == nil {
		out, runErr := p.run(path, "--summary")
		devices := hwVulkanUsable(parseHWVulkaninfo(out))
		if runErr == nil && len(devices) > 0 {
			g.Detected, g.Evidence = true, hwEvidenceToolVerified
			pick := devices[0]
			for _, d := range devices {
				if strings.Contains(d.DeviceType, "DISCRETE") {
					pick = d
					break
				}
			}
			g.Name, g.Vendor = pick.Name, pick.Vendor
			g.Sources = append(g.Sources, "vulkaninfo at "+path)
			notes = append(notes, fmt.Sprintf("vulkaninfo enumerated %d usable device(s), picked %s", len(devices), pick.Name))
		} else {
			if g.Evidence.rank() < hwEvidenceHint.rank() {
				g.Evidence = hwEvidenceHint
			}
			g.Sources = append(g.Sources, "vulkaninfo at "+path+" (no usable device enumerated)")
			notes = append(notes, "vulkaninfo present but enumerated no usable GPU device")
		}
	}
	if p.goos == "linux" {
		if p.stat("/dev/dri/renderD128") == nil {
			g.Detected = true
			if g.Evidence.rank() < hwEvidencePresent.rank() {
				g.Evidence = hwEvidencePresent
			}
			g.Sources = append(g.Sources, "/dev/dri/renderD128 present")
		}
		for _, c := range cards {
			vendor := hwVendorName(c.VendorID)
			if vendor == "" {
				continue // virtio/unknown DRM card is not Vulkan evidence
			}
			g.Detected = true
			if g.Evidence.rank() < hwEvidencePresent.rank() {
				g.Evidence = hwEvidencePresent
			}
			if g.Vendor == "" {
				g.Vendor = vendor
			}
			if c.VRAMBytes > g.VRAMBytes {
				g.VRAMBytes = c.VRAMBytes
			}
			g.Sources = append(g.Sources, fmt.Sprintf("/sys/class/drm/%s vendor %#x (%s)", c.Card, c.VendorID, vendor))
		}
		// Loader alone is a hint, not a device (this VM has one).
		for _, lib := range []string{
			"/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
			"/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
			"/usr/lib/libvulkan.so.1",
			"/usr/lib64/libvulkan.so.1",
		} {
			if p.stat(lib) == nil {
				if g.Evidence.rank() < hwEvidenceHint.rank() {
					g.Evidence = hwEvidenceHint
				}
				g.Sources = append(g.Sources, lib+" loader present (device unproven)")
				break
			}
		}
	}
	if p.goos == "windows" && p.getenv("SystemRoot") != "" &&
		p.stat(p.getenv("SystemRoot")+`\System32\vulkan-1.dll`) == nil {
		if g.Evidence.rank() < hwEvidenceHint.rank() {
			g.Evidence = hwEvidenceHint
		}
		g.Sources = append(g.Sources, `vulkan-1.dll loader present (device unproven)`)
	}
	switch {
	case g.Detected:
		g.Detail = strings.Join(notes, "; ")
		if g.Detail == "" {
			g.Detail = "GPU render device present; Vulkan device/kernel execution unproven without vulkaninfo enumeration"
		}
	case g.Evidence == hwEvidenceHint:
		g.Detail = "Vulkan hints only (" + strings.Join(g.Sources, ", ") + "); no device enumerated"
	default:
		g.Detail = "no vulkaninfo device, render node or Vulkan loader found"
	}
	return g
}
