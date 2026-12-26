// Adaptive RAM-cache budget controller.
//
// The resident caches (experts, KV-adjacent tiers, fetch staging) get
// a byte budget that follows the machine instead of a fixed guess:
// it grows slowly into genuinely free physical RAM and shrinks fast
// when the system needs the memory back. Three rules are absolute:
//
//   - Swap is never a target. The budget is derived only from
//     physical total/available minus a safety reserve; swap capacity
//     is never added, and swap *usage* (especially growing usage) is
//     treated purely as a shrink signal.
//   - A safety reserve always stays free for the OS, other apps and
//     this process's non-cache work (activations, KV, GC headroom).
//   - Hysteresis: expansion needs repeated good samples, a cooldown
//     and a bounded step; shrinking is immediate and larger. The
//     budget must not oscillate around a threshold.
//
// The controller only decides; the owner applies decisions through
// the OnResize/OnEvict callbacks. Probes are injectable so tests (and
// future platforms) never touch the real machine. Default probes are
// best-effort per OS: Linux /proc (+cgroup cap, PSI), macOS
// sysctl/vm_stat, Windows PowerShell CIM. A field a probe cannot
// measure stays "unknown" and the controller degrades conservatively
// (no expansion on unknown availability, fail-safe shrink after
// repeated probe failures) instead of inventing numbers.
package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

// adaptiveRAMSample is one observation of the machine. Byte fields
// are physical RAM only; swap is reported separately and only ever
// used as a pressure signal. The *Known flags distinguish a measured
// zero (real emergency) from "could not measure" (be conservative).
type adaptiveRAMSample struct {
	TotalBytes     int64 // physical RAM (cgroup-capped on Linux)
	AvailableBytes int64 // usable without swapping (MemAvailable & co.)
	FreeBytes      int64 // raw free pages, informational
	AvailableKnown bool

	// Pressure is 0..1 (1 = system is desperate) from an
	// independent signal (Linux PSI, macOS memorystatus). Only
	// explicit pressure drives shrink modifiers; when unknown the
	// controller derives a reporting value from 1-Available/Total
	// but acts on availability versus the reserve instead.
	Pressure      float64
	PressureKnown bool

	// Load1 is the 1-minute load average (Windows: CPU load %
	// converted to the same scale). CPUs normalizes it; 0 = NumCPU.
	Load1     float64
	LoadKnown bool
	CPUs      int

	SwapTotalBytes int64
	SwapUsedBytes  int64
	SwapKnown      bool

	Source string // "linux", "darwin", "windows", test fakes, ...
	At     time.Time
}

// adaptiveRAMProbe measures the machine once. Injectable via
// adaptiveRAMConfig.Probe.
type adaptiveRAMProbe func() (adaptiveRAMSample, error)

// adaptiveRAMAction is what a decision did to the budget.
type adaptiveRAMAction int

const (
	adaptiveRAMHold adaptiveRAMAction = iota
	adaptiveRAMExpand
	adaptiveRAMShrink
)

func (a adaptiveRAMAction) String() string {
	switch a {
	case adaptiveRAMExpand:
		return "expand"
	case adaptiveRAMShrink:
		return "shrink"
	default:
		return "hold"
	}
}

// adaptiveRAMDecision is the outcome of one Tick/Observe. DesiredBytes
// is the hysteresis-free ideal; BudgetBytes is what was actually
// applied after deadband/cooldown/step limits. EvictBytes is how much
// the owner should drop now (usage over the new budget when usage is
// known, otherwise the budget reduction).
type adaptiveRAMDecision struct {
	Action              adaptiveRAMAction
	BudgetBytes         int64
	PreviousBudgetBytes int64
	DesiredBytes        int64
	EvictBytes          int64
	ReserveBytes        int64
	UsageBytes          int64
	UsageKnown          bool
	Pressure            float64 // effective, 0..1
	LoadPerCPU          float64
	Emergency           bool
	Reason              string
	Sample              adaptiveRAMSample
	Err                 error // probe/invalid-sample failure, if any
	At                  time.Time
}

// adaptiveRAMConfig tunes the controller. Zero values get the
// documented defaults; negative values disable where noted.
type adaptiveRAMConfig struct {
	MinBytes     int64 // floor (soft under emergency); 0=64MiB, <0 = no floor
	MaxBytes     int64 // hard cap; <=0 = no config cap (reserve still caps)
	InitialBytes int64 // <=0 = bootstrap to the ideal on first valid sample

	// Safety reserve kept free. If either is set, reserve =
	// max(ReserveBytes, ReserveFraction*Total). Otherwise automatic:
	// clamp(Total/8, 128MiB, 2GiB). Always capped at Total/2.
	ReserveBytes    int64
	ReserveFraction float64

	// MaxTotalFraction caps the budget as a share of physical RAM
	// regardless of availability. 0=0.80, <0 = disabled (the
	// Total-reserve cap still applies; swap is still never counted).
	MaxTotalFraction float64

	HysteresisFraction float64 // deadband share of budget; 0=0.10
	MinDeltaBytes      int64   // deadband floor; 0=16MiB
	ExpandStepFraction float64 // max growth per applied expand; 0=0.25
	ShrinkStepFraction float64 // max cut per applied shrink; 0=0.50
	ExpandConfirm      int     // consecutive good samples before expanding; 0=2, <0 = 1
	ExpandCooldown     time.Duration
	ShrinkCooldown     time.Duration // emergency shrink bypasses both cooldowns

	PressureHigh     float64 // >=: no expand, forced shrink; 0=0.75
	PressureCritical float64 // >=: emergency shrink, may breach MinBytes; 0=0.90
	LoadHighPerCPU   float64 // load/CPU >=: expansion blocked; 0=1.5

	Interval                time.Duration // Start loop period; 0=10s
	ProbeFailureShrinkAfter int           // consecutive failures before fail-safe shrink; 0=3, <0 = never

	Probe      adaptiveRAMProbe // nil = OS default probe
	Now        func() time.Time // nil = time.Now (tests inject a clock)
	UsageBytes func() (int64, bool)
	// OnResize fires after the budget changes; OnEvict after it with
	// the bytes to drop (also on hold when usage exceeds the budget).
	// Callbacks run outside the state lock and may call Budget() /
	// Snapshot(), but must not call Tick/Observe/Stop (they would
	// deadlock against the serialized tick / loop).
	OnResize func(adaptiveRAMDecision)
	OnEvict  func(evictBytes int64, d adaptiveRAMDecision)
}

func (cfg adaptiveRAMConfig) normalized() adaptiveRAMConfig {
	if cfg.MinBytes == 0 {
		cfg.MinBytes = 64 << 20
	} else if cfg.MinBytes < 0 {
		cfg.MinBytes = 0
	}
	if cfg.MaxBytes < 0 {
		cfg.MaxBytes = 0
	}
	if cfg.MaxTotalFraction == 0 {
		cfg.MaxTotalFraction = 0.80
	} else if cfg.MaxTotalFraction < 0 {
		cfg.MaxTotalFraction = 0 // disabled; Total-reserve still caps
	} else if cfg.MaxTotalFraction > 1 {
		cfg.MaxTotalFraction = 1
	}
	if cfg.HysteresisFraction <= 0 {
		cfg.HysteresisFraction = 0.10
	}
	cfg.HysteresisFraction = math.Min(cfg.HysteresisFraction, 0.9)
	if cfg.MinDeltaBytes <= 0 {
		cfg.MinDeltaBytes = 16 << 20
	}
	if cfg.ExpandStepFraction <= 0 {
		cfg.ExpandStepFraction = 0.25
	}
	cfg.ExpandStepFraction = math.Min(cfg.ExpandStepFraction, 1)
	if cfg.ShrinkStepFraction <= 0 {
		cfg.ShrinkStepFraction = 0.50
	}
	cfg.ShrinkStepFraction = math.Min(cfg.ShrinkStepFraction, 1)
	if cfg.ExpandConfirm == 0 {
		cfg.ExpandConfirm = 2
	} else if cfg.ExpandConfirm < 0 {
		cfg.ExpandConfirm = 1
	}
	if cfg.ExpandCooldown == 0 {
		cfg.ExpandCooldown = 20 * time.Second
	} else if cfg.ExpandCooldown < 0 {
		cfg.ExpandCooldown = 0
	}
	if cfg.ShrinkCooldown == 0 {
		cfg.ShrinkCooldown = 5 * time.Second
	} else if cfg.ShrinkCooldown < 0 {
		cfg.ShrinkCooldown = 0
	}
	if cfg.PressureHigh <= 0 {
		cfg.PressureHigh = 0.75
	}
	if cfg.PressureCritical <= 0 {
		cfg.PressureCritical = 0.90
	}
	cfg.PressureHigh = clampFloat(cfg.PressureHigh, 0.05, 0.99)
	cfg.PressureCritical = clampFloat(cfg.PressureCritical, cfg.PressureHigh+0.01, 1)
	if cfg.LoadHighPerCPU <= 0 {
		cfg.LoadHighPerCPU = 1.5
	}
	if cfg.Interval <= 0 {
		cfg.Interval = 10 * time.Second
	}
	if cfg.ProbeFailureShrinkAfter == 0 {
		cfg.ProbeFailureShrinkAfter = 3
	} else if cfg.ProbeFailureShrinkAfter < 0 {
		cfg.ProbeFailureShrinkAfter = 0 // disabled
	}
	if cfg.Probe == nil {
		cfg.Probe = defaultAdaptiveRAMProbe()
	}
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	return cfg
}

// reserveFor is the safety reserve for a machine of total bytes.
func (cfg adaptiveRAMConfig) reserveFor(total int64) int64 {
	if total <= 0 {
		return 0
	}
	var reserve int64
	if cfg.ReserveBytes > 0 || cfg.ReserveFraction > 0 {
		reserve = max64(cfg.ReserveBytes,
			adaptiveRAMFracBytes(total, cfg.ReserveFraction))
	} else {
		reserve = total / 8
		if total >= 1<<30 {
			reserve = min64(max64(reserve, 128<<20), 2<<30)
		}
	}
	return min64(max64(reserve, 0), total/2)
}

// capFor is the largest budget ever allowed on this machine: physical
// RAM minus reserve, optionally share- and config-capped. Swap
// capacity is deliberately not an input.
func (cfg adaptiveRAMConfig) capFor(total, reserve int64) int64 {
	capBytes := total - reserve
	if cfg.MaxTotalFraction > 0 {
		capBytes = min64(capBytes, adaptiveRAMFracBytes(total, cfg.MaxTotalFraction))
	}
	if cfg.MaxBytes > 0 {
		capBytes = min64(capBytes, cfg.MaxBytes)
	}
	return max64(capBytes, 0)
}

func adaptiveRAMFracBytes(n int64, f float64) int64 {
	if n <= 0 || f <= 0 {
		return 0
	}
	return int64(float64(n) * f)
}

// adaptiveRAMSnapshot is a point-in-time view for status/metrics.
type adaptiveRAMSnapshot struct {
	BudgetBytes   int64
	Bootstrapped  bool
	Running       bool
	Ticks         int64
	Expands       int64
	Shrinks       int64
	Holds         int64
	ProbeFailures int64 // consecutive
	LastDecision  adaptiveRAMDecision
	HasDecision   bool
}

// adaptiveRAMController owns the budget state. Safe for concurrent
// use; Tick/Observe are serialized against each other.
type adaptiveRAMController struct {
	cfg adaptiveRAMConfig

	tickMu sync.Mutex // serializes Tick/Observe incl. callbacks
	mu     sync.Mutex // guards state below; callbacks never run under it

	budget       int64
	bootstrapped bool
	lastChange   time.Time
	goodStreak   int
	failures     int64
	prevSwapUsed int64
	havePrevSwap bool

	ticks, expands, shrinks, holds int64
	last                           adaptiveRAMDecision
	hasLast                        bool

	running bool
	cancel  context.CancelFunc
	done    chan struct{}
}

func newAdaptiveRAMController(cfg adaptiveRAMConfig) *adaptiveRAMController {
	cfg = cfg.normalized()
	c := &adaptiveRAMController{cfg: cfg}
	if cfg.InitialBytes > 0 {
		c.budget = cfg.InitialBytes
		if cfg.MaxBytes > 0 {
			c.budget = min64(c.budget, cfg.MaxBytes)
		}
		c.bootstrapped = true
	}
	return c
}

// Config returns the normalized configuration actually in force.
func (c *adaptiveRAMController) Config() adaptiveRAMConfig { return c.cfg }

// Budget is the current cache budget in bytes (0 before bootstrap).
func (c *adaptiveRAMController) Budget() int64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.budget
}

func (c *adaptiveRAMController) Snapshot() adaptiveRAMSnapshot {
	c.mu.Lock()
	defer c.mu.Unlock()
	return adaptiveRAMSnapshot{
		BudgetBytes: c.budget, Bootstrapped: c.bootstrapped,
		Running: c.running, Ticks: c.ticks, Expands: c.expands,
		Shrinks: c.shrinks, Holds: c.holds, ProbeFailures: c.failures,
		LastDecision: c.last, HasDecision: c.hasLast,
	}
}

// Tick probes the machine once and applies the decision. A probe
// error is returned alongside the (hold or fail-safe shrink) decision.
func (c *adaptiveRAMController) Tick() (adaptiveRAMDecision, error) {
	c.tickMu.Lock()
	defer c.tickMu.Unlock()
	sample, err := c.cfg.Probe()
	if err != nil {
		d := c.failSafe(err)
		c.fire(d)
		return d, err
	}
	d := c.observe(sample)
	c.fire(d)
	return d, d.Err
}

// Observe applies one externally obtained sample (tests, a caller
// that already probes for telemetry, ...).
func (c *adaptiveRAMController) Observe(sample adaptiveRAMSample) adaptiveRAMDecision {
	c.tickMu.Lock()
	defer c.tickMu.Unlock()
	d := c.observe(sample)
	c.fire(d)
	return d
}

// fire invokes callbacks outside mu (tickMu is still held, so
// callbacks are serialized and ordered with decisions).
func (c *adaptiveRAMController) fire(d adaptiveRAMDecision) {
	if d.BudgetBytes != d.PreviousBudgetBytes && c.cfg.OnResize != nil {
		c.cfg.OnResize(d)
	}
	if d.EvictBytes > 0 && c.cfg.OnEvict != nil {
		c.cfg.OnEvict(d.EvictBytes, d)
	}
}

// Start launches the runtime loop: an immediate Tick, then one per
// Interval until Stop or ctx cancellation. Returns false if already
// running.
func (c *adaptiveRAMController) Start(ctx context.Context) bool {
	c.mu.Lock()
	if c.running {
		c.mu.Unlock()
		return false
	}
	ctx, cancel := context.WithCancel(ctx)
	c.running, c.cancel, c.done = true, cancel, make(chan struct{})
	done := c.done
	c.mu.Unlock()
	go func() {
		defer func() {
			c.mu.Lock()
			if c.done == done { // loop ended via ctx, not Stop
				c.running, c.cancel, c.done = false, nil, nil
			}
			c.mu.Unlock()
			close(done)
		}()
		_, _ = c.Tick()
		ticker := time.NewTicker(c.cfg.Interval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				_, _ = c.Tick()
			}
		}
	}()
	return true
}

// Stop halts the loop and waits for it to exit. Must not be called
// from a callback (the loop is inside Tick then).
func (c *adaptiveRAMController) Stop() {
	c.mu.Lock()
	cancel, done, running := c.cancel, c.done, c.running
	c.running, c.cancel, c.done = false, nil, nil
	c.mu.Unlock()
	if !running {
		return
	}
	cancel()
	<-done
}

func (c *adaptiveRAMController) usage() (int64, bool) {
	if c.cfg.UsageBytes == nil {
		return 0, false
	}
	used, ok := c.cfg.UsageBytes()
	return max64(used, 0), ok
}

// observe is the decision core. Caller holds tickMu.
func (c *adaptiveRAMController) observe(sample adaptiveRAMSample) adaptiveRAMDecision {
	usage, usageKnown := c.usage() // before mu: provider may call Budget()
	now := c.cfg.Now()

	c.mu.Lock()
	defer c.mu.Unlock()
	c.ticks++
	d := adaptiveRAMDecision{
		PreviousBudgetBytes: c.budget, BudgetBytes: c.budget,
		UsageBytes: usage, UsageKnown: usageKnown, Sample: sample, At: now,
	}
	if sample.TotalBytes <= 0 {
		d.Err = errors.New("adaptive ram: sample has no total RAM")
		return c.failSafeLocked(d, d.Err)
	}
	c.failures = 0
	total := sample.TotalBytes
	available := min64(max64(sample.AvailableBytes, 0), total)

	// Explicit pressure (PSI, memorystatus) is an independent
	// signal and drives the modifiers below. Pressure merely
	// derived from available/total is reported but must not drive
	// them: availability already feeds the ideal directly, so
	// acting on both would double-count (4GiB free of 16GiB is
	// "75% used" yet comfortably funds a cache above the reserve).
	explicitPressure := 0.0
	pressure := 0.0
	if sample.PressureKnown {
		explicitPressure = clampFloat(sample.Pressure, 0, 1)
		pressure = explicitPressure
	} else if sample.AvailableKnown {
		pressure = clampFloat(1-float64(available)/float64(total), 0, 1)
	}
	d.Pressure = pressure

	cpus := sample.CPUs
	if cpus <= 0 {
		cpus = runtime.NumCPU()
	}
	loadPerCPU := 0.0
	if sample.LoadKnown && cpus > 0 {
		loadPerCPU = math.Max(sample.Load1, 0) / float64(cpus)
	}
	d.LoadPerCPU = loadPerCPU

	swapUsed := max64(sample.SwapUsedBytes, 0)
	swapDelta := int64(0)
	if sample.SwapKnown && c.havePrevSwap {
		swapDelta = swapUsed - c.prevSwapUsed
	}
	if sample.SwapKnown {
		c.prevSwapUsed, c.havePrevSwap = swapUsed, true
	} else {
		c.havePrevSwap = false
	}

	reserve := c.cfg.reserveFor(total)
	capBytes := c.cfg.capFor(total, reserve)
	floor := min64(c.cfg.MinBytes, capBytes)
	d.ReserveBytes = reserve

	// Ideal budget. Available already excludes what the cache holds,
	// so room to grow is available-reserve on top of current usage
	// (or of the budget, assumed full, when usage is unknown). When
	// availability is unknown we never expand on a guess: bootstrap
	// conservatively at a quarter of RAM, otherwise hold the ideal
	// at the current budget (caps below may still shrink it).
	bootstrap := !c.bootstrapped
	base := c.budget
	if usageKnown {
		base = usage
	} else if bootstrap {
		base = 0
	}
	var ideal int64
	switch {
	case sample.AvailableKnown:
		ideal = base + available - reserve
	case bootstrap:
		ideal = min64(capBytes, max64(floor, total/4))
	default:
		ideal = c.budget
	}

	// Pressure / swap / load modifiers. Swap usage only ever pushes
	// the ideal down; stale swap that is not growing merely blocks
	// expansion, growing or heavy swap forces a shrink.
	swapNotable := sample.SwapKnown && swapUsed > max64(256<<20, total/100)
	swapSevere := sample.SwapKnown && swapUsed > max64(1<<30, total/20)
	swapGrowing := sample.SwapKnown && swapDelta > max64(64<<20, total/200)
	// Availability far below the reserve is the other emergency:
	// the ideal already shrinks by the deficit, this makes the cut
	// fast and cooldown-free.
	availCritical := sample.AvailableKnown && available < reserve/4
	availLow := sample.AvailableKnown && available < reserve/2
	emergency := explicitPressure >= c.cfg.PressureCritical || swapSevere ||
		availCritical ||
		(swapGrowing && (explicitPressure >= c.cfg.PressureHigh ||
			(sample.AvailableKnown && available < reserve)))
	blockExpand := ""
	switch {
	case emergency:
		// Cut to at most a quarter of the current budget (or a
		// small emergency floor at bootstrap); MinBytes is soft
		// here — not swapping beats keeping the cache warm.
		emergencyCap := max64(c.budget/4, min64(floor, total/16))
		ideal = min64(ideal, emergencyCap)
		floor = min64(floor, total/16)
		blockExpand = "emergency"
	case explicitPressure >= c.cfg.PressureHigh || swapGrowing || availLow:
		ideal = min64(ideal, c.budget*3/4)
		blockExpand = "memory pressure"
	case swapNotable:
		// Stale swap (normal on macOS) must not shrink the budget
		// a further 25% every tick; it only blocks expansion until
		// it drains or starts growing (handled above).
		ideal = min64(ideal, max64(c.budget, floor))
		blockExpand = "swap in use"
	}
	if sample.LoadKnown && loadPerCPU >= c.cfg.LoadHighPerCPU {
		// CPU load alone never shrinks the cache (our own inference
		// is load too); it only stops growth into a busy machine.
		ideal = min64(ideal, max64(c.budget, floor))
		if blockExpand == "" {
			blockExpand = "cpu load"
		}
	}
	ideal = min64(max64(ideal, floor), capBytes)
	d.DesiredBytes = ideal
	d.Emergency = emergency

	newBudget, reason := c.budget, ""
	switch {
	case bootstrap:
		newBudget, reason = ideal, "bootstrap"
		c.bootstrapped = true
	case emergency && ideal < c.budget:
		// Immediate, cooldown-free, at most a 75% cut per tick.
		newBudget = max64(ideal, c.budget/4)
		reason = "emergency shrink (pressure/swap)"
	case ideal > c.budget+max64(c.cfg.MinDeltaBytes,
		adaptiveRAMFracBytes(c.budget, c.cfg.HysteresisFraction)):
		switch {
		case blockExpand != "":
			c.goodStreak = 0
			reason = "expand blocked: " + blockExpand
		default:
			c.goodStreak++
			switch {
			case c.goodStreak < c.cfg.ExpandConfirm:
				reason = fmt.Sprintf("expand confirming %d/%d",
					c.goodStreak, c.cfg.ExpandConfirm)
			case now.Sub(c.lastChange) < c.cfg.ExpandCooldown:
				reason = "expand cooldown"
			default:
				step := max64(adaptiveRAMFracBytes(c.budget, c.cfg.ExpandStepFraction),
					c.cfg.MinDeltaBytes)
				newBudget = min64(ideal, c.budget+step)
				c.goodStreak = 0
				reason = "expand into free RAM"
			}
		}
	case ideal < c.budget-max64(c.cfg.MinDeltaBytes/2,
		adaptiveRAMFracBytes(c.budget, c.cfg.HysteresisFraction/2)):
		c.goodStreak = 0
		if now.Sub(c.lastChange) < c.cfg.ShrinkCooldown {
			reason = "shrink cooldown"
		} else {
			step := adaptiveRAMFracBytes(c.budget, c.cfg.ShrinkStepFraction)
			newBudget = max64(ideal, c.budget-step)
			reason = "shrink to reserve"
			if blockExpand != "" {
				reason = "shrink: " + blockExpand
			}
		}
	default:
		c.goodStreak = 0
		reason = "within hysteresis deadband"
	}

	return c.applyLocked(d, newBudget, reason, now)
}

// failSafe handles a probe error outside observe. Caller holds tickMu.
func (c *adaptiveRAMController) failSafe(err error) adaptiveRAMDecision {
	usage, usageKnown := c.usage()
	c.mu.Lock()
	defer c.mu.Unlock()
	c.ticks++
	d := adaptiveRAMDecision{
		PreviousBudgetBytes: c.budget, BudgetBytes: c.budget,
		UsageBytes: usage, UsageKnown: usageKnown, At: c.cfg.Now(),
	}
	return c.failSafeLocked(d, err)
}

// failSafeLocked: unknown machine state must not keep a large budget
// forever. After ProbeFailureShrinkAfter consecutive failures, cut
// toward MinBytes by the shrink step per failure (cooldown applies).
func (c *adaptiveRAMController) failSafeLocked(d adaptiveRAMDecision, err error) adaptiveRAMDecision {
	c.failures++
	d.Err = err
	d.DesiredBytes = c.budget
	reason := fmt.Sprintf("probe failure %d: holding budget", c.failures)
	newBudget := c.budget
	if c.cfg.ProbeFailureShrinkAfter > 0 &&
		c.failures >= int64(c.cfg.ProbeFailureShrinkAfter) &&
		c.budget > c.cfg.MinBytes &&
		d.At.Sub(c.lastChange) >= c.cfg.ShrinkCooldown {
		step := adaptiveRAMFracBytes(c.budget, c.cfg.ShrinkStepFraction)
		newBudget = max64(c.cfg.MinBytes, c.budget-step)
		reason = fmt.Sprintf("probe failure %d: fail-safe shrink", c.failures)
	}
	return c.applyLocked(d, newBudget, reason, d.At)
}

// applyLocked records the outcome and computes eviction. Caller holds mu.
func (c *adaptiveRAMController) applyLocked(d adaptiveRAMDecision, newBudget int64, reason string, now time.Time) adaptiveRAMDecision {
	d.BudgetBytes = newBudget
	d.Reason = reason
	switch {
	case newBudget > d.PreviousBudgetBytes:
		d.Action = adaptiveRAMExpand
		c.expands++
	case newBudget < d.PreviousBudgetBytes:
		d.Action = adaptiveRAMShrink
		c.shrinks++
	default:
		d.Action = adaptiveRAMHold
		c.holds++
	}
	if newBudget != d.PreviousBudgetBytes {
		c.budget = newBudget
		c.lastChange = now
	}
	// Evict whatever sits above the (possibly unchanged) budget.
	if d.UsageKnown && d.UsageBytes > newBudget {
		d.EvictBytes = d.UsageBytes - newBudget
	} else if newBudget < d.PreviousBudgetBytes {
		d.EvictBytes = d.PreviousBudgetBytes - newBudget
	}
	c.last, c.hasLast = d, true
	return d
}

// --- Probes ---------------------------------------------------------

// adaptiveRAMExec runs a helper command (sysctl, vm_stat, PowerShell)
// and returns its stdout. Injectable in the per-OS probe constructors
// so darwin/windows parsing is testable on any platform.
type adaptiveRAMExec func(name string, args ...string) ([]byte, error)

func adaptiveRAMExecDefault(name string, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	return exec.CommandContext(ctx, name, args...).Output()
}

func defaultAdaptiveRAMProbe() adaptiveRAMProbe {
	return adaptiveRAMProbeForOS(runtime.GOOS, adaptiveRAMExecDefault, os.ReadFile)
}

func adaptiveRAMProbeForOS(goos string, run adaptiveRAMExec, readFile func(string) ([]byte, error)) adaptiveRAMProbe {
	switch goos {
	case "linux":
		return newLinuxAdaptiveRAMProbe(readFile)
	case "darwin":
		return newDarwinAdaptiveRAMProbe(run)
	case "windows":
		return newWindowsAdaptiveRAMProbe(run)
	default:
		return func() (adaptiveRAMSample, error) {
			if total := ramBytes(); total > 0 {
				return adaptiveRAMSample{TotalBytes: total, Source: goos,
					CPUs: runtime.NumCPU(), At: time.Now()}, nil
			}
			return adaptiveRAMSample{}, fmt.Errorf("adaptive ram: no probe for %s", goos)
		}
	}
}

// Linux: /proc/meminfo + /proc/loadavg + PSI, total capped by the
// cgroup memory limit so a container does not budget host RAM.
func newLinuxAdaptiveRAMProbe(readFile func(string) ([]byte, error)) adaptiveRAMProbe {
	return func() (adaptiveRAMSample, error) {
		data, err := readFile("/proc/meminfo")
		if err != nil {
			return adaptiveRAMSample{}, err
		}
		s := parseAdaptiveMeminfo(data)
		if s.TotalBytes <= 0 {
			return adaptiveRAMSample{}, errors.New("adaptive ram: MemTotal missing")
		}
		s.Source, s.CPUs, s.At = "linux", runtime.NumCPU(), time.Now()
		if data, err := readFile("/proc/loadavg"); err == nil {
			if l1, _, _, ok := parseProcLoadavg(data); ok {
				s.Load1, s.LoadKnown = l1, true
			}
		}
		if data, err := readFile("/proc/pressure/memory"); err == nil {
			if psi, ok := parseAdaptiveMemoryPSI(data); ok {
				// PSI "some avg10" is % of time tasks stalled on
				// memory; ~20% stall is critical. Report PSI alone:
				// folding in availability would double-count it.
				s.Pressure = clampFloat(psi/20, 0, 1)
				s.PressureKnown = true
			}
		}
		applyAdaptiveCgroupCap(&s, readFile)
		return s, nil
	}
}

func parseAdaptiveMeminfo(data []byte) adaptiveRAMSample {
	var s adaptiveRAMSample
	var swapFree int64
	swapSeen := false
	for _, line := range strings.Split(string(data), "\n") {
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		kb, err := strconv.ParseInt(fields[0], 10, 64)
		if err != nil || kb < 0 {
			continue
		}
		switch key {
		case "MemTotal":
			s.TotalBytes = kb << 10
		case "MemAvailable":
			s.AvailableBytes, s.AvailableKnown = kb<<10, true
		case "MemFree":
			s.FreeBytes = kb << 10
		case "SwapTotal":
			s.SwapTotalBytes, swapSeen = kb<<10, true
		case "SwapFree":
			swapFree, swapSeen = kb<<10, true
		}
	}
	if !s.AvailableKnown && s.FreeBytes > 0 {
		// Very old kernels: free is a floor for available.
		s.AvailableBytes, s.AvailableKnown = s.FreeBytes, true
	}
	if swapSeen {
		s.SwapKnown = true
		s.SwapUsedBytes = max64(s.SwapTotalBytes-swapFree, 0)
	}
	return s
}

// parseAdaptiveMemoryPSI extracts "some avg10" from /proc/pressure/memory.
func parseAdaptiveMemoryPSI(data []byte) (float64, bool) {
	for _, line := range strings.Split(string(data), "\n") {
		if !strings.HasPrefix(line, "some ") {
			continue
		}
		for _, field := range strings.Fields(line) {
			if v, ok := strings.CutPrefix(field, "avg10="); ok {
				f, err := strconv.ParseFloat(v, 64)
				return f, err == nil
			}
		}
	}
	return 0, false
}

func applyAdaptiveCgroupCap(s *adaptiveRAMSample, readFile func(string) ([]byte, error)) {
	limitPaths := []struct{ limit, current string }{
		{"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"},
		{"/sys/fs/cgroup/memory/memory.limit_in_bytes",
			"/sys/fs/cgroup/memory/memory.usage_in_bytes"},
	}
	for _, p := range limitPaths {
		data, err := readFile(p.limit)
		if err != nil {
			continue
		}
		limit := parseCgroupMemLimit(string(data))
		if limit <= 0 || limit >= s.TotalBytes {
			return // this hierarchy exists and does not bind
		}
		s.TotalBytes = limit
		if data, err := readFile(p.current); err == nil {
			if current, err := strconv.ParseInt(strings.TrimSpace(string(data)), 10, 64); err == nil && current >= 0 {
				room := max64(limit-current, 0)
				if s.AvailableKnown {
					s.AvailableBytes = min64(s.AvailableBytes, room)
				}
				s.FreeBytes = min64(s.FreeBytes, room)
			}
		}
		s.AvailableBytes = min64(s.AvailableBytes, s.TotalBytes)
		return
	}
}

// macOS: sysctl for total/swap/load, vm_stat for page classes,
// kern.memorystatus_level for pressure. Each piece is best-effort;
// only hw.memsize is required.
func newDarwinAdaptiveRAMProbe(run adaptiveRAMExec) adaptiveRAMProbe {
	return func() (adaptiveRAMSample, error) {
		out, err := run("/usr/sbin/sysctl", "-n",
			"hw.memsize", "vm.swapusage", "vm.loadavg")
		if err != nil {
			// Retry with the one value we cannot do without.
			out, err = run("/usr/sbin/sysctl", "-n", "hw.memsize")
			if err != nil {
				return adaptiveRAMSample{}, err
			}
		}
		s := adaptiveRAMSample{Source: "darwin", CPUs: runtime.NumCPU(), At: time.Now()}
		for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
			line = strings.TrimSpace(line)
			switch {
			case strings.Contains(line, "total ="):
				s.SwapTotalBytes, s.SwapUsedBytes, s.SwapKnown = parseAdaptiveSwapusage(line)
			case strings.HasPrefix(line, "{"):
				fields := strings.Fields(strings.Trim(line, "{} "))
				if len(fields) > 0 {
					if f, err := strconv.ParseFloat(fields[0], 64); err == nil {
						s.Load1, s.LoadKnown = f, true
					}
				}
			case s.TotalBytes == 0:
				s.TotalBytes, _ = strconv.ParseInt(line, 10, 64)
			}
		}
		if s.TotalBytes <= 0 {
			return adaptiveRAMSample{}, errors.New("adaptive ram: hw.memsize missing")
		}
		if out, err := run("/usr/bin/vm_stat"); err == nil {
			s.AvailableBytes, s.FreeBytes, s.AvailableKnown =
				parseAdaptiveVMStat(out)
		}
		if out, err := run("/usr/sbin/sysctl", "-n", "kern.memorystatus_level"); err == nil {
			if level, err := strconv.ParseFloat(strings.TrimSpace(string(out)), 64); err == nil {
				// Level is % free. Report it alone; folding in
				// availability would double-count it.
				s.Pressure = clampFloat(1-clampFloat(level, 0, 100)/100, 0, 1)
				s.PressureKnown = true
			}
		}
		return s, nil
	}
}

// parseAdaptiveVMStat: available = free+inactive+speculative pages
// (purgeable is already counted inside inactive/active, adding it
// would double-count).
func parseAdaptiveVMStat(data []byte) (available, free int64, ok bool) {
	pageSize := int64(4096)
	pages := map[string]int64{}
	for _, line := range strings.Split(string(data), "\n") {
		if i := strings.Index(line, "page size of "); i >= 0 {
			rest := strings.Fields(line[i+len("page size of "):])
			if len(rest) > 0 {
				if n, err := strconv.ParseInt(rest[0], 10, 64); err == nil && n > 0 {
					pageSize = n
				}
			}
			continue
		}
		key, rest, found := strings.Cut(line, ":")
		if !found {
			continue
		}
		n, err := strconv.ParseInt(strings.Trim(strings.TrimSpace(rest), "."), 10, 64)
		if err == nil && n >= 0 {
			pages[strings.TrimSpace(key)] = n
		}
	}
	freePages, haveFree := pages["Pages free"]
	if !haveFree {
		return 0, 0, false
	}
	availPages := freePages + pages["Pages inactive"] + pages["Pages speculative"]
	return availPages * pageSize, freePages * pageSize, true
}

// parseAdaptiveSwapusage parses "total = 2048.00M  used = 123.45M  free = ...".
func parseAdaptiveSwapusage(line string) (total, used int64, ok bool) {
	parse := func(label string) (int64, bool) {
		i := strings.Index(line, label+" = ")
		if i < 0 {
			return 0, false
		}
		fields := strings.Fields(line[i+len(label)+3:])
		if len(fields) == 0 {
			return 0, false
		}
		return parseAdaptiveSizeSuffix(fields[0])
	}
	total, okTotal := parse("total")
	used, okUsed := parse("used")
	return total, used, okTotal || okUsed
}

func parseAdaptiveSizeSuffix(v string) (int64, bool) {
	if v == "" {
		return 0, false
	}
	mult := float64(1)
	switch v[len(v)-1] {
	case 'K', 'k':
		mult, v = 1<<10, v[:len(v)-1]
	case 'M', 'm':
		mult, v = 1<<20, v[:len(v)-1]
	case 'G', 'g':
		mult, v = 1<<30, v[:len(v)-1]
	case 'T', 't':
		mult, v = 1<<40, v[:len(v)-1]
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil || f < 0 {
		return 0, false
	}
	return int64(f * mult), true
}

// Windows: one PowerShell CIM query. FreePhysicalMemory is the
// available-equivalent; pagefile usage is the swap signal; CPU load
// % is converted onto the load-average scale (per-CPU = pct/100).
const adaptiveRAMWindowsScript = `$os = Get-CimInstance Win32_OperatingSystem
Write-Output ("total_kb=" + $os.TotalVisibleMemorySize)
Write-Output ("free_kb=" + $os.FreePhysicalMemory)
$pf = @(Get-CimInstance Win32_PageFileUsage -ErrorAction SilentlyContinue)
Write-Output ("swap_total_mb=" + (($pf | Measure-Object AllocatedBaseSize -Sum).Sum))
Write-Output ("swap_used_mb=" + (($pf | Measure-Object CurrentUsage -Sum).Sum))
$cpu = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
Write-Output ("load_pct=" + $cpu)`

func newWindowsAdaptiveRAMProbe(run adaptiveRAMExec) adaptiveRAMProbe {
	return func() (adaptiveRAMSample, error) {
		out, err := run("powershell.exe", "-NoProfile", "-NonInteractive",
			"-Command", adaptiveRAMWindowsScript)
		if err != nil {
			return adaptiveRAMSample{}, err
		}
		s, err := parseAdaptiveWindowsMemory(out)
		if err != nil {
			return adaptiveRAMSample{}, err
		}
		s.Source, s.At = "windows", time.Now()
		if s.CPUs <= 0 {
			s.CPUs = runtime.NumCPU()
		}
		return s, nil
	}
}

func parseAdaptiveWindowsMemory(data []byte) (adaptiveRAMSample, error) {
	var s adaptiveRAMSample
	swapSeen := false
	for _, line := range strings.Split(string(data), "\n") {
		key, value, ok := strings.Cut(strings.TrimSpace(line), "=")
		if !ok || value == "" {
			continue
		}
		f, err := strconv.ParseFloat(strings.TrimSpace(value), 64)
		if err != nil || f < 0 {
			continue
		}
		switch key {
		case "total_kb":
			s.TotalBytes = int64(f) << 10
		case "free_kb":
			s.FreeBytes = int64(f) << 10
			s.AvailableBytes, s.AvailableKnown = s.FreeBytes, true
		case "swap_total_mb":
			s.SwapTotalBytes, swapSeen = int64(f)<<20, true
		case "swap_used_mb":
			s.SwapUsedBytes, swapSeen = int64(f)<<20, true
		case "load_pct":
			// Convert % busy onto the load-average scale so
			// Load1/CPUs == pct/100 like unix load per CPU.
			s.CPUs = runtime.NumCPU()
			s.Load1, s.LoadKnown = f/100*float64(s.CPUs), true
		}
	}
	s.SwapKnown = swapSeen
	if s.TotalBytes <= 0 {
		return adaptiveRAMSample{}, errors.New("adaptive ram: TotalVisibleMemorySize missing")
	}
	return s, nil
}
