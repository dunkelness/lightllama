package main

import (
	"context"
	"errors"
	"math"
	"strings"
	"sync"
	"testing"
	"time"
)

type adaptiveRAMTestClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *adaptiveRAMTestClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *adaptiveRAMTestClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

func adaptiveRAMTestSample(total, available int64) adaptiveRAMSample {
	return adaptiveRAMSample{
		TotalBytes: total, AvailableBytes: available, AvailableKnown: true,
		CPUs: 8, Source: "test",
	}
}

func TestAdaptiveRAMBootstrapNeverTargetsSwap(t *testing.T) {
	// 16GiB RAM, 4GiB available, auto reserve 2GiB, 64GiB of swap
	// sitting there: budget must come from RAM alone (4-2=2GiB).
	c := newAdaptiveRAMController(adaptiveRAMConfig{})
	s := adaptiveRAMTestSample(16*giB, 4*giB)
	s.SwapTotalBytes, s.SwapKnown = 64*giB, true
	d := c.Observe(s)
	if d.Action != adaptiveRAMExpand || d.BudgetBytes != 2*giB || d.ReserveBytes != 2*giB {
		t.Fatalf("bootstrap decision=%+v", d)
	}
	// Even with everything "available" the desired budget stays
	// under total-reserve (and under the 80% share cap).
	d = c.Observe(adaptiveRAMTestSample(16*giB, 16*giB))
	if d.DesiredBytes > 16*giB*4/5 || d.DesiredBytes >= 16*giB {
		t.Fatalf("desired=%d must stay below physical RAM", d.DesiredBytes)
	}
	// Almost nothing available + huge swap: floor, not swap room.
	c2 := newAdaptiveRAMController(adaptiveRAMConfig{})
	s2 := adaptiveRAMTestSample(16*giB, 1*giB)
	s2.SwapTotalBytes, s2.SwapKnown = 128*giB, true
	if d2 := c2.Observe(s2); d2.BudgetBytes != 64<<20 {
		t.Fatalf("swap must not fund the budget: %+v", d2)
	}
}

func TestAdaptiveRAMExpandHysteresisConfirmStepCooldown(t *testing.T) {
	clock := &adaptiveRAMTestClock{t: time.Unix(1_700_000_000, 0)}
	c := newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes: 2 * giB, ReserveBytes: 1 * giB,
		MaxTotalFraction: -1, ExpandConfirm: 2,
		ExpandCooldown: 60 * time.Second, ShrinkCooldown: -1,
		Now: clock.Now,
	})
	ample := adaptiveRAMTestSample(16*giB, 10*giB) // ideal 2+10-1=11GiB

	if d := c.Observe(ample); d.Action != adaptiveRAMHold || d.BudgetBytes != 2*giB ||
		!strings.Contains(d.Reason, "confirming") {
		t.Fatalf("first good sample must only confirm: %+v", d)
	}
	// Second confirms; step limit caps growth at +25%.
	if d := c.Observe(ample); d.Action != adaptiveRAMExpand || d.BudgetBytes != 2*giB+giB/2 {
		t.Fatalf("confirmed expand: %+v", d)
	}
	// Next expansion needs a fresh confirmation streak...
	if d := c.Observe(ample); d.Action != adaptiveRAMHold {
		t.Fatalf("streak must reset after expand: %+v", d)
	}
	// ...and the cooldown, even once confirmed.
	clock.Advance(30 * time.Second)
	if d := c.Observe(ample); d.Action != adaptiveRAMHold ||
		!strings.Contains(d.Reason, "cooldown") {
		t.Fatalf("cooldown must hold expansion: %+v", d)
	}
	clock.Advance(31 * time.Second)
	want := int64(2*giB+giB/2) * 5 / 4
	if d := c.Observe(ample); d.Action != adaptiveRAMExpand || d.BudgetBytes != want {
		t.Fatalf("post-cooldown expand budget=%d want %d (%+v)", d.BudgetBytes, want, d)
	}

	// Inside the deadband nothing moves at all.
	c2 := newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes: 2 * giB, ReserveBytes: 1 * giB, Now: clock.Now,
	})
	d := c2.Observe(adaptiveRAMTestSample(16*giB, 1*giB+100<<20))
	if d.Action != adaptiveRAMHold || d.BudgetBytes != 2*giB ||
		d.DesiredBytes != 2*giB+100<<20 {
		t.Fatalf("deadband hold: %+v", d)
	}
}

func TestAdaptiveRAMShrinkFastEvictAndCallbacks(t *testing.T) {
	clock := &adaptiveRAMTestClock{t: time.Unix(1_700_000_000, 0)}
	var resized []adaptiveRAMDecision
	var evicted []int64
	var budgetInCallback int64
	var c *adaptiveRAMController
	c = newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes: 4 * giB, ReserveBytes: 1 * giB, ShrinkCooldown: -1,
		Now:        clock.Now,
		UsageBytes: func() (int64, bool) { return 3 * giB, true },
		OnResize: func(d adaptiveRAMDecision) {
			resized = append(resized, d)
			budgetInCallback = c.Budget() // must not deadlock
		},
		OnEvict: func(n int64, d adaptiveRAMDecision) { evicted = append(evicted, n) },
	})
	// Usage 3GiB, only 0.5GiB available, reserve 1GiB: ideal
	// 3+0.5-1=2.5GiB, applied immediately (no confirmation to shrink).
	d := c.Observe(adaptiveRAMTestSample(16*giB, giB/2))
	if d.Action != adaptiveRAMShrink || d.BudgetBytes != 2*giB+giB/2 {
		t.Fatalf("shrink decision: %+v", d)
	}
	if d.EvictBytes != giB/2 || len(resized) != 1 || len(evicted) != 1 ||
		evicted[0] != giB/2 || budgetInCallback != d.BudgetBytes {
		t.Fatalf("callbacks resized=%v evicted=%v budgetInCallback=%d",
			resized, evicted, budgetInCallback)
	}

	// Usage above the budget evicts even on a hold decision.
	var evicted2 []int64
	c2 := newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes: 4 * giB, ReserveBytes: 1 * giB, Now: clock.Now,
		UsageBytes: func() (int64, bool) { return 5 * giB, true },
		OnEvict:    func(n int64, d adaptiveRAMDecision) { evicted2 = append(evicted2, n) },
	})
	d2 := c2.Observe(adaptiveRAMTestSample(16*giB, 10*giB))
	if d2.Action != adaptiveRAMHold || d2.EvictBytes != 1*giB || len(evicted2) != 1 {
		t.Fatalf("over-budget hold must evict: %+v evicted=%v", d2, evicted2)
	}
}

func TestAdaptiveRAMEmergencyBreachesMinAndSwapSignals(t *testing.T) {
	clock := &adaptiveRAMTestClock{t: time.Unix(1_700_000_000, 0)}
	// Critical pressure: MinBytes is soft, not swapping wins.
	c := newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes: 8 * giB, MinBytes: 4 * giB, ReserveBytes: 2 * giB,
		ShrinkCooldown: time.Hour, // emergency must bypass it
		Now:            clock.Now,
	})
	// Available far below the 2GiB reserve: emergency.
	d := c.Observe(adaptiveRAMTestSample(32*giB, giB/4))
	if !d.Emergency || d.Action != adaptiveRAMShrink || d.BudgetBytes != 2*giB {
		t.Fatalf("emergency shrink below min: %+v", d)
	}
	if d.EvictBytes != 6*giB {
		t.Fatalf("emergency evict=%d want 6GiB", d.EvictBytes)
	}
	// Explicit critical pressure (PSI/memorystatus) is an emergency
	// even when availability looks ample.
	cx := newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes: 8 * giB, ReserveBytes: 2 * giB, Now: clock.Now,
	})
	pressured := adaptiveRAMTestSample(32*giB, 20*giB)
	pressured.Pressure, pressured.PressureKnown = 0.95, true
	if dx := cx.Observe(pressured); !dx.Emergency || dx.BudgetBytes != 2*giB {
		t.Fatalf("explicit critical pressure: %+v", dx)
	}

	// Stale swap use blocks expansion but never shrinks by itself.
	c2 := newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes: 2 * giB, ReserveBytes: 1 * giB, ShrinkCooldown: -1,
		ExpandCooldown: -1, ExpandConfirm: -1, Now: clock.Now,
	})
	stale := adaptiveRAMTestSample(16*giB, 10*giB)
	stale.SwapTotalBytes, stale.SwapUsedBytes, stale.SwapKnown = 4*giB, 512<<20, true
	for i := 0; i < 3; i++ {
		if d := c2.Observe(stale); d.BudgetBytes != 2*giB {
			t.Fatalf("stale swap tick %d moved budget: %+v", i, d)
		}
	}
	// Growing swap forces a shrink even with RAM available.
	c3 := newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes: 2 * giB, ReserveBytes: 1 * giB, ShrinkCooldown: -1,
		ExpandCooldown: -1, ExpandConfirm: -1, Now: clock.Now,
	})
	calm := adaptiveRAMTestSample(16*giB, 10*giB)
	calm.SwapTotalBytes, calm.SwapKnown = 4*giB, true
	c3.Observe(calm) // expands to 2.5GiB, records swapUsed=0
	growing := calm
	growing.SwapUsedBytes = 512 << 20
	d3 := c3.Observe(growing)
	if d3.Action != adaptiveRAMShrink || d3.BudgetBytes >= 2*giB+giB/2 {
		t.Fatalf("growing swap must shrink: %+v", d3)
	}
}

func TestAdaptiveRAMLoadBlocksExpandOnly(t *testing.T) {
	clock := &adaptiveRAMTestClock{t: time.Unix(1_700_000_000, 0)}
	c := newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes: 2 * giB, ReserveBytes: 1 * giB,
		ExpandCooldown: -1, ExpandConfirm: -1, ShrinkCooldown: -1,
		Now: clock.Now,
	})
	busy := adaptiveRAMTestSample(16*giB, 10*giB)
	busy.Load1, busy.LoadKnown = 32, true // 4 per CPU
	d := c.Observe(busy)
	if d.Action != adaptiveRAMHold || d.BudgetBytes != 2*giB || d.DesiredBytes != 2*giB {
		t.Fatalf("high load must block expansion, not shrink: %+v", d)
	}
	if d.LoadPerCPU != 4 {
		t.Fatalf("loadPerCPU=%v want 4", d.LoadPerCPU)
	}
	calm := busy
	calm.Load1 = 8 // 1 per CPU
	if d := c.Observe(calm); d.Action != adaptiveRAMExpand {
		t.Fatalf("calm load should allow expansion: %+v", d)
	}
}

func TestAdaptiveRAMReserveAndCaps(t *testing.T) {
	// Explicit fraction reserve + hard MaxBytes cap.
	c := newAdaptiveRAMController(adaptiveRAMConfig{
		ReserveFraction: 0.25, MaxBytes: 3 * giB,
	})
	d := c.Observe(adaptiveRAMTestSample(16*giB, 16*giB))
	if d.ReserveBytes != 4*giB || d.BudgetBytes != 3*giB {
		t.Fatalf("reserve/cap: %+v", d)
	}
	// Small machine: auto reserve is Total/8, share cap still binds.
	c2 := newAdaptiveRAMController(adaptiveRAMConfig{})
	d2 := c2.Observe(adaptiveRAMTestSample(512<<20, 512<<20))
	if d2.ReserveBytes != 64<<20 || d2.BudgetBytes > (512<<20)*4/5 {
		t.Fatalf("small machine reserve/cap: %+v", d2)
	}
	// Unknown availability: conservative quarter-RAM bootstrap, then hold.
	c3 := newAdaptiveRAMController(adaptiveRAMConfig{})
	unknown := adaptiveRAMSample{TotalBytes: 16 * giB, CPUs: 8}
	if d3 := c3.Observe(unknown); d3.BudgetBytes != 4*giB {
		t.Fatalf("unknown-available bootstrap: %+v", d3)
	}
	if d3 := c3.Observe(unknown); d3.Action != adaptiveRAMHold || d3.BudgetBytes != 4*giB {
		t.Fatalf("unknown-available must not expand: %+v", d3)
	}
	// Invalid sample is an error, budget untouched.
	if d4 := c3.Observe(adaptiveRAMSample{}); d4.Err == nil || d4.BudgetBytes != 4*giB {
		t.Fatalf("invalid sample: %+v", d4)
	}
}

func TestAdaptiveRAMProbeFailureFailSafe(t *testing.T) {
	clock := &adaptiveRAMTestClock{t: time.Unix(1_700_000_000, 0)}
	fail := true
	c := newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes: 4 * giB, MinBytes: 512 << 20, ShrinkCooldown: -1,
		ProbeFailureShrinkAfter: 3, Now: clock.Now,
		Probe: func() (adaptiveRAMSample, error) {
			if fail {
				return adaptiveRAMSample{}, errors.New("probe boom")
			}
			return adaptiveRAMTestSample(16*giB, 8*giB), nil
		},
	})
	for i, want := range []int64{4 * giB, 4 * giB, 2 * giB, 1 * giB} {
		d, err := c.Tick()
		if err == nil || d.BudgetBytes != want {
			t.Fatalf("failure tick %d: budget=%d want %d err=%v", i, d.BudgetBytes, want, err)
		}
	}
	fail = false
	if _, err := c.Tick(); err != nil {
		t.Fatalf("recovery tick: %v", err)
	}
	if snap := c.Snapshot(); snap.ProbeFailures != 0 || snap.Shrinks != 2 {
		t.Fatalf("snapshot after recovery: %+v", snap)
	}
}

func TestAdaptiveRAMLinuxProbeParsersAndCgroup(t *testing.T) {
	files := map[string]string{
		"/proc/meminfo": "MemTotal:       16777216 kB\n" +
			"MemFree:         1048576 kB\nMemAvailable:   10485760 kB\n" +
			"SwapTotal:       4194304 kB\nSwapFree:        3145728 kB\n",
		"/proc/loadavg":                 "2.50 2.00 1.50 3/456 789\n",
		"/proc/pressure/memory":         "some avg10=10.00 avg60=5.00 avg300=1.00 total=123\nfull avg10=9.00 avg60=4.00 avg300=1.00 total=99\n",
		"/sys/fs/cgroup/memory.max":     "8589934592\n", // 8GiB cap
		"/sys/fs/cgroup/memory.current": "6442450944\n", // 6GiB used
	}
	probe := newLinuxAdaptiveRAMProbe(func(path string) ([]byte, error) {
		body, ok := files[path]
		if !ok {
			return nil, errors.New("missing")
		}
		return []byte(body), nil
	})
	s, err := probe()
	if err != nil {
		t.Fatal(err)
	}
	if s.TotalBytes != 8*giB || s.AvailableBytes != 2*giB {
		t.Fatalf("cgroup cap total=%d available=%d", s.TotalBytes, s.AvailableBytes)
	}
	if s.SwapUsedBytes != 1*giB || !s.SwapKnown || s.Load1 != 2.5 {
		t.Fatalf("swap/load: %+v", s)
	}
	if !s.PressureKnown || math.Abs(s.Pressure-0.5) > 1e-9 {
		t.Fatalf("PSI pressure=%v want 0.5", s.Pressure)
	}
}

func TestAdaptiveRAMDarwinAndWindowsProbes(t *testing.T) {
	darwin := newDarwinAdaptiveRAMProbe(func(name string, args ...string) ([]byte, error) {
		switch {
		case strings.Contains(strings.Join(args, " "), "memorystatus"):
			return []byte("40\n"), nil
		case strings.Contains(name, "vm_stat"):
			return []byte("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n" +
				"Pages free:                               100000.\n" +
				"Pages active:                             300000.\n" +
				"Pages inactive:                            50000.\n" +
				"Pages speculative:                         10000.\n" +
				"Pages purgeable:                           20000.\n"), nil
		default:
			return []byte("17179869184\n" +
				"total = 2048.00M  used = 512.00M  free = 1536.00M  (encrypted)\n" +
				"{ 2.50 2.00 1.50 }\n"), nil
		}
	})
	s, err := darwin()
	if err != nil {
		t.Fatal(err)
	}
	if s.TotalBytes != 16*giB || s.AvailableBytes != 160000*16384 ||
		s.FreeBytes != 100000*16384 || s.SwapUsedBytes != 512<<20 ||
		s.Load1 != 2.5 || !s.PressureKnown || math.Abs(s.Pressure-0.6) > 1e-9 {
		t.Fatalf("darwin sample: %+v", s)
	}

	windows := newWindowsAdaptiveRAMProbe(func(name string, args ...string) ([]byte, error) {
		if name != "powershell.exe" {
			t.Fatalf("unexpected command %s", name)
		}
		return []byte("total_kb=16777216\r\nfree_kb=8388608\r\n" +
			"swap_total_mb=4096\r\nswap_used_mb=1024\r\nload_pct=50\r\n"), nil
	})
	w, err := windows()
	if err != nil {
		t.Fatal(err)
	}
	if w.TotalBytes != 16*giB || w.AvailableBytes != 8*giB ||
		w.SwapUsedBytes != 1*giB || !w.LoadKnown ||
		math.Abs(w.Load1/float64(w.CPUs)-0.5) > 1e-9 {
		t.Fatalf("windows sample: %+v", w)
	}
}

func TestAdaptiveRAMStartStopLoop(t *testing.T) {
	resized := make(chan adaptiveRAMDecision, 4)
	c := newAdaptiveRAMController(adaptiveRAMConfig{
		Interval: 2 * time.Millisecond,
		Probe: func() (adaptiveRAMSample, error) {
			return adaptiveRAMTestSample(16*giB, 8*giB), nil
		},
		OnResize: func(d adaptiveRAMDecision) { resized <- d },
	})
	if !c.Start(context.Background()) {
		t.Fatal("first Start must succeed")
	}
	if c.Start(context.Background()) {
		t.Fatal("second Start must be refused")
	}
	select {
	case d := <-resized:
		if d.BudgetBytes != 6*giB { // 8 available - 2 reserve
			t.Fatalf("loop bootstrap budget=%d want 6GiB", d.BudgetBytes)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("loop never ticked")
	}
	c.Stop()
	if snap := c.Snapshot(); snap.Running || snap.BudgetBytes != 6*giB || snap.Ticks < 1 {
		t.Fatalf("snapshot after stop: %+v", snap)
	}
	c.Stop() // idempotent
}

func TestAdaptiveRAMConfigDefaults(t *testing.T) {
	cfg := newAdaptiveRAMController(adaptiveRAMConfig{}).Config()
	if cfg.MinBytes != 64<<20 || cfg.MaxTotalFraction != 0.8 ||
		cfg.HysteresisFraction != 0.1 || cfg.ExpandConfirm != 2 ||
		cfg.PressureHigh != 0.75 || cfg.PressureCritical != 0.9 ||
		cfg.Probe == nil || cfg.Now == nil {
		t.Fatalf("defaults: %+v", cfg)
	}
}
