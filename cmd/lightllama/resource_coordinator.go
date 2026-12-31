package main

import (
	"os"
 "runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"
 "github.com/dunkelness/lightllama/internal/gpu"
)

// resourceCoordinator shares one pressure signal across native resident
// caches and speculative network admission. Auto budgets recover slowly;
// explicit operator budgets are not resized. No model is retained here.
type resourceCoordinator struct {
	level atomic.Int32 // 0=normal, 1=constrained, 2=critical
	healthy int
	prevSwap int64
	haveSwap bool
	probeFailures int
}

// observe is serialized by the sampler. Readers only access level.
func (r *resourceCoordinator) observe(s adaptiveRAMSample) int32 {
	current := r.level.Load()
	if s.TotalBytes <= 0 || (!s.AvailableKnown && !s.PressureKnown) {
		return r.observeFailure()
	}
	r.probeFailures = 0
	reserve := s.TotalBytes / 8
	growingSwap := s.SwapKnown && r.haveSwap && s.SwapUsedBytes-r.prevSwap > max64(64<<20, s.TotalBytes/200)
	r.prevSwap, r.haveSwap = s.SwapUsedBytes, s.SwapKnown
	next := int32(0)
	switch {
	case s.PressureKnown && s.Pressure >= 0.90,
		s.AvailableKnown && s.AvailableBytes < reserve/4,
		growingSwap && s.AvailableKnown && s.AvailableBytes < reserve:
		next = 2
	case s.PressureKnown && s.Pressure >= 0.75,
		s.AvailableKnown && s.AvailableBytes < reserve,
		growingSwap:
		next = 1
	}
	if next > current {
		r.healthy = 0
		r.level.Store(next)
	} else if next < current {
		// Unknown available memory or continuing swap pressure cannot
		// justify growing residency, even if a probe partially succeeds.
		if s.AvailableKnown && s.AvailableBytes >= reserve && !growingSwap {
			r.healthy++
			if r.healthy >= 3 {
				r.level.Store(current-1)
				r.healthy = 0
			}
		} else {
			r.healthy = 0
		}
	} else {
		r.healthy = 0
	}
	return r.level.Load()
}

// With the performance envelope, losing pressure telemetry must
// not silently leave several GiB of speculative residency enabled.
func (r *resourceCoordinator) observeFailure() int32 {
	r.probeFailures++
	r.healthy = 0
	if r.probeFailures >= 6 {
		r.level.Store(2)
	} else if r.probeFailures >= 3 && r.level.Load() < 1 {
		r.level.Store(1)
	}
	return r.level.Load()
}

func resourceScaledBudget(base int64, level int32) int64 {
	switch level {
	case 2:
		return base / 4
	case 1:
		return base / 2
	default:
		return base
	}
}

var nativeResources resourceCoordinator
var resourceOnce sync.Once

func automaticResourceBudget(env string) bool {
	v := strings.TrimSpace(os.Getenv(env))
	return speedEnvEnabled("LIGHTLLAMA_RESOURCE_ADAPTIVE") &&
		(v == "" || strings.EqualFold(v, "auto"))
}

func startResourceCoordinator() {
	if !speedEnvEnabled("LIGHTLLAMA_RESOURCE_ADAPTIVE") || strings.HasSuffix(os.Args[0], ".test") {
		return
	}
	resourceOnce.Do(func() {
		probe := defaultAdaptiveRAMProbe()
		var credit sharedCreditTuner
  var previousEvictions int64
  tick := func() {
			var level int32
			s,err:=probe()
   if err == nil {
				level = nativeResources.observe(s)
			} else {
				level = nativeResources.observeFailure()
			}
			if d := activeGPUDispatcher.Load(); d != nil && d.adaptiveBudget {
				target:=resourceScaledBudget(d.baseBudget,level)
    capCredit:=int64(0)
    if err==nil && gpu.SharedWeightsEnabled() && sharedBudgetEnabled(runtime.GOOS,runtime.GOARCH,s.TotalBytes) {
     capCredit=sharedBudgetCredit(s,level,sharedExpertPages.overlapBytes())
    }
    evictions:=d.evictions.Load()
    target+=credit.observe(capCredit,evictions>previousEvictions)
    previousEvictions=evictions
    d.resizeBudget(target)
			}
		}
		// Prime the pressure signal before the first large residency
		// allocation; subsequent samples are cheap periodic probes.
		tick()
		go func() {
			t := time.NewTicker(5*time.Second)
			defer t.Stop()
			for range t.C {
				tick()
			}
		}()
	})
}

// Explicit flags still win. Only the known 16 GiB Apple unified-memory
// profile opts in automatically; the measured overlap and headroom gates
// below never grant a credit when pressure telemetry is missing.
func sharedBudgetEnabled(goos,goarch string,mem int64)bool{
 if strings.TrimSpace(os.Getenv("LIGHTLLAMA_METAL_SHARED_BUDGET"))!="" {return speedEnvEnabled("LIGHTLLAMA_METAL_SHARED_BUDGET")}
 return apple16GiBPerformance(goos,goarch,mem) && automaticResourceBudget("LIGHTLLAMA_EXPERT_RAM_CACHE_MB")
}

// Reclaim a bounded part of confirmed overlap, never historical upload
// savings. Keep the system reserve, and allow no bonus under pressure or
// unknown telemetry. A small cap bounds lag between five-second samples.
func sharedBudgetCredit(s adaptiveRAMSample,level int32,overlap int64)int64{
 if level!=0 || !s.AvailableKnown || s.TotalBytes<=0 || overlap<=0{return 0}
 reserve:=s.TotalBytes/8
 if os.Getenv("LIGHTLLAMA_METAL_SHARED_BUDGET_EXTENDED")=="1" && s.TotalBytes>=15<<30 && s.AvailableBytes>=reserve {
  return min64(1536<<20,min64(overlap/2,max64(0,(s.AvailableBytes-reserve)/3)))
 }
 return min64(768<<20,min64(overlap/3,max64(0,(s.AvailableBytes-reserve)/4)))
}

// Add at most 128 MiB per healthy sample when real eviction pressure
// exists. A shrinking overlap or pressure immediately revokes the credit.
type sharedCreditTuner struct { current int64 }
func (t *sharedCreditTuner) observe(cap int64,evicting bool)int64{
 cap=max64(0,cap)
 if cap<t.current{t.current=cap}else if evicting{t.current=min64(cap,t.current+(128<<20))}
 return t.current
}
