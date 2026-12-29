package main

import (
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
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
		tick := func() {
			var level int32
			if s, err := probe(); err == nil {
				level = nativeResources.observe(s)
			} else {
				level = nativeResources.observeFailure()
			}
			if d := activeGPUDispatcher.Load(); d != nil && d.adaptiveBudget {
				d.resizeBudget(resourceScaledBudget(d.baseBudget, level))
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
