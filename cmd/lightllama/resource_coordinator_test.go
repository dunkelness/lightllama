package main

import (
	"fmt"
	"testing"
	"time"
)

func TestResourceCoordinatorPressureRecovery(t *testing.T) {
	var r resourceCoordinator
	s := adaptiveRAMSample{TotalBytes: 16<<30, AvailableBytes: 5<<30, AvailableKnown: true, SwapKnown: true}
	if r.observe(s) != 0 {
		t.Fatal("healthy sample constrained")
	}
	s.AvailableBytes = 256<<20
	if r.observe(s) != 2 || resourceScaledBudget(512<<20, r.level.Load()) != 128<<20 {
		t.Fatal("critical sample did not shrink caches")
	}
	s.AvailableBytes = 5<<30
	for i := 0; i < 2; i++ {
		if r.observe(s) != 2 {
			t.Fatal("recovered before hysteresis")
		}
	}
	if r.observe(s) != 1 {
		t.Fatal("expected staged recovery")
	}
	for i := 0; i < 3; i++ {
		r.observe(s)
	}
	if r.level.Load() != 0 {
		t.Fatal("healthy samples did not restore budget")
	}
}

func TestCDNGateAdaptiveConcurrency(t *testing.T) {
	g := newCDNGate(16)
	now := time.Unix(100, 0)
	g.observeResult(fmt.Errorf("status=416"), now)
	if g.activeLimit() != 16 {
		t.Fatal("range error incorrectly reduced concurrency")
	}
	g.observeResult(fmt.Errorf("status=429"), now)
	g.observeResult(fmt.Errorf("status=503"), now.Add(time.Millisecond))
	if g.activeLimit() != 8 {
		t.Fatal("congestion should cut once per burst")
	}
	for i := 0; i < 16; i++ {
		g.observeResult(nil, now.Add(3*time.Second))
	}
	if g.activeLimit() != 9 {
		t.Fatal("successful requests should recover additively")
	}
	if budget := adaptivePrefetchBudget(8<<20, 8, 1, 0); budget != 8<<20 {
		t.Fatalf("queued demand prefetch budget=%d", budget)
	}
	if budget := adaptivePrefetchBudget(8<<20, 8, 0, 0); budget != 64<<20 {
		t.Fatalf("idle prefetch budget=%d", budget)
	}
	if budget := adaptivePrefetchBudget(0, 8, 0, 0); budget != -1 {
		t.Fatal("cold start changed")
	}
}

func TestResourceCoordinatorTelemetryFailureShrinks(t *testing.T) {
	var r resourceCoordinator
	for i := 0; i < 3; i++ {
		r.observeFailure()
	}
	if r.level.Load() != 1 {
		t.Fatal("missing telemetry did not constrain auto allocation")
	}
	for i := 0; i < 3; i++ {
		r.observeFailure()
	}
	if r.level.Load() != 2 {
		t.Fatal("prolonged telemetry failure did not shrink caches")
	}
}

func TestResourceCoordinatorSharedBudgetCredit(t *testing.T){
 s:=adaptiveRAMSample{TotalBytes:16<<30,AvailableBytes:4<<30,AvailableKnown:true}
 if got:=sharedBudgetCredit(s,0,2<<30);got!=512<<20{t.Fatal(got)}
 if sharedBudgetCredit(s,1,2<<30)!=0 || sharedBudgetCredit(s,0,0)!=0{t.Fatal("unsafe credit")}
 s.AvailableBytes=2<<30
 if sharedBudgetCredit(s,0,2<<30)!=0{t.Fatal("reserve consumed")}
 s.AvailableKnown=false
 if sharedBudgetCredit(s,0,2<<30)!=0{t.Fatal("unknown headroom")}
}

func TestResourceCoordinatorSharedCreditRamp(t *testing.T){
 var c sharedCreditTuner
 if c.observe(512<<20,false)!=0{t.Fatal("unneeded credit")}
 if c.observe(512<<20,true)!=128<<20 || c.observe(512<<20,true)!=256<<20{t.Fatal("ramp")}
 if c.observe(128<<20,false)!=128<<20 || c.observe(0,true)!=0{t.Fatal("did not revoke credit")}
}

func TestResourceExtendedSharedBudget(t *testing.T){
 t.Setenv("LIGHTLLAMA_METAL_SHARED_BUDGET_EXTENDED","1")
 s:=adaptiveRAMSample{TotalBytes:16<<30,AvailableBytes:6<<30,AvailableKnown:true}
 if got:=sharedBudgetCredit(s,0,3<<30);got<=768<<20||got>1536<<20{t.Fatal(got)}
 if sharedBudgetCredit(s,1,3<<30)!=0{t.Fatal("pressure")}
 s.AvailableKnown=false
 if sharedBudgetCredit(s,0,3<<30)!=0{t.Fatal("unknown headroom")}
}
