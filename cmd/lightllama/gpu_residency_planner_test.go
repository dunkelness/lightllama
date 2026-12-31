package main

import (
	"testing"
	"time"

	"github.com/dunkelness/lightllama/internal/gpu"
)

type opportunisticFake struct {
	*fakeResidentBackend
	busy bool
}

func (f *opportunisticFake) TryUploadMatVecQ(typ uint32, w []byte, rows, cols int, shared bool) (gpu.ResidentMatrix, error) {
	if f.busy {
		return nil, nil
	}
	return f.UploadMatVecQ(typ, w, rows, cols)
}
func TestResidencyPlannerDemandReuseAndBudget(t *testing.T) {
	t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS", "1")
	f := &opportunisticFake{fakeResidentBackend: &fakeResidentBackend{Reference: gpu.NewReference()}}
	d, err := newGPUDispatcher(f, "test", 1, 16<<20)
	if err != nil {
		t.Fatal(err)
	}
	makeJob := func(expert int) gpuResidencyJob {
		j := gpuResidencyJob{deadline: time.Now().Add(time.Second)}
		for i := range j.qs {
			q, _ := testQ4KMatrix(t, 64, 256, uint32(i+expert+1))
			q.gpuTransient = true
			q.gpuIdentity = gpuWeightIdentity{namespace: 8, layer: 2, expert: expert, part: i}
			j.qs[i] = q
			j.bytes += int64(len(q.data))
		}
		return j
	}
	j := makeJob(3)
	d.tryResidencyJob(j)
	if len(d.cache) != 3 || d.speculativeBytes != j.bytes || f.uploads != 3 {
		t.Fatalf("residence not staged: entries=%d bytes=%d uploads=%d", len(d.cache), d.speculativeBytes, f.uploads)
	}
	k, _ := d.weightCacheKey(j.qs[0])
	resident := d.cache[k]
	if resident.validated.Load() || resident.moeChecked.Load() {
		t.Fatal("prediction bypassed verification")
	}
	e, ok := d.acquire(j.qs[0])
	if !ok || e != resident || e.speculative || f.uploads != 3 {
		t.Fatal("demand failed to reuse staged buffer")
	}
	d.release(e)
	d.mu.Lock()
	d.evictOneLocked(false)
	_, kept := d.cache[k]
	d.mu.Unlock()
	if !kept || len(d.cache) != 2 {
		t.Fatal("speculative cache must be evicted before demand")
	}
	d.budget = d.bytes
	d.tryResidencyJob(makeJob(4))
	if len(d.cache) != 2 || f.uploads != 3 {
		t.Fatal("speculation displaced demand")
	}
	d.budget = 16 << 20
	f.busy = true
	d.tryResidencyJob(makeJob(5))
	if f.uploads != 3 {
		t.Fatal("busy backend not skipped")
	}
	f.busy = false
	expired := makeJob(6)
	expired.deadline = time.Now().Add(-time.Second)
	d.tryResidencyJob(expired)
	if f.uploads != 3 {
		t.Fatal("expired job uploaded")
	}
}
func TestResidencyClockBoundedLead(t *testing.T) {
	var c gpuResidencyClock
	c.note(4)
	if c.deadline(6, 40).IsZero() || !c.deadline(20, 40).IsZero() {
		t.Fatal("invalid lead horizon")
	}
	c.note(39)
	if c.deadline(1, 40).IsZero() {
		t.Fatal("next token lead should wrap")
	}
}

func TestResidencyAdmissionBackoff(t *testing.T) {
	d := &gpuDispatcher{}
	start := time.Unix(100, 0)
	if !d.residencyPermit(start) || d.residencyPermit(start.Add(time.Millisecond)) {
		t.Fatal("admission burst")
	}
	for i := 0; i < 4; i++ {
		d.residencyFeedback(false)
	}
	next := start.Add(50 * time.Millisecond)
	if !d.residencyPermit(next) || d.residencyPermit(next.Add(100*time.Millisecond)) {
		t.Fatal("failed work must back off")
	}
	for i := 0; i < 20; i++ {
		d.residencyFeedback(false)
	}
	next = next.Add(250 * time.Millisecond)
	if !d.residencyPermit(next) || d.residencyPermit(next.Add(500*time.Millisecond)) {
		t.Fatal("sustained failures should throttle")
	}
	d.residencyFeedback(true)
	next = next.Add(time.Second)
	if !d.residencyPermit(next) || !d.residencyPermit(next.Add(50*time.Millisecond)) {
		t.Fatal("successful upload must recover")
	}
}
