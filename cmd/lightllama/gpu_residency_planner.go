package main

import (
	"os"
	"sync/atomic"
	"time"

	"github.com/dunkelness/lightllama/internal/gpu"
)

// All sources of locally staged experts share this one dispatcher queue.
// No inference path waits for it, and predictions don't earn verified
// residence or displace existing demand weights.
const gpuResidencyQueueLimit = 16
const gpuResidencyByteLimit = 8 << 20

var gpuResidencyQueued, gpuResidencyUploaded, gpuResidencyBytes, gpuResidencyUsed, gpuResidencyWasted, gpuResidencyBusy, gpuResidencyExpired, gpuResidencyBudgetSkipped, gpuResidencyDraftHints, gpuResidencyThrottled, gpuResidencyAlreadyReady atomic.Int64

type gpuResidencyJob struct {
	key      gpuWeightIdentity
	qs       [3]*quantMatrix
	deadline time.Time
	bytes    int64
}

func gpuResidencyEnabled() bool {
	return os.Getenv("LIGHTLLAMA_METAL_RESIDENCY_PLAN") == "1" && prefetchEnabled()
}

// Separate the draft-source experiment from the residency worker. Draft
// route unions cost CPU even on a fully resident/warm cache.
func gpuResidencyDraftEnabled() bool {
	return gpuResidencyEnabled() && os.Getenv("LIGHTLLAMA_METAL_RESIDENCY_DRAFTS") == "1"
}

// One cheap atomic admission per interval, never spin or launch workers
// for every prediction. Consecutive no-op/busy/budget skips cause a
// bounded cooldown. A successful upload restores the low-rate probe.
func (d *gpuDispatcher) residencyPermit(now time.Time) bool {
	ns := now.UnixNano()
	next := d.residencyNextNS.Load()
	if ns < next {
		return false
	}
	delay := 50 * time.Millisecond
	streak := d.residencyMissStreak.Load()
	if streak >= 12 {
		delay = time.Second
	} else if streak >= 4 {
		delay = 250 * time.Millisecond
	}
	return d.residencyNextNS.CompareAndSwap(next, ns+int64(delay))
}
func (d *gpuDispatcher) residencyFeedback(uploaded bool) {
	if uploaded {
		d.residencyMissStreak.Store(0)
		return
	}
	if d.residencyMissStreak.Load() < 12 {
		d.residencyMissStreak.Add(1)
	}
}

// Clock is an advisory per-model estimate. A concurrent request or a
// different batch size can make the estimate inaccurate; expiry then
// discards speculative work, never actual demand.
type gpuResidencyClock struct {
	layer           atomic.Int32
	lastNS, layerNS atomic.Int64
}

func (c *gpuResidencyClock) note(layer int) {
	now := time.Now().UnixNano()
	last := c.lastNS.Swap(now)
	if last > 0 {
		sample := now - last
		if sample > 0 && sample < int64(250*time.Millisecond) {
			old := c.layerNS.Load()
			if old == 0 {
				old = sample
			}
			c.layerNS.Store((old*7 + sample) / 8)
		}
	}
	c.layer.Store(int32(layer))
}
func (c *gpuResidencyClock) deadline(target, layers int) time.Time {
	lead := target - int(c.layer.Load())
	if lead <= 0 {
		lead += layers
	}
	if lead <= 0 || lead > 8 {
		return time.Time{}
	}
	ns := c.layerNS.Load()
	if ns == 0 {
		ns = int64(20 * time.Millisecond)
	}
	return time.Now().Add(time.Duration(max(int64(2*time.Millisecond), min(int64(250*time.Millisecond), int64(lead)*ns))))
}
func (d *gpuDispatcher) queueResidency(w expertFFNWeights, deadline time.Time) {
	if deadline.IsZero() || time.Now().After(deadline) || !w.quantized() || nativeResources.level.Load() != 0 || d.disabled.Load() || d.backend.Kind() != gpu.KindMetal {
		return
	}
	if _, ok := d.resident.(gpu.OpportunisticResidentBackend); !ok {
		return
	}
	j := gpuResidencyJob{deadline: deadline, qs: [3]*quantMatrix{w.QGate.q, w.QUp.q, w.QDown.q}}
	for i, q := range j.qs {
		if q == nil || !q.gpuTransient || q.gpuIdentity.namespace == 0 || q.gpuIdentity.part != i || !gpu.MatVecSupportedTypeFor(d.backend.Kind(), q.typ) || int64(q.rows)*int64(q.cols) < d.minElems {
			return
		}
		if i == 0 {
			j.key = q.gpuIdentity
		} else if q.gpuIdentity.namespace != j.key.namespace || q.gpuIdentity.layer != j.key.layer || q.gpuIdentity.expert != j.key.expert {
			return
		}
		j.bytes += int64(len(q.data))
	}
	if !d.residencyPermit(time.Now()) {
		gpuResidencyThrottled.Add(1)
		return
	}
	if !d.residencyMu.TryLock() {
		d.residencyFeedback(false)
		gpuResidencyBusy.Add(1)
		return
	}
	// Drop expired pending work before admission. Deduplicate all predictors.
	keep := d.residencyQueue[:0]
	now := time.Now()
	for _, old := range d.residencyQueue {
		if !now.Before(old.deadline) {
			d.residencyQueuedBytes -= old.bytes
			gpuResidencyExpired.Add(1)
		} else {
			keep = append(keep, old)
		}
	}
	clear(d.residencyQueue[len(keep):])
	d.residencyQueue = keep
	for _, old := range keep {
		if old.key == j.key {
			d.residencyMu.Unlock()
			return
		}
	}
	if len(keep) >= gpuResidencyQueueLimit || d.residencyQueuedBytes+j.bytes > gpuResidencyByteLimit {
		d.residencyMu.Unlock()
		gpuResidencyBudgetSkipped.Add(1)
		d.residencyFeedback(false)
		return
	}
	d.residencyQueue = append(d.residencyQueue, j)
	d.residencyQueuedBytes += j.bytes
	gpuResidencyQueued.Add(1)
	start := !d.residencyRunning
	d.residencyRunning = true
	d.residencyMu.Unlock()
	if start {
		go d.runResidencyQueue()
	}
}
func (d *gpuDispatcher) runResidencyQueue() {
	for {
		d.residencyMu.Lock()
		if len(d.residencyQueue) == 0 {
			d.residencyRunning = false
			d.residencyMu.Unlock()
			return
		}
		earliest := 0
		for i := 1; i < len(d.residencyQueue); i++ {
			if d.residencyQueue[i].deadline.Before(d.residencyQueue[earliest].deadline) {
				earliest = i
			}
		}
		j := d.residencyQueue[earliest]
		last := len(d.residencyQueue) - 1
		d.residencyQueue[earliest] = d.residencyQueue[last]
		d.residencyQueue[last] = gpuResidencyJob{}
		d.residencyQueue = d.residencyQueue[:last]
		d.residencyQueuedBytes -= j.bytes
		d.residencyMu.Unlock()
		d.residencyFeedback(d.tryResidencyJob(j))
	}
}
func (d *gpuDispatcher) tryResidencyJob(j gpuResidencyJob) (uploaded bool) {
	if !time.Now().Before(j.deadline) {
		gpuResidencyExpired.Add(1)
		return
	}
	if !d.mu.TryLock() {
		gpuResidencyBusy.Add(1)
		return
	}
	defer d.mu.Unlock()
	if d.disabled.Load() || nativeResources.level.Load() != 0 {
		return
	}
	uploader, ok := d.resident.(gpu.OpportunisticResidentBackend)
	if !ok {
		return
	}
	var keys [3]gpuCacheKey
	var missing int64
	for i, q := range j.qs {
		key, ok := d.weightCacheKey(q)
		if !ok || key.identity.namespace == 0 {
			return
		}
		keys[i] = key
		if d.cache[key] == nil {
			missing += int64(len(q.data))
		}
	}
	if missing == 0 {
		gpuResidencyAlreadyReady.Add(1)
		return
	}
	// Keep the protected and demand LRU untouched. Adapt the speculative
	// cap downward when its actual-use feedback is poor.
	capBytes := min(int64(gpuResidencyByteLimit), d.budget/64)
	used, wasted := gpuResidencyUsed.Load(), gpuResidencyWasted.Load()
	if used+wasted >= 32 && used*4 < used+wasted {
		capBytes /= 4
	}
	if d.bytes+missing > d.budget || d.speculativeBytes+missing > capBytes {
		gpuResidencyBudgetSkipped.Add(1)
		return
	}
	for i, q := range j.qs {
		if d.cache[keys[i]] != nil {
			continue
		}
		if !time.Now().Before(j.deadline) {
			gpuResidencyExpired.Add(1)
			return
		}
		started := time.Now()
		mat, err := uploader.TryUploadMatVecQ(q.typ, q.data, q.rows, q.cols, gpu.SharedWeightsEnabled())
		if err != nil || mat == nil {
			gpuResidencyBusy.Add(1)
			return
		}
		d.uploadWallNS.Add(int64(time.Since(started)))
		e := &gpuCacheEntry{key: keys[i], mat: mat, bytes: int64(len(q.data)), speculative: true}
		if m, ok := mat.(interface{ SharedWeightBacking() bool }); ok && m.SharedWeightBacking() {
			e.sharedPage = sharedExpertPages.deviceAdd(q.data)
		}
		d.cache[keys[i]] = e
		d.byIdentity[keys[i].identity] = e
		d.bytes += e.bytes
		d.speculativeBytes += e.bytes
		e.lru = d.speculativeLRU.PushFront(e)
		d.uploads.Add(1)
		gpuResidencyUploaded.Add(1)
		uploaded = true
		gpuResidencyBytes.Add(e.bytes)
	}
	return
}
