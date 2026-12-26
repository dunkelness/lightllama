//go:build windows

package main

// processCPUSeconds: no getrusage on Windows and no dependency is
// taken for it, so process CPU% / peak RSS are n/d there; Go heap
// and goroutines are still reported by the publisher.
func processCPUSeconds() (cpuSeconds float64, peakRSSBytes int64) { return 0, 0 }
