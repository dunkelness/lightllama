//go:build !windows

package main

import (
	"runtime"
	"syscall"
)

// processCPUSeconds returns this process's user+system CPU time and
// peak RSS from getrusage(RUSAGE_SELF). ru_maxrss is KiB on Linux,
// bytes on macOS (same convention as benchmark_rusage_unix.go).
// Zeros mean n/d.
func processCPUSeconds() (cpuSeconds float64, peakRSSBytes int64) {
	var ru syscall.Rusage
	if syscall.Getrusage(syscall.RUSAGE_SELF, &ru) != nil {
		return 0, 0
	}
	cpuSeconds = float64(ru.Utime.Sec) + float64(ru.Utime.Usec)/1e6 +
		float64(ru.Stime.Sec) + float64(ru.Stime.Usec)/1e6
	if ru.Maxrss > 0 {
		if runtime.GOOS == "darwin" {
			peakRSSBytes = ru.Maxrss
		} else {
			peakRSSBytes = ru.Maxrss << 10
		}
	}
	return cpuSeconds, peakRSSBytes
}
