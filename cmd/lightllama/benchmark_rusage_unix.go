//go:build !windows

package main

import (
	"os"
	"runtime"
	"syscall"
)

// childPeakRSSBytes returns the child's peak RSS from wait4 rusage:
// ru_maxrss is KiB on Linux, bytes on macOS. This is the real RSS
// measure on Apple Silicon, where /proc sampling does not exist.
func childPeakRSSBytes(state *os.ProcessState) int64 {
	ru, ok := state.SysUsage().(*syscall.Rusage)
	if !ok || ru.Maxrss <= 0 {
		return 0
	}
	if runtime.GOOS == "darwin" {
		return ru.Maxrss
	}
	return ru.Maxrss << 10
}
