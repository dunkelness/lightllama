//go:build windows

package main

import "os"

// childPeakRSSBytes: no rusage on Windows; the child's sampled RSS /
// heap fields are the fallback and are labelled as such.
func childPeakRSSBytes(state *os.ProcessState) int64 { return 0 }
