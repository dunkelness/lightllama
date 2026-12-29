//go:build !darwin || !cgo

package main

func readDarwinTelemetry() (procSystem, int64, int64) {
	return procSystem{}, 0, 0
}
