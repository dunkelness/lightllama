//go:build darwin && cgo

package main

// Keep the command package pure Go + assembly. Mach calls live in a
// separate cgo package; otherwise go build rejects dot_arm64.s.
import "github.com/dunkelness/lightllama/internal/hostmetrics"

func readDarwinTelemetry() (procSystem, int64, int64) {
	v:=hostmetrics.Read()
	return procSystem{total:v.Total,idle:v.Idle,memFree:v.FreeBytes,memAvailable:v.AvailableBytes},v.RSS,v.Footprint
}
