//go:build windows

package main

func diskFreeBytes(path string) int64 { return 0 }
