//go:build !windows

package main

import (
	"os"
	"syscall"
)

func diskFreeBytes(path string) int64 {
	_ = os.MkdirAll(path, 0700)
	var st syscall.Statfs_t
	if syscall.Statfs(path, &st) != nil {
		return 0
	}
	return int64(st.Bavail) * int64(st.Bsize)
}
