//go:build !windows

package main

import "syscall"

// diskSpaceAt measures free (available to unprivileged users) and
// total bytes on the volume holding path, which must exist; the
// caller walks to the nearest existing ancestor. No directory
// creation as a side effect.
func diskSpaceAt(path string) (free, total int64, ok bool) {
	var st syscall.Statfs_t
	if syscall.Statfs(path, &st) != nil {
		return 0, 0, false
	}
	return int64(st.Bavail) * int64(st.Bsize), int64(st.Blocks) * int64(st.Bsize), true
}
