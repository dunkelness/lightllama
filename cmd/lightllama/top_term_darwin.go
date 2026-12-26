//go:build darwin

package main

import (
	"os"
	"syscall"
	"unsafe"
)

// macOS terminal helpers for `lightllama top`, stdlib only:
// TIOCGETA/TIOCSETA for raw mode, TIOCGWINSZ for the width.

type topWinsize struct {
	rows, cols, xpix, ypix uint16
}

func terminalWidth(f *os.File) int {
	var ws topWinsize
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(),
		uintptr(syscall.TIOCGWINSZ), uintptr(unsafe.Pointer(&ws)))
	if errno != 0 {
		return 0
	}
	return int(ws.cols)
}

// makeTerminalRaw switches f to single-keypress mode (no echo, no
// line buffering; ISIG stays on so Ctrl-C still signals) and
// returns the restore func.
func makeTerminalRaw(f *os.File) (func(), error) {
	var old syscall.Termios
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, f.Fd(),
		uintptr(syscall.TIOCGETA), uintptr(unsafe.Pointer(&old)), 0, 0, 0); errno != 0 {
		return nil, errno
	}
	raw := old
	raw.Lflag &^= syscall.ICANON | syscall.ECHO
	raw.Cc[syscall.VMIN] = 1
	raw.Cc[syscall.VTIME] = 0
	if _, _, errno := syscall.Syscall6(syscall.SYS_IOCTL, f.Fd(),
		uintptr(syscall.TIOCSETA), uintptr(unsafe.Pointer(&raw)), 0, 0, 0); errno != 0 {
		return nil, errno
	}
	return func() {
		_, _, _ = syscall.Syscall6(syscall.SYS_IOCTL, f.Fd(),
			uintptr(syscall.TIOCSETA), uintptr(unsafe.Pointer(&old)), 0, 0, 0)
	}, nil
}
