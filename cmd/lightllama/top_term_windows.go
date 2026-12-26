//go:build windows

package main

import (
	"os"
	"syscall"
	"unsafe"
)

// Windows console helpers for `lightllama top`, stdlib only
// (kernel32 via LazyDLL, no extra dependency).

var (
	topKernel32                  = syscall.NewLazyDLL("kernel32.dll")
	topGetConsoleMode            = topKernel32.NewProc("GetConsoleMode")
	topSetConsoleMode            = topKernel32.NewProc("SetConsoleMode")
	topGetConsoleScreenBufferInf = topKernel32.NewProc("GetConsoleScreenBufferInfo")
)

const (
	topEnableLineInput = 0x0002
	topEnableEchoInput = 0x0004
	topEnableProcessed = 0x0001 // keep: Ctrl-C still signals
)

type topCoord struct{ x, y int16 }
type topSmallRect struct{ left, top, right, bottom int16 }
type topConsoleScreenBufferInfo struct {
	size              topCoord
	cursorPosition    topCoord
	attributes        uint16
	window            topSmallRect
	maximumWindowSize topCoord
}

func terminalWidth(f *os.File) int {
	var info topConsoleScreenBufferInfo
	r, _, _ := topGetConsoleScreenBufferInf.Call(f.Fd(),
		uintptr(unsafe.Pointer(&info)))
	if r == 0 {
		return 0
	}
	return int(info.window.right-info.window.left) + 1
}

// makeTerminalRaw switches the console input to single-keypress
// mode (no echo, no line buffering) and returns the restore func.
func makeTerminalRaw(f *os.File) (func(), error) {
	var old uint32
	r, _, err := topGetConsoleMode.Call(f.Fd(), uintptr(unsafe.Pointer(&old)))
	if r == 0 {
		return nil, err
	}
	raw := (old &^ (topEnableLineInput | topEnableEchoInput)) | topEnableProcessed
	if r, _, err := topSetConsoleMode.Call(f.Fd(), uintptr(raw)); r == 0 {
		return nil, err
	}
	return func() {
		_, _, _ = topSetConsoleMode.Call(f.Fd(), uintptr(old))
	}, nil
}
