//go:build !linux && !darwin && !windows

package main

import (
	"errors"
	"os"
)

// Other platforms: no raw mode and no ioctl width without extra
// dependencies. `top` still works — keys need Enter, and the
// width comes from --width/$COLUMNS/the 100-column default.
func terminalWidth(f *os.File) int { return 0 }

func makeTerminalRaw(f *os.File) (func(), error) {
	return nil, errors.New("raw terminal mode unsupported on this platform")
}
