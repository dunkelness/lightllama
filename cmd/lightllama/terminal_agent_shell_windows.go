//go:build windows

package main

import (
	"os/exec"
	"strconv"
)

// configureAgentShell kills the cmd.exe tree on timeout/Ctrl-C.
func configureAgentShell(cmd *exec.Cmd) {
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		_ = exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(cmd.Process.Pid)).Run()
		return cmd.Process.Kill()
	}
}
