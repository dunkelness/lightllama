//go:build !windows

package main

import (
	"os/exec"
	"syscall"
)

// configureAgentShell puts shell in its own process group and kills
// the whole group on timeout/Ctrl-C, so children do not outlive it.
func configureAgentShell(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		return cmd.Process.Kill()
	}
}
