package main

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestMLXModelFor(t *testing.T) {
	repo, err := mlxModelFor("qwen2.5:0.5b")
	if err != nil || repo != "mlx-community/Qwen2.5-0.5B-Instruct-4bit" {
		t.Fatalf("alias repo=%q err=%v", repo, err)
	}
	if repo, err = mlxModelFor("mlx-community/Some-Model-4bit"); err != nil || repo != "mlx-community/Some-Model-4bit" {
		t.Fatalf("passthrough repo=%q err=%v", repo, err)
	}
	if _, err = mlxModelFor("qwen4:35b-a3b"); err == nil {
		t.Fatal("unverified alias mapping guessed")
	}
}

func TestMLXCommandAndDetect(t *testing.T) {
	argv := mlxCommand("/venv/bin/mlx_lm.generate", "mlx-community/X-4bit", "hola", 0)
	joined := strings.Join(argv, " ")
	for _, want := range []string{"mlx_lm.generate", "--model mlx-community/X-4bit", "--prompt hola", "--max-tokens 256"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("argv %q missing %q", joined, want)
		}
	}
	// Linux VM: MLX honestly not detected.
	dev := detectMLX(fakeProbe("linux", "amd64", nil, nil, nil))
	if dev.Detected {
		t.Fatalf("mlx detected on linux: %+v", dev)
	}
	// Apple Silicon with mlx-lm installed: detected.
	dev = detectMLX(fakeProbe("darwin", "arm64",
		map[string]string{"mlx_lm.generate": "/venv/bin/mlx_lm.generate"}, nil, nil))
	if !dev.Detected {
		t.Fatalf("mlx not detected on darwin/arm64 with binary: %+v", dev)
	}
	// Apple Silicon without mlx-lm: not detected, install hint.
	dev = detectMLX(fakeProbe("darwin", "arm64", nil, nil, nil))
	if dev.Detected || !strings.Contains(dev.Detail, "pip install mlx-lm") {
		t.Fatalf("mlx bare darwin: %+v", dev)
	}
	// LIGHTLLAMA_MLX_BIN override wins.
	bin, err := mlxBinary(func(k string) string {
		if k == "LIGHTLLAMA_MLX_BIN" {
			return "/custom/mlx_lm.generate"
		}
		return ""
	}, func(name string) (string, error) {
		if name == "/custom/mlx_lm.generate" {
			return name, nil
		}
		return "", errNotFound
	})
	if err != nil || bin != "/custom/mlx_lm.generate" {
		t.Fatalf("override bin=%q err=%v", bin, err)
	}
}

var errNotFound = &mlxTestError{"not found"}

type mlxTestError struct{ s string }

func (e *mlxTestError) Error() string { return e.s }

func TestMLXManagedVenvDiscovery(t *testing.T) {
	root := t.TempDir()
	env := map[string]string{"LIGHTLLAMA_HOME": root}
	get := func(k string) string { return env[k] }
	managed := filepath.Join(root, "mlx-venv", "bin", "mlx_lm.generate")
	lookup := func(name string) (string, error) {
		if name == managed {
			return name, nil
		}
		return "", errNotFound
	}
	if got, err := mlxBinary(get, lookup); err != nil || got != managed {
		t.Fatalf("managed binary %q err=%v, want %q", got, err, managed)
	}
	env["LIGHTLLAMA_MLX_BIN"] = "/missing/override"
	if _, err := mlxBinary(get, lookup); err == nil {
		t.Fatal("invalid explicit override must not silently use managed venv")
	}
	delete(env, "LIGHTLLAMA_MLX_BIN")
	env["LIGHTLLAMA_MLX_VENV"] = filepath.Join(root, "custom")
	if got := mlxVenvPath(get); got != env["LIGHTLLAMA_MLX_VENV"] {
		t.Fatalf("custom venv %q", got)
	}
}
