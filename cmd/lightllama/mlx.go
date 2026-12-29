package main

// MLX adaptor (Apple Silicon): delegates generation to Apple's
// mlx-lm (mlx_lm.generate) when installed, so Metal GPU execution is
// real on a Mac without pretending the native Go engine has Metal
// kernels. Honest limits:
//   - MLX consumes MLX/safetensors Hugging Face repos, NOT GGUF and
//     NOT LightLlama's CDN expert streaming; mlx-lm downloads the
//     whole MLX model on first use (its own cache).
//   - Only verified alias mappings are built in; any other model
//     must be given as an explicit MLX HF repo id or local folder.
//   - Not tested on Apple Silicon in CI/VM (Linux x86_64): command
//     construction and detection are unit-tested; end-to-end Metal
//     generation must be proven on Santos's M1 (see docs/gpu-design.md).
//
// LIGHTLLAMA_MLX_BIN overrides the mlx_lm.generate executable path
// (e.g. ~/mlx-env/bin/mlx_lm.generate when using a venv).
// The managed venv created by `lightllama mlx setup` is discovered
// automatically, so setting PATH is not necessary.

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

// mlxAliases maps LightLlama aliases to verified MLX repos.
var mlxAliases = map[string]string{
	"qwen2.5:0.5b": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
}

// mlxModelFor resolves an alias or passes through an explicit
// owner/repo id or local path. Unknown LightLlama aliases error
// instead of guessing an MLX repo that may not exist.
func mlxModelFor(name string) (string, error) {
	if repo, ok := mlxAliases[name]; ok {
		return repo, nil
	}
	if strings.Contains(name, "/") || strings.HasPrefix(name, ".") || strings.HasPrefix(name, "/") {
		return name, nil
	}
	return "", fmt.Errorf("no verified MLX mapping for %q; pass an MLX Hugging Face repo id (e.g. mlx-community/Qwen2.5-0.5B-Instruct-4bit) or a local MLX folder", name)
}

// mlxVenvPath matches the existing scripts' default and respects
// LIGHTLLAMA_HOME without editing the user's PATH or shell profile.
func mlxVenvPath(getenv func(string) string) string {
	if v := strings.TrimSpace(getenv("LIGHTLLAMA_MLX_VENV")); v != "" {
		return v
	}
	if h := strings.TrimSpace(getenv("LIGHTLLAMA_HOME")); h != "" {
		return filepath.Join(h, "mlx-venv")
	}
	if h := strings.TrimSpace(getenv("HOME")); h != "" {
		return filepath.Join(h, ".lightllama", "mlx-venv")
	}
	return filepath.Join(home(), "mlx-venv")
}

// mlxBinary finds an explicitly configured executable, then a PATH
// installation, then the managed venv. LookPath also validates that a
// configured absolute path is executable; a typo is not "detected".
func mlxBinary(getenv func(string) string, lookPath func(string) (string, error)) (string, error) {
	if bin := strings.TrimSpace(getenv("LIGHTLLAMA_MLX_BIN")); bin != "" {
		resolved, err := lookPath(bin)
		if err != nil {
			return "", fmt.Errorf("LIGHTLLAMA_MLX_BIN=%q is not executable: %w", bin, err)
		}
		return resolved, nil
	}
	if bin, err := lookPath("mlx_lm.generate"); err == nil {
		return bin, nil
	}
	return lookPath(filepath.Join(mlxVenvPath(getenv), "bin", "mlx_lm.generate"))
}

// setupMLX provisions the external MLX adaptor, never a GGUF-to-MLX
// conversion. It is an explicit user action; no global pip install,
// no model downloads, no automatic package upgrades on every update.
func setupMLX(ctx context.Context, out io.Writer) error {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return fmt.Errorf("MLX setup requires native Apple Silicon (darwin/arm64)")
	}
	venv := mlxVenvPath(os.Getenv)
	if bin, err := mlxBinary(os.Getenv, exec.LookPath); err == nil {
		fmt.Fprintf(out, "MLX: using existing executable %s\n", bin)
		fmt.Fprintln(out, "MLX setup complete; no model downloaded.")
		return nil
	} else if strings.TrimSpace(os.Getenv("LIGHTLLAMA_MLX_BIN")) != "" {
		return err // respect explicit override; do not install somewhere else
	}

	run := func(bin string, args ...string) error {
		cmd := exec.CommandContext(ctx, bin, args...)
		cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, out, out
		if err := cmd.Run(); err != nil {
			return fmt.Errorf("%s %s: %w", bin, strings.Join(args, " "), err)
		}
		return nil
	}
	const checkPython = "import platform,sys; assert platform.machine() == 'arm64', 'native arm64 Python required'; assert sys.version_info >= (3,10), 'Python 3.10+ required'"
	venvPython := filepath.Join(venv, "bin", "python")
	if _, err := exec.LookPath(venvPython); err != nil {
		pythonName := strings.TrimSpace(os.Getenv("LIGHTLLAMA_MLX_PYTHON"))
		if pythonName == "" {
			pythonName = "python3"
		}
		python, err := exec.LookPath(pythonName)
		if err != nil {
			return fmt.Errorf("MLX needs native arm64 Python 3.10+; install Python or set LIGHTLLAMA_MLX_PYTHON: %w", err)
		}
		if err := run(python, "-c", checkPython); err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Dir(venv), 0755); err != nil {
			return err
		}
		fmt.Fprintf(out, "MLX: creating isolated environment %s\n", venv)
		if err := run(python, "-m", "venv", venv); err != nil {
			return err
		}
	}
	if err := run(venvPython, "-c", checkPython); err != nil {
		return err
	}
	fmt.Fprintln(out, "MLX: installing mlx-lm into the managed environment (no models)")
	if err := run(venvPython, "-m", "pip", "install", "mlx-lm"); err != nil {
		return err
	}
	if err := run(venvPython, "-c", "import mlx.core as mx, mlx_lm; print('MLX import OK; default device:', mx.default_device())"); err != nil {
		return err
	}
	bin, err := mlxBinary(os.Getenv, exec.LookPath)
	if err != nil {
		return fmt.Errorf("mlx-lm installed but mlx_lm.generate is not executable: %w", err)
	}
	fmt.Fprintf(out, "MLX ready: %s\n", bin)
	fmt.Fprintln(out, "Try: lightllama mlx qwen2.5:0.5b \"Hola\" (first run downloads the MLX model)")
	return nil
}

// mlxCommand builds the mlx_lm.generate argv (pure, unit-tested).
func mlxCommand(bin, repo, prompt string, maxTokens int) []string {
	if maxTokens <= 0 {
		maxTokens = 256
	}
	return []string{bin, "--model", repo, "--prompt", prompt,
		"--max-tokens", fmt.Sprint(maxTokens)}
}

// detectMLX reports MLX availability for doctor/backend routing.
func detectMLX(p gpuProbe) gpuDevice {
	dev := gpuDevice{Kind: "mlx"}
	if p.goos != "darwin" || p.goarch != "arm64" {
		dev.Detail = "MLX requires Apple Silicon (darwin/arm64); this is " + p.goos + "/" + p.goarch
		return dev
	}
	if bin, err := mlxBinary(p.getenv, p.lookPath); err == nil {
		dev.Detected = true
		dev.Detail = "mlx_lm.generate at " + bin + " (Metal via MLX, external adaptor)"
	} else {
		dev.Detail = "Apple Silicon but mlx_lm.generate not found; lightllama mlx setup (or pip install mlx-lm in a venv)"
	}
	return dev
}

// runMLX implements `lightllama mlx <model> [prompt...]`.
func runMLX(args []string) error {
	if len(args) == 1 && args[0] == "setup" {
		return setupMLX(context.Background(), os.Stdout)
	}
	if len(args) == 0 {
		return fmt.Errorf("usage: lightllama mlx setup | lightllama mlx <model|mlx-repo> [prompt...] (Apple Silicon)")
	}
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return fmt.Errorf("MLX adaptor requires Apple Silicon (darwin/arm64); this binary is %s/%s — native engine route is CPU SIMD, see lightllama doctor", runtime.GOOS, runtime.GOARCH)
	}
	repo, err := mlxModelFor(args[0])
	if err != nil {
		return err
	}
	prompt := "Hola en una frase"
	if len(args) > 1 {
		prompt = strings.Join(args[1:], " ")
	}
	bin, err := mlxBinary(os.Getenv, exec.LookPath)
	if err != nil {
		return fmt.Errorf("mlx_lm.generate not found: run `lightllama mlx setup` or set LIGHTLLAMA_MLX_BIN=/path/to/mlx_lm.generate")
	}
	argv := mlxCommand(bin, repo, prompt, 256)
	fmt.Fprintf(os.Stderr, "lightllama mlx: delegating to MLX/Metal via %s (model %s; mlx-lm downloads the full MLX model on first use, no GGUF/CDN streaming)\n", bin, repo)
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	return cmd.Run()
}
