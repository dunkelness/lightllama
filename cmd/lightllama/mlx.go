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

import (
	"fmt"
	"os"
	"os/exec"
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

// mlxBinary finds mlx_lm.generate via LIGHTLLAMA_MLX_BIN or PATH.
func mlxBinary(getenv func(string) string, lookPath func(string) (string, error)) (string, error) {
	if bin := strings.TrimSpace(getenv("LIGHTLLAMA_MLX_BIN")); bin != "" {
		return bin, nil
	}
	return lookPath("mlx_lm.generate")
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
		dev.Detail = "Apple Silicon but mlx_lm.generate not on PATH; pip install mlx-lm (venv: set LIGHTLLAMA_MLX_BIN)"
	}
	return dev
}

// runMLX implements `lightllama mlx <model> [prompt...]`.
func runMLX(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: lightllama mlx <model|mlx-repo> [prompt...]  (Apple Silicon + pip install mlx-lm)")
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
		return fmt.Errorf("mlx_lm.generate not found: install with `pip install mlx-lm` in an arm64 Python venv and put it on PATH or set LIGHTLLAMA_MLX_BIN=/path/to/mlx_lm.generate")
	}
	argv := mlxCommand(bin, repo, prompt, 256)
	fmt.Fprintf(os.Stderr, "lightllama mlx: delegating to MLX/Metal via %s (model %s; mlx-lm downloads the full MLX model on first use, no GGUF/CDN streaming)\n", bin, repo)
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	return cmd.Run()
}
