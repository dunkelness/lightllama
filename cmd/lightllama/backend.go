package main

// Compute-backend detection and routing (agent 4/6 closure).
//
// Honest state: the native engine executes on CPU SIMD (AVX/SSE2/
// NEON, dot_simd.go) by default. Native Metal/CUDA/Vulkan kernel
// sources and host bindings exist in internal/gpu (embedded
// MSL/CUDA/GLSL, CPU reference oracle, build-tagged cgo bindings),
// and the engine now dispatches single-vector quantized matvec to
// resident GPU buffers — but only on an explicit
// LIGHTLLAMA_BACKEND=metal|cuda|vulkan request, only when the
// binding is compiled in, detected, probe-available and
// resident-capable (Metal today), with counted CPU fallback for
// everything else (gpu_dispatch.go). No GPU execution has been
// proven on hardware yet, so auto stays CPU and this file must
// never imply GPU execution beyond that opt-in route: route=metal
// means "opt-in dispatch armed", and `lightllama gpu-selftest
// metal` + docs/metal-m1.md are the gate that proves execution.
// The llama.cpp fallback and the MLX adaptor remain separate routes.
//
// An unknown LIGHTLLAMA_BACKEND value is an error at resolve time,
// not a silent guess.

import (
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"

	"github.com/dunkelness/lightllama/internal/gpu"
)

// gpuDevice is one detected (or ruled-out) GPU stack.
type gpuDevice struct {
	Kind     string // "metal" | "cuda" | "vulkan"
	Detected bool
	Detail   string // how it was detected / why not
}

// gpuProbe abstracts the environment so detection is unit-testable
// without a GPU, a Mac, or a Windows box.
type gpuProbe struct {
	goos, goarch string
	lookPath     func(string) (string, error)
	stat         func(string) error
	getenv       func(string) string
}

func realGPUProbe() gpuProbe {
	return gpuProbe{
		goos: runtime.GOOS, goarch: runtime.GOARCH,
		lookPath: exec.LookPath,
		stat: func(p string) error {
			_, err := os.Stat(p)
			return err
		},
		getenv: os.Getenv,
	}
}

// detectGPUs reports every GPU stack this platform could offer.
// "Not detected" means the cheap, reliable signals are absent; it
// is not proof no GPU exists (e.g. a Vulkan ICD without vulkaninfo).
func detectGPUs(p gpuProbe) []gpuDevice {
	var out []gpuDevice
	// Metal: present on every Mac that runs a supported macOS
	// (all Apple Silicon; Intel Macs from 2012). No cgo/sysctl
	// probe is available in a pure-Go binary, and none is needed:
	// GOOS=darwin is the signal.
	if p.goos == "darwin" {
		detail := "darwin/" + p.goarch + " (Metal is part of macOS)"
		if p.goarch == "arm64" {
			detail = "Apple Silicon darwin/arm64 (Metal GPU, unified memory)"
		}
		out = append(out, gpuDevice{"metal", true, detail})
		out = append(out, detectMLX(p))
	}
	// CUDA: nvidia-smi on PATH is the portable signal (Linux and
	// Windows); /dev/nvidia0 covers Linux installs without the
	// tools package. CUDA_VISIBLE_DEVICES="" or "-1" hides devices
	// from CUDA apps even when present.
	if p.goos != "darwin" {
		dev := gpuDevice{Kind: "cuda"}
		switch vis := strings.TrimSpace(p.getenv("CUDA_VISIBLE_DEVICES")); {
		case vis == "-1":
			dev.Detail = "hidden by CUDA_VISIBLE_DEVICES=-1"
		default:
			if path, err := p.lookPath("nvidia-smi"); err == nil {
				dev.Detected, dev.Detail = true, "nvidia-smi at "+path
			} else if p.goos == "linux" && p.stat("/dev/nvidia0") == nil {
				dev.Detected, dev.Detail = true, "/dev/nvidia0 present"
			} else {
				dev.Detail = "no nvidia-smi on PATH, no /dev/nvidia0"
			}
		}
		out = append(out, dev)
		// Vulkan: render node (Linux), vulkaninfo (any OS), or the
		// Windows loader DLL. ICD manifests alone are not checked:
		// they can exist with no usable device.
		vk := gpuDevice{Kind: "vulkan"}
		switch {
		case p.goos == "linux" && p.stat("/dev/dri/renderD128") == nil:
			vk.Detected, vk.Detail = true, "/dev/dri/renderD128 present"
		case p.goos == "linux" && (p.stat("/usr/lib/x86_64-linux-gnu/libvulkan.so.1") == nil ||
			p.stat("/usr/lib/aarch64-linux-gnu/libvulkan.so.1") == nil ||
			p.stat("/usr/lib/libvulkan.so.1") == nil ||
			p.stat("/usr/lib64/libvulkan.so.1") == nil):
			// Loader present is not proof of a device (this VM has
			// the loader and no ICD); the internal/gpu probe is the
			// authority on usability.
			vk.Detected, vk.Detail = true, "libvulkan.so.1 loader present (device unproven)"
		default:
			if path, err := p.lookPath("vulkaninfo"); err == nil {
				vk.Detected, vk.Detail = true, "vulkaninfo at "+path
			} else if p.goos == "windows" && p.getenv("SystemRoot") != "" &&
				p.stat(p.getenv("SystemRoot")+`\System32\vulkan-1.dll`) == nil {
				vk.Detected, vk.Detail = true, "vulkan-1.dll loader present"
			} else {
				vk.Detail = "no render node, vulkaninfo or Vulkan loader found"
			}
		}
		out = append(out, vk)
	}
	return out
}

// backendRoute resolves LIGHTLLAMA_BACKEND against detected devices.
// Route is "cpu" except for an explicit metal|cuda|vulkan request
// whose binding is compiled, detected, probe-available and
// resident-capable: then route is that kind and the note states the
// opt-in dispatch scope (supported matvec only, counted CPU
// fallback, hardware execution unproven until gpu-selftest + the M1
// gate). auto always routes CPU for now.
func backendRoute(requested string, devices []gpuDevice) (route, note string, err error) {
	req := strings.ToLower(strings.TrimSpace(requested))
	switch req {
	case "", "auto", "cpu":
		// fall through
	case "metal", "mlx", "cuda", "vulkan":
		// handled below
	default:
		return "", "", fmt.Errorf("LIGHTLLAMA_BACKEND=%q, want auto, cpu, metal, mlx, cuda or vulkan", requested)
	}
	detected := map[string]gpuDevice{}
	for _, d := range devices {
		if d.Detected {
			detected[d.Kind] = d
		}
	}
	if req == "mlx" {
		if d, ok := detected["mlx"]; ok {
			return "mlx", fmt.Sprintf("mlx requested and detected (%s); Metal generation via external mlx-lm adaptor (lightllama mlx <model>), native GGUF engine still CPU SIMD", d.Detail), nil
		}
		return "cpu", "mlx requested but not available (needs Apple Silicon + pip install mlx-lm); executing on CPU SIMD", nil
	}
	if req == "metal" || req == "cuda" || req == "vulkan" {
		d, ok := detected[req]
		if !ok {
			return "cpu", fmt.Sprintf("%s requested but not detected on this machine; executing on CPU SIMD", req), nil
		}
		det := map[gpu.Kind]bool{gpu.Kind(req): true}
		b, note, err := gpu.Select(req, det)
		if err != nil {
			return "cpu", err.Error() + "; executing on CPU SIMD", nil
		}
		if b.Kind() == gpu.KindCPU {
			return "cpu", fmt.Sprintf("%s requested and detected (%s) but %s", req, d.Detail, note), nil
		}
		defer b.Close()
		if !gpu.SupportsResident(b) {
			return "cpu", fmt.Sprintf("%s requested, detected (%s) and probe-available, but the %s binding has no resident-buffer path yet; executing on CPU SIMD (no per-launch re-upload dispatch)", req, d.Detail, req), nil
		}
		return req, fmt.Sprintf("%s requested and detected (%s); opt-in resident matvec dispatch armed for F32/Q8_0/Q4_K/Q6_K at/above LIGHTLLAMA_GPU_MIN_ELEMS (unsupported types, small shapes and prefill matmat fall back to CPU SIMD, counted in dispatch stats); hardware execution unproven until `lightllama gpu-selftest %s` and docs/metal-m1.md gate pass", req, d.Detail, req), nil
	}
	if len(detected) == 0 {
		return "cpu", "no GPU stack detected; executing on CPU SIMD", nil
	}
	if req == "" || req == "auto" {
		choice := autoBackendChoice()
		if choice.Backend != "cpu" && choice.Measured {
			if _, ok := detected[choice.Backend]; ok {
				return choice.Backend, "auto measured choice: " + choice.Reason, nil
			}
		}
	}
	kinds := make([]string, 0, len(detected))
	for _, kind := range []string{"metal", "mlx", "cuda", "vulkan"} {
		if _, ok := detected[kind]; ok {
			kinds = append(kinds, kind)
		}
	}
	return "cpu", fmt.Sprintf("GPU detected (%s); auto keeps CPU SIMD until gpu-selftest records a validated faster measurement (then auto selects it; explicit LIGHTLLAMA_BACKEND=metal|cuda|vulkan also opts in)",
		strings.Join(kinds, "+")), nil
}

// backendInfo is the one-line doctor/diagnostic summary: SIMD path,
// GPU detection, requested backend and the actual execution route.
func backendInfo() string {
	devices := detectGPUs(realGPUProbe())
	parts := make([]string, 0, len(devices))
	for _, d := range devices {
		state := "not detected"
		if d.Detected {
			state = "detected"
		}
		parts = append(parts, fmt.Sprintf("%s=%s (%s)", d.Kind, state, d.Detail))
	}
	route, note, err := backendRoute(os.Getenv("LIGHTLLAMA_BACKEND"), devices)
	if err != nil {
		route, note = "cpu", err.Error()+"; executing on CPU SIMD"
	}
	return fmt.Sprintf("simd=%s%s hardware=[%s] gpu=[%s] %s route=%s dispatch=[%s] %s note=%s",
		simdName(), simdEnvNote(), measuredHardwareReport().String(), strings.Join(parts, "; "),
		gpu.SourcesSummary(), route, gpuDispatchStatus(), adaptiveRAMCacheStatus(), note)
}

// gpuInfo keeps its historical name for doctor/self-test callers;
// it now reports real detection instead of assuming a backend.
func gpuInfo() string { return backendInfo() }
