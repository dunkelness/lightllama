package main

import (
	"errors"
	"strings"
	"testing"
)

func fakeProbe(goos, goarch string, paths map[string]string, files map[string]bool, env map[string]string) gpuProbe {
	return gpuProbe{
		goos: goos, goarch: goarch,
		lookPath: func(name string) (string, error) {
			if p, ok := paths[name]; ok {
				return p, nil
			}
			return "", errors.New("not found")
		},
		stat: func(p string) error {
			if files[p] {
				return nil
			}
			return errors.New("no such file")
		},
		getenv: func(k string) string { return env[k] },
	}
}

func TestBackendDetectMetal(t *testing.T) {
	devs := detectGPUs(fakeProbe("darwin", "arm64", nil, nil, nil))
	if len(devs) != 2 || devs[0].Kind != "metal" || !devs[0].Detected || devs[1].Kind != "mlx" {
		t.Fatalf("darwin/arm64 devices=%+v", devs)
	}
	route, note, err := backendRoute("metal", devs)
	// Default build / no Mac: cpu with the exact reason. A darwin
	// CGO_ENABLED=1 -tags lightllama_metal build with a real device
	// arms opt-in dispatch: route=metal, note still says hardware
	// execution is unproven until gpu-selftest + the M1 gate.
	switch route {
	case "cpu":
		if err != nil || !(strings.Contains(note, "not compiled") || strings.Contains(note, "probe failed") || strings.Contains(note, "no resident")) {
			t.Fatalf("metal route=%q note=%q err=%v", route, note, err)
		}
	case "metal":
		if err != nil || !strings.Contains(note, "opt-in resident matvec dispatch armed") ||
			!strings.Contains(note, "unproven") {
			t.Fatalf("metal route=%q note=%q err=%v", route, note, err)
		}
	default:
		t.Fatalf("metal route=%q note=%q err=%v", route, note, err)
	}
	// auto never arms GPU dispatch, even where Metal is detected.
	if route, note, err := backendRoute("auto", devs); err != nil || route != "cpu" ||
		!strings.Contains(note, "auto keeps CPU") {
		t.Fatalf("auto route=%q note=%q err=%v", route, note, err)
	}
}

func TestBackendDetectCUDAVulkan(t *testing.T) {
	devs := detectGPUs(fakeProbe("linux", "amd64",
		map[string]string{"nvidia-smi": "/usr/bin/nvidia-smi"},
		map[string]bool{"/dev/dri/renderD128": true}, nil))
	got := map[string]bool{}
	for _, d := range devs {
		got[d.Kind] = d.Detected
	}
	if !got["cuda"] || !got["vulkan"] {
		t.Fatalf("linux devices=%+v", devs)
	}
	// Hidden CUDA devices must not be reported as usable.
	devs = detectGPUs(fakeProbe("linux", "amd64",
		map[string]string{"nvidia-smi": "/usr/bin/nvidia-smi"}, nil,
		map[string]string{"CUDA_VISIBLE_DEVICES": "-1"}))
	for _, d := range devs {
		if d.Kind == "cuda" && d.Detected {
			t.Fatalf("CUDA_VISIBLE_DEVICES=-1 still detected: %+v", d)
		}
	}
	// Windows Vulkan loader.
	devs = detectGPUs(fakeProbe("windows", "amd64", nil,
		map[string]bool{`C:\Windows\System32\vulkan-1.dll`: true},
		map[string]string{"SystemRoot": `C:\Windows`}))
	found := false
	for _, d := range devs {
		if d.Kind == "vulkan" && d.Detected {
			found = true
		}
	}
	if !found {
		t.Fatalf("windows vulkan not detected: %+v", devs)
	}
}

func TestBackendRouteFallbackHonest(t *testing.T) {
	none := detectGPUs(fakeProbe("linux", "amd64", nil, nil, nil))
	for _, req := range []string{"", "auto", "cpu", "cuda", "metal", "mlx", "vulkan"} {
		route, note, err := backendRoute(req, none)
		if err != nil || route != "cpu" || note == "" {
			t.Fatalf("req=%q route=%q note=%q err=%v", req, route, note, err)
		}
		if strings.Contains(note, "executing on GPU") {
			t.Fatalf("req=%q claims GPU execution: %q", req, note)
		}
	}
	if _, _, err := backendRoute("tpu", none); err == nil {
		t.Fatal("unknown backend accepted")
	}
}

func TestBackendInfoShape(t *testing.T) {
	info := backendInfo()
	for _, want := range []string{"simd=", "gpu=[", "kernels=embedded[metal@", "compiled=[", "route=", "dispatch=["} {
		if !strings.Contains(info, want) {
			t.Fatalf("backendInfo %q missing %q", info, want)
		}
	}
	t.Log(info)
}
