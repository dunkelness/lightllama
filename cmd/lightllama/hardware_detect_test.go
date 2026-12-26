package main

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

// hwFake is an injectable environment: env, files, dirs, stat
// presence, tool paths and canned tool output.
type hwFake struct {
	env     map[string]string
	files   map[string]string
	dirs    map[string][]string
	present map[string]bool
	tools   map[string]string // name -> path
	outputs map[string]string // "path args..." -> stdout
	runErr  map[string]bool
}

func newHWFake() *hwFake {
	return &hwFake{
		env: map[string]string{}, files: map[string]string{},
		dirs: map[string][]string{}, present: map[string]bool{},
		tools: map[string]string{}, outputs: map[string]string{},
		runErr: map[string]bool{},
	}
}

func (f *hwFake) probe(goos, goarch string) hwProbe {
	return hwProbe{
		goos: goos, goarch: goarch,
		numCPU:     func() int { return 8 },
		gomaxprocs: func() int { return 8 },
		workers:    func() int { return 8 },
		getenv:     func(k string) string { return f.env[k] },
		lookupEnv:  func(k string) (string, bool) { v, ok := f.env[k]; return v, ok },
		lookPath: func(name string) (string, error) {
			if path, ok := f.tools[name]; ok {
				return path, nil
			}
			return "", fmt.Errorf("%s not on PATH", name)
		},
		stat: func(path string) error {
			if f.present[path] {
				return nil
			}
			return fmt.Errorf("%s absent", path)
		},
		readFile: func(path string) ([]byte, error) {
			if body, ok := f.files[path]; ok {
				return []byte(body), nil
			}
			return nil, fmt.Errorf("%s unreadable", path)
		},
		readDir: func(path string) ([]string, error) {
			if names, ok := f.dirs[path]; ok {
				return names, nil
			}
			return nil, fmt.Errorf("%s unreadable", path)
		},
		run: func(name string, args ...string) (string, error) {
			key := strings.TrimSpace(name + " " + strings.Join(args, " "))
			if f.runErr[key] {
				return f.outputs[key], fmt.Errorf("%s failed", name)
			}
			if out, ok := f.outputs[key]; ok {
				return out, nil
			}
			return "", fmt.Errorf("no canned output for %q", key)
		},
		simdName: func() string { return "avx (8-wide f32 mul, f64 accumulate)" },
		resident: func(kind string) bool { return kind == hwBackendMetal },
	}
}

func hwGPUByKind(t *testing.T, r hwReport, kind string) hwGPUInfo {
	t.Helper()
	for _, g := range r.GPUs {
		if g.Kind == kind {
			return g
		}
	}
	t.Fatalf("report has no %s entry: %+v", kind, r.GPUs)
	return hwGPUInfo{}
}

func hwRejectedHas(r hwReport, substr string) bool {
	for _, s := range r.Choice.Rejected {
		if strings.Contains(s, substr) {
			return true
		}
	}
	return false
}

// Apple Silicon: Metal detected with unified memory, but detection
// alone never moves the choice off CPU.
func TestHWDetectMetalArm64Conservative(t *testing.T) {
	f := newHWFake()
	f.outputs["sysctl -n machdep.cpu.brand_string"] = "Apple M1\n"
	f.outputs["sysctl -n hw.physicalcpu"] = "8\n"
	p := f.probe("darwin", "arm64")
	p.simdName = func() string { return "neon (8-wide f32 mul, f64 accumulate)" }
	p.compiled = func() []string { return []string{"metal"} }
	p.hostRAM = func() (int64, int) { return 16 << 30, 4 }

	r := detectHardwareWith(p, nil)
	metal := hwGPUByKind(t, r, hwBackendMetal)
	if !metal.Detected || metal.Evidence != hwEvidencePresent || !metal.UnifiedMemory {
		t.Fatalf("metal = %+v, want detected/present/unified", metal)
	}
	if metal.Name != "Apple M1" || metal.VRAMBytes != 0 {
		t.Fatalf("metal name/vram = %q/%d, want Apple M1/0 (unified, not separate VRAM)", metal.Name, metal.VRAMBytes)
	}
	if !metal.Compiled || !metal.ResidentCapable || metal.KernelValidated {
		t.Fatalf("metal compiled/resident/validated = %v/%v/%v, want true/true/false",
			metal.Compiled, metal.ResidentCapable, metal.KernelValidated)
	}
	if r.CPU.Model != "Apple M1" || r.CPU.PhysicalCores != 8 || r.CPU.PerfCores != 4 ||
		r.CPU.RAMBytes != 16<<30 || r.CPU.SIMDWidthF32 != 8 {
		t.Fatalf("cpu = %+v", r.CPU)
	}
	if len(r.CPU.Features) != 1 || r.CPU.Features[0] != "neon" {
		t.Fatalf("features = %v, want [neon]", r.CPU.Features)
	}
	if r.Choice.Backend != hwBackendCPU || !r.Choice.Conservative || r.Choice.Measured {
		t.Fatalf("choice = %+v, want conservative cpu", r.Choice)
	}
	if !hwRejectedHas(r, "metal: no validated measurement") {
		t.Fatalf("rejected = %v, want metal unvalidated reason", r.Choice.Rejected)
	}
	if cuda := hwGPUByKind(t, r, hwBackendCUDA); cuda.Detected {
		t.Fatalf("cuda detected on darwin: %+v", cuda)
	}
}

// A validated, faster-than-CPU Metal measurement is the only thing
// that moves the choice; a slower one keeps CPU, by measurement.
func TestHWChoiceMeasuredMetal(t *testing.T) {
	f := newHWFake()
	f.outputs["sysctl -n machdep.cpu.brand_string"] = "Apple M1\n"
	p := f.probe("darwin", "arm64")
	p.compiled = func() []string { return []string{"metal"} }

	fast := detectHardwareWith(p, []hwMeasurement{
		{Backend: "cpu", TokensPerSec: 5, Samples: 3, Source: "bench"},
		{Backend: "metal", Validated: true, TokensPerSec: 12, Samples: 3, Source: "gpu-selftest metal"},
	})
	if fast.Choice.Backend != hwBackendMetal || !fast.Choice.Measured || fast.Choice.Conservative {
		t.Fatalf("fast choice = %+v, want measured metal", fast.Choice)
	}
	if !hwGPUByKind(t, fast, hwBackendMetal).KernelValidated {
		t.Fatal("metal KernelValidated false despite validated measurement")
	}

	slow := detectHardwareWith(p, []hwMeasurement{
		{Backend: "cpu", TokensPerSec: 5, Samples: 3},
		{Backend: "metal", Validated: true, TokensPerSec: 4, Samples: 3},
	})
	if slow.Choice.Backend != hwBackendCPU || !slow.Choice.Measured {
		t.Fatalf("slow choice = %+v, want measured cpu", slow.Choice)
	}
	if !hwRejectedHas(slow, "not faster than measured CPU") {
		t.Fatalf("slow rejected = %v", slow.Choice.Rejected)
	}

	// Unvalidated or empty measurements never choose GPU.
	for _, m := range []hwMeasurement{
		{Backend: "metal", Validated: false, TokensPerSec: 99, Samples: 3},
		{Backend: "metal", Validated: true, TokensPerSec: 0, Samples: 3},
		{Backend: "metal", Validated: true, TokensPerSec: 99, Samples: 0},
	} {
		r := detectHardwareWith(p, []hwMeasurement{m})
		if r.Choice.Backend != hwBackendCPU || !r.Choice.Conservative {
			t.Fatalf("measurement %+v chose %+v, want conservative cpu", m, r.Choice)
		}
		if hwGPUByKind(t, r, hwBackendMetal).KernelValidated {
			t.Fatalf("measurement %+v set KernelValidated", m)
		}
	}
}

const hwCPUInfoFixture = `processor	: 0
model name	: AMD Ryzen 7 5800X 8-Core Processor
physical id	: 0
core id		: 0
cpu cores	: 2
flags		: fpu sse2 ssse3 sse4_1 sse4_2 avx avx2 fma hypervisor

processor	: 1
model name	: AMD Ryzen 7 5800X 8-Core Processor
physical id	: 0
core id		: 1
cpu cores	: 2
flags		: fpu sse2 avx avx2 fma

processor	: 2
model name	: AMD Ryzen 7 5800X 8-Core Processor
physical id	: 1
core id		: 0
cpu cores	: 2
flags		: fpu sse2 avx avx2 fma

processor	: 3
model name	: AMD Ryzen 7 5800X 8-Core Processor
physical id	: 1
core id		: 1
cpu cores	: 2
flags		: fpu sse2 avx avx2 fma
`

// NVIDIA on Linux: nvidia-smi enumerates name/VRAM, cpuinfo gives
// model/physical cores/features, meminfo RAM. CUDA is compiled but
// has no resident path, so even a validated measurement cannot
// choose it yet.
func TestHWDetectCUDALinux(t *testing.T) {
	f := newHWFake()
	f.tools["nvidia-smi"] = "/usr/bin/nvidia-smi"
	f.outputs["/usr/bin/nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits"] =
		"NVIDIA GeForce RTX 4070, 12282\nNVIDIA GeForce RTX 3060, 12288\n"
	f.present["/dev/nvidia0"] = true
	f.files["/proc/cpuinfo"] = hwCPUInfoFixture
	f.files["/proc/meminfo"] = "MemTotal:       32768000 kB\nMemAvailable:   20000000 kB\n"
	p := f.probe("linux", "amd64")
	p.compiled = func() []string { return []string{"cuda", "vulkan"} }
	p.hostRAM = func() (int64, int) { return 32768000 << 10, 0 }

	r := detectHardwareWith(p, []hwMeasurement{
		{Backend: "cuda", Validated: true, TokensPerSec: 50, Samples: 5, Source: "gpu-selftest cuda"},
	})
	cuda := hwGPUByKind(t, r, hwBackendCUDA)
	if !cuda.Detected || cuda.Evidence != hwEvidenceToolVerified || cuda.Name != "NVIDIA GeForce RTX 4070" {
		t.Fatalf("cuda = %+v", cuda)
	}
	if cuda.VRAMBytes != 12288<<20 {
		t.Fatalf("cuda VRAM = %d, want largest device %d", cuda.VRAMBytes, int64(12288)<<20)
	}
	if !cuda.Compiled || cuda.ResidentCapable || !cuda.KernelValidated {
		t.Fatalf("cuda compiled/resident/validated = %v/%v/%v, want true/false/true",
			cuda.Compiled, cuda.ResidentCapable, cuda.KernelValidated)
	}
	if r.Choice.Backend != hwBackendCPU || !hwRejectedHas(r, "cuda: binding has no resident-buffer path") {
		t.Fatalf("choice = %+v, want cpu + resident rejection", r.Choice)
	}
	if r.CPU.Model != "AMD Ryzen 7 5800X 8-Core Processor" || r.CPU.PhysicalCores != 4 ||
		r.CPU.RAMBytes != 32768000<<10 || r.CPU.RAMAvailableBytes != 20000000<<10 {
		t.Fatalf("cpu = %+v", r.CPU)
	}
	for _, want := range []string{"sse2", "avx", "avx2", "fma"} {
		found := false
		for _, feat := range r.CPU.Features {
			found = found || feat == want
		}
		if !found {
			t.Fatalf("features %v missing %s", r.CPU.Features, want)
		}
	}
}

// CUDA_VISIBLE_DEVICES hiding (both "-1" and set-but-empty) beats a
// working nvidia-smi; env hints alone never detect.
func TestHWCUDAHiddenAndHints(t *testing.T) {
	for _, hidden := range []string{"-1", ""} {
		f := newHWFake()
		f.env["CUDA_VISIBLE_DEVICES"] = hidden
		f.tools["nvidia-smi"] = "/usr/bin/nvidia-smi"
		f.outputs["/usr/bin/nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits"] =
			"NVIDIA GeForce RTX 4070, 12282\n"
		r := detectHardwareWith(f.probe("linux", "amd64"), nil)
		cuda := hwGPUByKind(t, r, hwBackendCUDA)
		if cuda.Detected || !strings.Contains(cuda.Detail, "hidden by CUDA_VISIBLE_DEVICES") {
			t.Fatalf("CUDA_VISIBLE_DEVICES=%q cuda = %+v, want hidden/not detected", hidden, cuda)
		}
	}
	f := newHWFake()
	f.env["CUDA_PATH"] = "/usr/local/cuda"
	f.tools["nvidia-smi"] = "/usr/bin/nvidia-smi"
	f.runErr["/usr/bin/nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits"] = true
	r := detectHardwareWith(f.probe("linux", "amd64"), nil)
	cuda := hwGPUByKind(t, r, hwBackendCUDA)
	if cuda.Detected || cuda.Evidence != hwEvidenceHint {
		t.Fatalf("hint-only cuda = %+v, want not detected/hint", cuda)
	}
}

// AMD on Linux: rocminfo GPU agent (CPU agent skipped), /dev/kfd,
// sysfs VRAM, vulkaninfo AMD device. ROCm has no compiled binding,
// so a validated ROCm measurement is still rejected; Vulkan is
// detected but non-resident.
func TestHWDetectROCmAndVulkanAMD(t *testing.T) {
	f := newHWFake()
	f.tools["rocminfo"] = "/opt/rocm/bin/rocminfo"
	f.outputs["/opt/rocm/bin/rocminfo"] = `==========
HSA Agents
==========
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 5800X 8-Core Processor
  Marketing Name:          AMD Ryzen 7 5800X 8-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1030
  Marketing Name:          AMD Radeon RX 6800
  Device Type:             GPU
`
	f.tools["vulkaninfo"] = "/usr/bin/vulkaninfo"
	f.outputs["/usr/bin/vulkaninfo --summary"] = `Devices:
========
GPU0:
	apiVersion         = 1.3.0
	vendorID           = 0x1002
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = AMD Radeon RX 6800
GPU1:
	vendorID           = 0x10005
	deviceType         = PHYSICAL_DEVICE_TYPE_CPU
	deviceName         = llvmpipe (LLVM 17.0.6, 256 bits)
`
	f.present["/dev/kfd"] = true
	f.present["/dev/dri/renderD128"] = true
	f.dirs["/sys/class/drm"] = []string{"card0", "card0-HDMI-A-1", "renderD128"}
	f.files["/sys/class/drm/card0/device/vendor"] = "0x1002\n"
	f.files["/sys/class/drm/card0/device/mem_info_vram_total"] = "17163091968\n"
	p := f.probe("linux", "amd64")
	p.compiled = func() []string { return []string{"vulkan"} }

	r := detectHardwareWith(p, []hwMeasurement{
		{Backend: "rocm", Validated: true, TokensPerSec: 80, Samples: 5},
		{Backend: "vulkan", Validated: true, TokensPerSec: 60, Samples: 5},
	})
	rocm := hwGPUByKind(t, r, hwBackendROCm)
	if !rocm.Detected || rocm.Evidence != hwEvidenceToolVerified || rocm.Name != "AMD Radeon RX 6800" ||
		rocm.VRAMBytes != 17163091968 || rocm.Compiled {
		t.Fatalf("rocm = %+v", rocm)
	}
	vk := hwGPUByKind(t, r, hwBackendVulkan)
	if !vk.Detected || vk.Evidence != hwEvidenceToolVerified || vk.Vendor != "AMD" ||
		vk.Name != "AMD Radeon RX 6800" || !vk.Compiled || vk.ResidentCapable {
		t.Fatalf("vulkan = %+v", vk)
	}
	if r.Choice.Backend != hwBackendCPU ||
		!hwRejectedHas(r, "rocm: no kernel binding compiled") ||
		!hwRejectedHas(r, "vulkan: binding has no resident-buffer path") {
		t.Fatalf("choice = %+v", r.Choice)
	}
}

// Sysfs-only AMD (no rocminfo) is present-grade with the runtime
// caveat; a Vulkan loader alone is only a hint.
func TestHWAMDsysfsAndLoaderHint(t *testing.T) {
	f := newHWFake()
	f.dirs["/sys/class/drm"] = []string{"card1"}
	f.files["/sys/class/drm/card1/device/vendor"] = "0x1002\n"
	f.files["/sys/class/drm/card1/device/mem_info_vram_total"] = "8589934592\n"
	r := detectHardwareWith(f.probe("linux", "amd64"), nil)
	rocm := hwGPUByKind(t, r, hwBackendROCm)
	if !rocm.Detected || rocm.Evidence != hwEvidencePresent || rocm.VRAMBytes != 8589934592 ||
		!strings.Contains(rocm.Detail, "ROCm runtime unproven") {
		t.Fatalf("sysfs rocm = %+v", rocm)
	}

	f2 := newHWFake()
	f2.present["/usr/lib/x86_64-linux-gnu/libvulkan.so.1"] = true
	r2 := detectHardwareWith(f2.probe("linux", "amd64"), nil)
	vk := hwGPUByKind(t, r2, hwBackendVulkan)
	if vk.Detected || vk.Evidence != hwEvidenceHint {
		t.Fatalf("loader-only vulkan = %+v, want not detected/hint", vk)
	}
	if r2.Choice.Backend != hwBackendCPU || !r2.Choice.Conservative {
		t.Fatalf("choice = %+v", r2.Choice)
	}
}

// Windows: CUDA via nvidia-smi, RAM honestly unknown, CPU model
// from env, scalar/SSE2 width from the SIMD name.
func TestHWDetectWindows(t *testing.T) {
	f := newHWFake()
	f.env["PROCESSOR_IDENTIFIER"] = "Intel64 Family 6 Model 154"
	f.env["SystemRoot"] = `C:\Windows`
	f.present[`C:\Windows\System32\vulkan-1.dll`] = true
	f.tools["nvidia-smi"] = `C:\Windows\System32\nvidia-smi.exe`
	f.outputs[`C:\Windows\System32\nvidia-smi.exe --query-gpu=name,memory.total --format=csv,noheader,nounits`] =
		"NVIDIA GeForce RTX 4060 Laptop GPU, 8188\n"
	p := f.probe("windows", "amd64")
	p.simdName = func() string { return "sse2 (4-wide f32 mul, f64 accumulate)" }

	r := detectHardwareWith(p, nil)
	if cuda := hwGPUByKind(t, r, hwBackendCUDA); !cuda.Detected || cuda.VRAMBytes != 8188<<20 {
		t.Fatalf("cuda = %+v", cuda)
	}
	if vk := hwGPUByKind(t, r, hwBackendVulkan); vk.Detected || vk.Evidence != hwEvidenceHint {
		t.Fatalf("vulkan = %+v, want loader hint only", vk)
	}
	if r.CPU.RAMBytes != 0 || !strings.Contains(r.CPU.RAMSource, "unknown") ||
		r.CPU.Model != "Intel64 Family 6 Model 154" || r.CPU.SIMDWidthF32 != 4 {
		t.Fatalf("cpu = %+v", r.CPU)
	}
}

// Parsers in isolation, including arm64 cpuinfo features.
func TestHWParsers(t *testing.T) {
	if gpus := parseHWNvidiaSMI("GPU 0: NVIDIA A100-SXM4-40GB (UUID: GPU-abc)\n"); len(gpus) != 1 ||
		gpus[0].Name != "NVIDIA A100-SXM4-40GB" {
		t.Fatalf("smi -L parse = %+v", gpus)
	}
	if gpus := parseHWNvidiaSMI("No devices were found\n"); len(gpus) != 0 {
		t.Fatalf("smi empty parse = %+v", gpus)
	}
	model, physical, feats, logical := parseHWCPUInfo(
		"processor\t: 0\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics asimddp sve\n\n" +
			"processor\t: 1\nFeatures\t: fp asimd asimddp sve\n")
	if logical != 2 || physical != 0 || model != "" {
		t.Fatalf("arm cpuinfo model/physical/logical = %q/%d/%d", model, physical, logical)
	}
	if strings.Join(feats, ",") != "neon,dotprod,sve" {
		t.Fatalf("arm features = %v", feats)
	}
	if total, avail := parseHWMeminfo("MemTotal: 1024 kB\nMemAvailable: 512 kB\n"); total != 1024<<10 || avail != 512<<10 {
		t.Fatalf("meminfo = %d/%d", total, avail)
	}
	// x86 cpuinfo puts a numeric "model" before "model name".
	if m, _, _, _ := parseHWCPUInfo("model\t\t: 17\nmodel name\t: AMD EPYC 9D25 126-Core Processor\n"); m != "AMD EPYC 9D25 126-Core Processor" {
		t.Fatalf("x86 model parse = %q", m)
	}
	if !hwIsDRMCardName("card0") || hwIsDRMCardName("card0-DP-1") || hwIsDRMCardName("renderD128") {
		t.Fatal("DRM card name matching wrong")
	}
}

// Real probe smoke: shape is stable, JSON-encodable, and with no
// measurements the choice is conservative CPU on any machine.
func TestHWDetectRealProbeSmoke(t *testing.T) {
	r := detectHardware()
	if len(r.GPUs) != 4 || r.CPU.LogicalCores <= 0 || r.CPU.SIMD == "" || r.CPU.Workers <= 0 {
		t.Fatalf("real report = %+v", r)
	}
	if r.Choice.Backend != hwBackendCPU || !r.Choice.Conservative {
		t.Fatalf("real choice without measurements = %+v, want conservative cpu", r.Choice)
	}
	for _, g := range r.GPUs {
		if g.KernelValidated {
			t.Fatalf("%s KernelValidated without measurements", g.Kind)
		}
	}
	blob, err := json.Marshal(r)
	if err != nil || !strings.Contains(string(blob), `"choice"`) {
		t.Fatalf("json marshal err=%v blob=%s", err, blob)
	}
	if s := r.String(); !strings.Contains(s, "choice=cpu") {
		t.Fatalf("String() = %q", s)
	}
	t.Log(r.String())
}
