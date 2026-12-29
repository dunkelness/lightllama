package gpu

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"fmt"
	"strings"
)

// Embedded kernel sources. Metal MSL and CUDA C++ are compiled at
// runtime by the platform (Metal framework / NVRTC); Vulkan GLSL is
// compiled to SPIR-V at runtime via libshaderc. Embedding the source
// (not a prebuilt binary) keeps the default pure-Go build free of
// GPU artefacts while making the exact kernels auditable and
// hash-pinnable in tests and doctor output.

//go:embed shaders/metal/kernels.metal
var metalSource string

//go:embed shaders/cuda/kernels.cu
var cudaSource string

//go:embed shaders/vulkan/kernels.comp
var vulkanSource string

// Source returns the embedded kernel source for a stack.
func Source(kind Kind) (string, bool) {
	switch kind {
	case KindMetal:
		return metalSource, true
	case KindCUDA:
		return cudaSource, true
	case KindVulkan:
		return vulkanSource, true
	}
	return "", false
}

// SourceHash is a short content hash for diagnostics: it proves
// which kernel source a binary carries, not that it ran.
func SourceHash(kind Kind) string {
	src, ok := Source(kind)
	if !ok {
		return ""
	}
	sum := sha256.Sum256([]byte(src))
	return hex.EncodeToString(sum[:6])
}

// ValidateSources checks the invariants the host bindings rely on:
// the params layout token in every source, every entry point present
// (Metal/CUDA), and the Vulkan op dispatch. It is a source check,
// not a compile: real compilation happens on the target stack.
func ValidateSources() error {
	for _, kind := range []Kind{KindMetal, KindCUDA, KindVulkan} {
		src, _ := Source(kind)
		if !strings.Contains(src, LayoutToken) {
			return fmt.Errorf("gpu: %s source missing params layout token", kind)
		}
		if kind == KindVulkan {
			for _, want := range []string{"void main()", "p.op == 1u", "p.op == 2u",
				"p.op == 3u", "p.op == 4u", "layout(local_size_x = 256)"} {
				if !strings.Contains(src, want) {
					return fmt.Errorf("gpu: vulkan source missing %q", want)
				}
			}
			continue
		}
		for _, name := range KernelNamesFor(kind) {
			if !strings.Contains(src, name+"(") {
				return fmt.Errorf("gpu: %s source missing kernel %s", kind, name)
			}
		}
	}
	return nil
}

// SourcesSummary is the one-line doctor fragment, e.g.
// "kernels=embedded[metal@a1b2c3 cuda@... vulkan@...] compiled=[]".
func SourcesSummary() string {
	parts := make([]string, 0, 3)
	for _, kind := range []Kind{KindMetal, KindCUDA, KindVulkan} {
		parts = append(parts, fmt.Sprintf("%s@%s", kind, SourceHash(kind)))
	}
	compiled := CompiledKinds()
	names := make([]string, len(compiled))
	for i, k := range compiled {
		names[i] = string(k)
	}
	return fmt.Sprintf("kernels=embedded[%s] compiled=[%s]",
		strings.Join(parts, " "), strings.Join(names, ","))
}
