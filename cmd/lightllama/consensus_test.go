package main

import (
	"strings"
	"testing"
)

func TestFallbackEligibleGenericAndBudget(t *testing.T) {
	t.Setenv("LIGHTLLAMA_FALLBACK_MAX_GB", "8")
	if !fallbackEligible(Model{Name: "x", SizeGB: 2}) {
		t.Fatal("generic 2GB not eligible")
	}
	if fallbackEligible(Model{Name: "x", SizeGB: 21}) {
		t.Fatal("21GB eligible over budget")
	}
	if err := fallbackUnavailableError(Model{Name: "x", SizeGB: 21}); !strings.Contains(err.Error(), "LIGHTLLAMA_FALLBACK_MAX_GB") {
		t.Fatal(err)
	}
	t.Setenv("LIGHTLLAMA_FALLBACK", "none")
	if fallbackEligible(Model{Name: "x", Runnable: true, SizeGB: 1}) {
		t.Fatal("fallback none ignored")
	}
}
func TestMoEAliasCapabilities(t *testing.T) {
	m, _ := resolve("qwen4:35b-a3b")
	caps := strings.Join(modelCapabilities(m), ",")
	for _, w := range []string{"completion", "chat", "tools", "run", "serve", "moe"} {
		if !strings.Contains(caps, w) {
			t.Fatalf("%s missing %s", caps, w)
		}
	}
}
func TestSearchFitExcludesSidecars(t *testing.T) {
	models := []hfSearchModel{{ID: "acme/tiny-GGUF", Downloads: 1}}
	models[0].Siblings = append(models[0].Siblings, struct {
		Filename string `json:"rfilename"`
		Size     int64  `json:"size"`
		LFS      struct {
			Size int64 `json:"size"`
		} `json:"lfs"`
	}{Filename: "mmproj.gguf"})
	out := formatHFSearchFit(models, 5, false, hardwareProfile{})
	if strings.Contains(out, "lightllama pull acme/tiny-GGUF:mmproj") {
		t.Fatal(out)
	}
}

func TestFallbackAnySizeRoute(t *testing.T) {
	huge := Model{Name: "acme/huge:Q4.gguf", SizeGB: 233}
	t.Setenv("LIGHTLLAMA_FALLBACK_MAX_GB", "8")
	if fallbackEligible(huge) {
		t.Fatal("233GB auto-eligible over 8GB budget")
	}
	err := fallbackUnavailableError(huge).Error()
	for _, w := range []string{"LIGHTLLAMA_FALLBACK_MAX_GB=233", "unlimited", "resumable", "mmap", "prewarm"} {
		if !strings.Contains(err, w) {
			t.Fatalf("error missing %q: %s", w, err)
		}
	}
	// Any size runs once explicitly authorized.
	t.Setenv("LIGHTLLAMA_FALLBACK_MAX_GB", "unlimited")
	if !fallbackEligible(huge) || fallbackBudgetLabel() != "unlimited" {
		t.Fatal("unlimited budget not honoured")
	}
	t.Setenv("LIGHTLLAMA_FALLBACK_MAX_GB", "300")
	if !fallbackEligible(huge) {
		t.Fatal("300GB budget should cover 233GB")
	}
	// 0 = never auto-download, even runnable aliases.
	t.Setenv("LIGHTLLAMA_FALLBACK_MAX_GB", "0")
	if fallbackEligible(Model{Name: "x", Runnable: true, SizeGB: 1}) {
		t.Fatal("budget 0 still auto-downloads")
	}
	// Budget now binds runnable models too (no size bypass).
	t.Setenv("LIGHTLLAMA_FALLBACK_MAX_GB", "8")
	if fallbackEligible(Model{Name: "x", Runnable: true, SizeGB: 21}) {
		t.Fatal("runnable 21GB bypasses budget")
	}
	// Disk/RAM warnings are part of the route, not fine print.
	route := fallbackRoute(huge, hardwareProfile{RAMBytes: 16_000_000_000, DiskFree: 50_000_000_000})
	for _, w := range []string{"WARNING", "larger than RAM", "LIGHTLLAMA_FALLBACK_MAX_GB=233"} {
		if !strings.Contains(route, w) {
			t.Fatalf("route missing %q: %s", w, route)
		}
	}
	// Disabled fallback says so instead of blaming the budget.
	t.Setenv("LIGHTLLAMA_FALLBACK", "none")
	if e := fallbackUnavailableError(huge).Error(); !strings.Contains(e, "LIGHTLLAMA_FALLBACK=none") {
		t.Fatal(e)
	}
}
