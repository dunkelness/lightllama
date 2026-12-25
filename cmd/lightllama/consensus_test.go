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
