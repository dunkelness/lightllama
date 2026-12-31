package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSpecTransitionStoreRoundtrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "draft.bin")
	var a, b specTransitionLearner
	a.attachStore(path, 100)
	for i := 0; i < 3; i++ {
		a.observe(1, 2, 3)
		a.observe(2, 3, 4)
	}
	a.flushStore()
	b.attachStore(path, 100)
	if got := b.draft([]int{1}, 2, 4); len(got) != 3 || got[1] != 3 || got[2] != 4 {
		t.Fatalf("draft %v", got)
	}
	info, err := os.Stat(path)
	if err != nil || info.Mode().Perm() != 0600 {
		t.Fatalf("private store: %v %v", info, err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if b.loadStore(raw, 101) || b.loadStore(raw[:len(raw)-1], 100) {
		t.Fatal("accepted incompatible store")
	}
	if got := b.draft([]int{1}, 2, 4); len(got) != 3 {
		t.Fatal("invalid load replaced learner")
	}
}

func TestEarlyCheapDraftConsensus(t *testing.T) {
	var l earlyDraftLearner
	a := earlyDraftSignature{token: 1, bands: [3]uint8{1, 2, 3}, valid: true}
	b := earlyDraftSignature{token: 2, bands: [3]uint8{4, 5, 6}, valid: true}
	for i := 0; i < 3; i++ {
		l.observe(a, 2)
		l.observe(b, 3)
	}
	if got := l.cheapDraft(1, 4); len(got) != 3 || got[1] != 2 || got[2] != 3 {
		t.Fatalf("draft %v", got)
	}
	l.observe(earlyDraftSignature{token: 1, bands: [3]uint8{10, 11, 12}, valid: true}, 9)
	if got := l.cheapDraft(1, 4); len(got) != 0 {
		t.Fatalf("conflicting draft %v", got)
	}
}
func TestEarlySplitExplicit(t *testing.T) {
	t.Setenv("LIGHTLLAMA_SPEC_EARLY_SPLIT", "")
	t.Setenv("LIGHTLLAMA_SPEC_EARLY_LAYER", "")
	t.Setenv("LIGHTLLAMA_SPEC_EARLY_HEAD", "")
	if earlySplitEnabled() {
		t.Fatal("default split enabled")
	}
	t.Setenv("LIGHTLLAMA_SPEC_EARLY_LAYER", "auto")
	if !earlySplitEnabled() {
		t.Fatal("explicit split disabled")
	}
	t.Setenv("LIGHTLLAMA_SPEC_EARLY_SPLIT", "0")
	if earlySplitEnabled() {
		t.Fatal("explicit disable ignored")
	}
}
