package main

import "testing"

func TestApplyAttnGate(t *testing.T) {
	attn := []float32{2, 4, -6}
	if err := applyAttnGate(attn, []float32{0, 100, -100}); err != nil {
		t.Fatal(err)
	}
	if attn[0] != 1 || attn[1] != 4 || attn[2] > 1e-30 || attn[2] < -1e-30 {
		t.Fatalf("attn=%v", attn)
	}
	if err := applyAttnGate(attn, []float32{0}); err == nil {
		t.Fatal("length mismatch must error")
	}
}
