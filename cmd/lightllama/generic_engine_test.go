package main

import "testing"

func TestDetectCapabilitiesDenseMoEMixedUnsupported(t *testing.T) {
	mk := func(names ...string) *GGUFInfo {
		info := &GGUFInfo{Metadata: map[string]string{"general.architecture": "unknown"}}
		for _, n := range names {
			info.Tensors = append(info.Tensors, TensorInfo{Name: n, Type: 12})
		}
		return info
	}
	if c := detectModelCapabilities(mk("blk.0.attn_q.weight", "blk.1.ffn_gate.weight")); c.Kind != "dense" || c.Engine != "generic" {
		t.Fatalf("dense %+v", c)
	}
	if c := detectModelCapabilities(mk("blk.0.ffn_gate_exps.weight")); c.Kind != "moe" {
		t.Fatalf("moe %+v", c)
	}
	if c := detectModelCapabilities(mk("blk.0.ffn_gate.weight", "blk.1.ffn_gate_exps.weight")); c.Kind != "mixed" {
		t.Fatalf("mixed %+v", c)
	}
	c := detectModelCapabilities(mk("blk.0.attn_q_a.weight"))
	if c.unsupportedError() == nil {
		t.Fatal("MLA generic must error with extension route")
	}
}
