package main

import (
	"fmt"
	"sort"
	"strings"
)

// Generic GGUF capability detection: one place that classifies any
// dense/MoE/mixed model before dispatch, so CLI, chat and serve share
// the same honest answer about what can run natively and why not.
type genericCapabilities struct {
	Architecture  string   `json:"architecture"`
	Engine        string   `json:"engine"` // generic|qwen4exp|deepseek41|encoder
	Kind          string   `json:"kind"`   // dense|moe|mixed
	Layers        int      `json:"layers"`
	ExpertLayers  int      `json:"expert_layers"`
	ExpertTensors int      `json:"expert_tensors"`
	QuantTypes    []uint32 `json:"quant_types"`
	Tokenizer     bool     `json:"tokenizer"`
	ChatTemplate  bool     `json:"chat_template"`
	Unsupported   []string `json:"unsupported,omitempty"`
}

func detectModelCapabilities(info *GGUFInfo) genericCapabilities {
	c := genericCapabilities{Architecture: info.Metadata["general.architecture"], Engine: "generic", Kind: "dense",
		ExpertTensors: info.ExpertTensors, Tokenizer: len(info.TokenizerTokens) > 0,
		ChatTemplate: info.Metadata["tokenizer.chat_template"] != ""}
	if c.Architecture == "deepseek41" {
		c.Engine = "deepseek41"
	} else if isQwen4Exp(info) {
		c.Engine = "qwen4exp"
	} else if isEncoderArch(info) {
		c.Engine = "encoder"
	}
	layers, expertLayers, types := map[int]bool{}, map[int]bool{}, map[uint32]bool{}
	for _, t := range info.Tensors {
		types[t.Type] = true
		var layer int
		if _, err := fmt.Sscanf(t.Name, "blk.%d.", &layer); err == nil {
			layers[layer] = true
			if strings.Contains(t.Name, "_exps") || expertPerTensor(t.Name) {
				expertLayers[layer] = true
			}
		}
		for _, bad := range []string{"attn_q_a", "ssm_", "attn_qkv", "attn_sinks"} {
			// Fused QKV is executed by the encoder forward; it is
			// only unsupported on the causal generic engine.
			if bad == "attn_qkv" && c.Engine == "encoder" {
				continue
			}
			if strings.Contains(t.Name, bad) && c.Engine == "generic" {
				c.Unsupported = append(c.Unsupported, t.Name)
			}
		}
	}
	c.Layers, c.ExpertLayers = len(layers), len(expertLayers)
	if c.ExpertLayers > 0 && c.ExpertLayers < c.Layers {
		c.Kind = "mixed"
	} else if c.ExpertLayers > 0 {
		c.Kind = "moe"
	}
	for t := range types {
		c.QuantTypes = append(c.QuantTypes, t)
	}
	sort.Slice(c.QuantTypes, func(i, j int) bool { return c.QuantTypes[i] < c.QuantTypes[j] })
	sort.Strings(c.Unsupported)
	return c
}

func (c genericCapabilities) unsupportedError() error {
	if len(c.Unsupported) == 0 {
		return nil
	}
	return fmt.Errorf("unsupported GGUF architecture %q: tensor %s needs a native layer implementation; extension route: add its forward in architecture.go (or a trunk file like qwen4exp.go) and golden tests, no approximate fallback is used", c.Architecture, c.Unsupported[0])
}

func expertPerTensor(n string) bool {
	parts := strings.Split(n, ".")
	return len(parts) > 3 && parts[2] == "ffn_gate" && len(parts[3]) > 0 && parts[3][0] >= '0' && parts[3][0] <= '9'
}
