package main

import (
	"encoding/json"
	"strings"
	"testing"
)

// The serve layer must accept family-native tool syntax, not only
// Qwen <tool_call> blocks (toolcall package integration).
func TestServeToolcallFamilyFormats(t *testing.T) {
	tools := []serveTool{{Name: "search", Description: "s",
		Parameters: json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":false}`)}}
	cases := []struct {
		name  string
		model Model
		in    string
	}{
		{"mistral", Model{Name: "mistral:7b"}, `[TOOL_CALLS] [{"name":"search","arguments":{"query":"x"}}]`},
		{"deepseek-dsml", Model{Name: "deepseek-v4.1:flash", Architecture: "deepseek41"},
			"<｜DSML｜function_calls><｜DSML｜invoke name=\"search\"><｜DSML｜parameter name=\"query\" string=\"true\">x</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"},
		{"llama-python-tag", Model{Name: "llama3.1:8b"}, `<|python_tag|>[search(query="x")]`},
		{"qwen-repair", Model{Name: "qwen2.5:0.5b"}, "<tool_call>{\"name\":\"search\",\"arguments\":{\"query\":\"x\",}}</tool_call>"},
	}
	for _, c := range cases {
		calls, _, attempted, err := parseToolCallsFor(c.model, c.in, tools, "auto", true)
		if err != nil || !attempted || len(calls) != 1 || calls[0].Name != "search" {
			t.Errorf("%s: calls=%v attempted=%v err=%v", c.name, calls, attempted, err)
		}
	}
	// Unknown tool: error (repairable), never auto-corrected.
	if _, _, _, err := parseToolCallsFor(Model{Name: "qwen2.5:0.5b"},
		`<tool_call>{"name":"serach","arguments":{"query":"x"}}</tool_call>`, tools, "auto", true); err == nil {
		t.Error("unknown tool must error")
	}
	// Prose mentioning a call stays prose under tool_choice=auto.
	if calls, rest, attempted, err := parseToolCallsFor(Model{Name: "qwen2.5:0.5b"},
		`You could call search(query="x") yourself.`, tools, "auto", true); err != nil || attempted || len(calls) != 0 || rest == "" {
		t.Errorf("prose: calls=%v rest=%q attempted=%v err=%v", calls, rest, attempted, err)
	}
	// Instruction teaches the family syntax.
	if ins := toolInstructionFor(Model{Name: "mistral:7b"}, tools, "auto", true); !strings.Contains(ins, "[TOOL_CALLS]") {
		t.Errorf("mistral instruction lacks [TOOL_CALLS]: %s", ins)
	}
}
