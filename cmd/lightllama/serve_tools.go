package main

// Tool calling + structured output for serve, on top of plain native
// text generation. No architecture here has a native tool-call head:
// the model is instructed (system prompt) in its family's native
// tool syntax (Qwen/Hermes, Llama python_tag, Mistral [TOOL_CALLS],
// DeepSeek DSML, GLM, Granite, Gemma, invoke-style; see the toolcall
// package) and the reply is parsed and validated against the declared
// tools / JSON schema before anything reaches the client. When tools or a format are in play the reply is
// buffered whole (a half-streamed tool call is worse than none for an
// agent) and one repair round-trip is attempted on invalid output.

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/dunkelness/lightllama/cmd/lightllama/toolcall"
)

type serveTool struct {
	Name        string
	Description string
	Parameters  json.RawMessage // JSON schema object; nil = any object
}

type serveToolCall struct {
	ID        string
	Name      string
	Arguments json.RawMessage // always a JSON object
}

type serveFormat struct {
	Kind   string // "json" | "schema"
	Name   string
	Schema json.RawMessage
	Strict bool
}

func serveID(prefix string) string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return prefix + "lightllama"
	}
	return prefix + hex.EncodeToString(b[:])
}

// toolFamily detects the model's native tool syntax from arch/name
// (chat template is not available at this layer; the parser itself
// auto-detects every supported format from content, so the family
// only steers the instruction and the repair prompt).
func toolFamily(m Model) toolcall.Family {
	return toolcall.DetectFamily("", m.Architecture, m.Name+" "+m.Repo+" "+m.File)
}

func toToolcallTools(tools []serveTool) []toolcall.Tool {
	out := make([]toolcall.Tool, len(tools))
	for i, t := range tools {
		out[i] = toolcall.Tool{Name: t.Name, Description: t.Description, Parameters: t.Parameters}
	}
	return out
}

// toolInstruction is appended to the system prompt when tools are
// active, teaching the family-native syntax instead of forcing Qwen
// <tool_call> blocks on every model.
func toolInstructionFor(m Model, tools []serveTool, choice string, parallel bool) string {
	return toolcall.Instruction(toolFamily(m), toToolcallTools(tools), choice, parallel)
}

func toolInstruction(tools []serveTool, choice string, parallel bool) string {
	return toolcall.Instruction(toolcall.FamilyGeneric, toToolcallTools(tools), choice, parallel)
}

func formatInstruction(f *serveFormat) string {
	if f == nil {
		return ""
	}
	if f.Kind == "schema" && len(f.Schema) > 0 {
		return "\n\nRespond with ONLY a JSON value matching this JSON schema, no markdown fences, no commentary:\n" + string(f.Schema)
	}
	if f.Kind == "json_object" {
		return "\n\nRespond with ONLY a valid JSON object, no markdown fences, no commentary."
	}
	return "\n\nRespond with ONLY a valid JSON value, no markdown fences, no commentary."
}

var thinkBlockRe = regexp.MustCompile(`(?s)<think>(.*?)</think>`)

// splitThinking separates <think>...</think> reasoning from visible
// content. A leading unclosed <think> (generation prompt opened it,
// max tokens hit inside) makes the rest thinking.
func splitThinking(text string) (thinking, content string) {
	var thinkParts []string
	rest := thinkBlockRe.ReplaceAllStringFunc(text, func(m string) string {
		sub := thinkBlockRe.FindStringSubmatch(m)
		thinkParts = append(thinkParts, sub[1])
		return ""
	})
	if i := strings.Index(rest, "<think>"); i >= 0 {
		thinkParts = append(thinkParts, rest[i+len("<think>"):])
		rest = rest[:i]
	}
	// A stray closing tag (prompt opened think, backend did not
	// synthesise the opener) splits the same way.
	if len(thinkParts) == 0 {
		if i := strings.Index(rest, "</think>"); i >= 0 {
			thinkParts = append(thinkParts, rest[:i])
			rest = rest[i+len("</think>"):]
		}
	}
	return strings.TrimSpace(strings.Join(thinkParts, "\n")), strings.TrimSpace(rest)
}

// thinkStreamParser incrementally splits a token stream into thinking
// and content deltas, holding back a suffix that could still become
// part of a <think>/</think> tag.
type thinkStreamParser struct {
	inThink bool
	pending string
}

type thinkDelta struct {
	Thinking string
	Content  string
}

func (p *thinkStreamParser) push(chunk string) []thinkDelta {
	p.pending += chunk
	var out []thinkDelta
	for {
		tag := "<think>"
		if p.inThink {
			tag = "</think>"
		}
		if i := strings.Index(p.pending, tag); i >= 0 {
			if i > 0 {
				out = append(out, p.delta(p.pending[:i]))
			}
			p.pending = p.pending[i+len(tag):]
			p.inThink = !p.inThink
			continue
		}
		// Emit all but a suffix that is a proper prefix of the tag.
		hold := 0
		for k := 1; k < len(tag) && k <= len(p.pending); k++ {
			if strings.HasSuffix(p.pending, tag[:k]) {
				hold = k
			}
		}
		if emit := p.pending[:len(p.pending)-hold]; emit != "" {
			out = append(out, p.delta(emit))
		}
		p.pending = p.pending[len(p.pending)-hold:]
		return out
	}
}

func (p *thinkStreamParser) delta(s string) thinkDelta {
	if p.inThink {
		return thinkDelta{Thinking: s}
	}
	return thinkDelta{Content: s}
}

func (p *thinkStreamParser) flush() []thinkDelta {
	if p.pending == "" {
		return nil
	}
	d := p.delta(p.pending)
	p.pending = ""
	return []thinkDelta{d}
}

// parseToolCalls extracts tool calls from model content via the
// toolcall package: every family-native format, validated against
// the declared tools and their JSON schemas, with bounded reported
// repairs (fences, trailing commas, stringified/coerced arguments).
// attempted reports whether the text looks like a tool call at all
// (so an invalid attempt can be repaired/errored instead of silently
// passed to the agent as prose). tool_choice/parallel violations are
// errors here too, so the caller's single repair round covers them.
func parseToolCallsFor(m Model, content string, tools []serveTool, choice string, parallel bool) (calls []serveToolCall, rest string, attempted bool, err error) {
	res, perr := toolcall.Parse(content, toToolcallTools(tools), toolcall.Options{
		Family: toolFamily(m), Choice: choice, Parallel: parallel, Repair: true,
	})
	if len(res.Repairs) > 0 {
		fmt.Fprintf(os.Stderr, "serve: tool-call repairs applied (%s): %s\n", res.Format, strings.Join(res.Repairs, "; "))
	}
	if perr != nil {
		// A choice violation on plain prose is still repairable.
		return nil, "", true, perr
	}
	for _, c := range res.Calls {
		calls = append(calls, serveToolCall{ID: c.ID, Name: c.Name, Arguments: c.Arguments})
	}
	return calls, res.Content, res.Attempted, nil
}

func parseToolCalls(content string, tools []serveTool) ([]serveToolCall, string, bool, error) {
	return parseToolCallsFor(Model{}, content, tools, "auto", true)
}

// parseToolCallJSON accepts {"name","arguments"} and the OpenAI
// {"type":"function","function":{"name","arguments"}} shapes;
// arguments may be an object or a JSON string.
func parseToolCallJSON(s string) (string, json.RawMessage, error) {
	var v struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
		Function  *struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		} `json:"function"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(s)), &v); err != nil {
		return "", nil, fmt.Errorf("invalid tool call JSON: %w", err)
	}
	if v.Function != nil && v.Function.Name != "" {
		return v.Function.Name, v.Function.Arguments, nil
	}
	if v.Name == "" {
		return "", nil, fmt.Errorf("tool call without a name: %s", strings.TrimSpace(s))
	}
	return v.Name, v.Arguments, nil
}

// normalizeArguments coerces arguments to a JSON object: nil -> {},
// a JSON string is unwrapped, anything non-object is an error.
func normalizeArguments(args json.RawMessage) (json.RawMessage, error) {
	if len(args) == 0 || string(args) == "null" {
		return json.RawMessage(`{}`), nil
	}
	var s string
	if json.Unmarshal(args, &s) == nil {
		if strings.TrimSpace(s) == "" {
			return json.RawMessage(`{}`), nil
		}
		args = json.RawMessage(s)
	}
	var obj map[string]any
	if err := json.Unmarshal(args, &obj); err != nil {
		return nil, fmt.Errorf("arguments must be a JSON object: %w", err)
	}
	out, _ := json.Marshal(obj)
	return out, nil
}

// extractJSONValue finds the first balanced JSON value in text
// (markdown fences tolerated) and returns it raw.
func extractJSONValue(text string) (json.RawMessage, bool) {
	s := strings.TrimSpace(text)
	s = strings.TrimPrefix(s, "```json")
	s = strings.TrimPrefix(s, "```")
	s = strings.TrimSuffix(strings.TrimSpace(s), "```")
	s = strings.TrimSpace(s)
	start := strings.IndexAny(s, "{[\"")
	if start < 0 {
		// Bare number/bool/null.
		var v any
		if json.Unmarshal([]byte(s), &v) == nil && s != "" {
			return json.RawMessage(s), true
		}
		return nil, false
	}
	dec := json.NewDecoder(strings.NewReader(s[start:]))
	var raw json.RawMessage
	if err := dec.Decode(&raw); err != nil {
		return nil, false
	}
	return raw, true
}

// parseStructured validates model content against the requested
// format and returns canonical compact JSON.
func parseStructured(content string, f *serveFormat) (string, error) {
	raw, ok := extractJSONValue(content)
	if !ok {
		return "", fmt.Errorf("response is not valid JSON")
	}
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return "", fmt.Errorf("response is not valid JSON: %w", err)
	}
	if f != nil && f.Kind == "json_object" {
		if _, isObj := v.(map[string]any); !isObj {
			return "", fmt.Errorf("response_format json_object requires a JSON object, got %s", jsonTypeName(v))
		}
	}
	if f != nil && f.Kind == "schema" && len(f.Schema) > 0 {
		if err := validateJSONSchema(raw, f.Schema); err != nil {
			return "", err
		}
	}
	out, _ := json.Marshal(v)
	return string(out), nil
}

// validateJSONSchema delegates to the toolcall package validator
// (one implementation for tool arguments and structured output;
// the duplicated copy here had drifted: it silently passed invalid
// patterns). See toolcall.ValidateSchema for the supported subset
// and its cycle/complexity budget.
func validateJSONSchema(value, schema json.RawMessage) error {
	return toolcall.ValidateSchema(value, schema)
}

func jsonTypeName(v any) string {
	switch v.(type) {
	case map[string]any:
		return "object"
	case []any:
		return "array"
	case string:
		return "string"
	case bool:
		return "boolean"
	case float64:
		return "number"
	case nil:
		return "null"
	}
	return fmt.Sprintf("%T", v)
}

// stopFilter withholds a suffix of the stream that could still grow
// into a stop sequence, truncates at the first complete stop, and
// reports stopped so generation can abort at the next token.
type stopFilter struct {
	stops   []string
	pending string
	stopped bool
}

func newStopFilter(stops []string) *stopFilter {
	var clean []string
	for _, s := range stops {
		if s != "" {
			clean = append(clean, s)
		}
	}
	return &stopFilter{stops: clean}
}

// push returns text safe to emit now. Once stopped, everything is
// dropped.
func (f *stopFilter) push(chunk string) string {
	if f.stopped {
		return ""
	}
	if len(f.stops) == 0 {
		return chunk
	}
	f.pending += chunk
	// Complete stop present?
	cut := -1
	for _, s := range f.stops {
		if i := strings.Index(f.pending, s); i >= 0 && (cut < 0 || i < cut) {
			cut = i
		}
	}
	if cut >= 0 {
		out := f.pending[:cut]
		f.pending = ""
		f.stopped = true
		return out
	}
	hold := 0
	for _, s := range f.stops {
		for k := 1; k < len(s) && k <= len(f.pending); k++ {
			if strings.HasSuffix(f.pending, s[:k]) && k > hold {
				hold = k
			}
		}
	}
	out := f.pending[:len(f.pending)-hold]
	f.pending = f.pending[len(f.pending)-hold:]
	return out
}

func (f *stopFilter) flush() string {
	if f.stopped {
		return ""
	}
	out := f.pending
	f.pending = ""
	return out
}

// parseKeepAlive accepts Ollama's keep_alive forms: seconds as a
// number (0 = unload now, -1 = forever) or a Go duration string
// ("5m", "30s", "0", "-1").
func parseKeepAlive(raw json.RawMessage) (*int64, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	// Positive values round UP to whole seconds: 0.5 / "500ms" used
	// to truncate to 0, which means unload-now. Huge values are an
	// error, not an int64 overflow into "forever".
	ceil := func(secs float64) (*int64, error) {
		if secs < 0 {
			v := int64(-1)
			return &v, nil
		}
		if secs > maxKeepAliveSeconds {
			return nil, fmt.Errorf("keep_alive %v out of range: want -1 (forever), 0 (unload) or 1-%d seconds", secs, maxKeepAliveSeconds)
		}
		v := int64(math.Ceil(secs))
		return &v, nil
	}
	var secs float64
	if json.Unmarshal(raw, &secs) == nil {
		return ceil(secs)
	}
	var s string
	if json.Unmarshal(raw, &s) != nil {
		return nil, fmt.Errorf("keep_alive must be seconds or a duration string like \"5m\"")
	}
	s = strings.TrimSpace(s)
	if n, err := strconv.ParseInt(s, 10, 64); err == nil {
		return ceil(float64(n))
	}
	d, err := parseDurationLoose(s)
	if err != nil {
		return nil, fmt.Errorf("keep_alive %q: want seconds or a duration like \"5m\"", s)
	}
	return ceil(d.Seconds())
}
