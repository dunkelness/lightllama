// Package toolcall parses and validates native tool calls emitted as
// text by open-weight model families, for LightLlama's serve layer.
//
// Design rules (exactness over cleverness):
//   - A call is only returned if its tool is declared and its arguments
//     validate against that tool's JSON schema (subset documented in
//     validate.go). Unknown tools are an error, never auto-corrected.
//   - Repairs are bounded, deterministic and reported in Result.Repairs:
//     markdown fences, trailing commas, Python True/False/None and
//     single-quoted strings inside a JSON-ish block, a missing closing
//     brace/bracket at the very end, a truncated closing tag after
//     a provably complete payload (Qwen </tool_call>/</function>/
//     </parameter> cut by EOS/max_tokens), stringified arguments, and
//     schema-directed coercion of "42"/"true"/"{...}" strings.
//     Anything else is a typed error the caller can feed to ONE repair
//     round-trip (see RepairPrompt); this package never guesses a tool
//     name, drops an argument, or invents a missing required value.
//   - Prose that merely mentions JSON or a function name is not a call:
//     bare JSON / pythonic forms are only attempted when the whole reply
//     is that shape (and, for pythonic, the name is a declared tool).
package toolcall

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

type Tool struct {
	Name        string
	Description string
	Parameters  json.RawMessage // JSON schema object; nil = any object
}

type Call struct {
	ID        string
	Name      string
	Arguments json.RawMessage // always a JSON object, canonicalised
}

type Family string

const (
	FamilyGeneric   Family = "generic"
	FamilyQwen      Family = "qwen"       // Hermes-style <tool_call> JSON
	FamilyQwenCoder Family = "qwen-coder" // <function=name><parameter=k>
	FamilyLlama     Family = "llama"      // <|python_tag|>[f(x=1)], {"name","parameters"}
	FamilyMistral   Family = "mistral"    // [TOOL_CALLS] [...] / name[ARGS]{...}
	FamilyDeepSeek  Family = "deepseek"   // DSML / tool▁calls special tokens
	FamilyGLM       Family = "glm"        // <tool_call>name<arg_key>k</arg_key>...
	FamilyGranite   Family = "granite"    // <|tool_call|>[{...}]
	FamilyGemma     Family = "gemma"      // <start_function_call>call:name{...}
	FamilyInvoke    Family = "invoke"     // <function_calls><invoke name=...>
)

type Options struct {
	Family   Family // hint from DetectFamily; "" = auto-detect from content
	Choice   string // "", "auto", "none", "required", or a tool name
	Parallel bool   // false = at most one call
	MaxCalls int    // 0 = 64
	Repair   bool   // allow the bounded repairs listed above
}

type Result struct {
	Calls     []Call
	Content   string // prose outside the call blocks, trimmed
	Attempted bool   // text looked like a tool call (repair/error, don't pass as prose)
	Format    string // concrete syntax that matched, e.g. "mistral-args"
	Family    Family
	Repairs   []string
}

type ErrorKind string

const (
	ErrUnknownTool   ErrorKind = "unknown_tool"
	ErrInvalidJSON   ErrorKind = "invalid_json"
	ErrInvalidArgs   ErrorKind = "invalid_arguments"
	ErrSchema        ErrorKind = "schema_violation"
	ErrUnterminated  ErrorKind = "unterminated"
	ErrEmpty         ErrorKind = "empty_tool_calls"
	ErrChoice        ErrorKind = "tool_choice_violation"
	ErrTooMany       ErrorKind = "too_many_calls"
	ErrMixedFormats  ErrorKind = "mixed_formats"
	ErrInputTooLarge ErrorKind = "input_too_large"
)

type Error struct {
	Kind    ErrorKind
	Format  string
	Tool    string
	Message string
}

func (e *Error) Error() string {
	if e.Tool != "" {
		return fmt.Sprintf("%s (%s, tool %s): %s", e.Kind, e.Format, e.Tool, e.Message)
	}
	return fmt.Sprintf("%s (%s): %s", e.Kind, e.Format, e.Message)
}

const maxInput = 1 << 20

func newID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "call_lightllama"
	}
	return "call_" + hex.EncodeToString(b[:])
}

// DetectFamily picks the native tool syntax from the chat template
// first (it is ground truth), then architecture, then model name.
func DetectFamily(template, arch, modelName string) Family {
	t := template
	switch {
	case strings.Contains(t, "DSML") || strings.Contains(t, "tool▁call") || strings.Contains(t, "<｜tool"):
		return FamilyDeepSeek
	case strings.Contains(t, "[TOOL_CALLS]") || strings.Contains(t, "[ARGS]"):
		return FamilyMistral
	case strings.Contains(t, "<|python_tag|>"):
		return FamilyLlama
	case strings.Contains(t, "<arg_key>"):
		return FamilyGLM
	case strings.Contains(t, "<|tool_call|>"):
		return FamilyGranite
	case strings.Contains(t, "<start_function_call>"):
		return FamilyGemma
	case strings.Contains(t, "<parameter=") && strings.Contains(t, "<function="):
		return FamilyQwenCoder
	case strings.Contains(t, "<invoke name="):
		return FamilyInvoke
	case strings.Contains(t, "<tool_call>"):
		return FamilyQwen
	}
	s := strings.ToLower(arch + " " + modelName)
	switch {
	case strings.Contains(s, "deepseek"):
		return FamilyDeepSeek
	case strings.Contains(s, "mistral") || strings.Contains(s, "mixtral") ||
		strings.Contains(s, "devstral") || strings.Contains(s, "ministral") || strings.Contains(s, "magistral"):
		return FamilyMistral
	case strings.Contains(s, "llama"):
		return FamilyLlama
	case strings.Contains(s, "glm") || strings.Contains(s, "chatglm"):
		return FamilyGLM
	case strings.Contains(s, "granite"):
		return FamilyGranite
	case strings.Contains(s, "gemma"):
		return FamilyGemma
	case strings.Contains(s, "qwen") && strings.Contains(s, "coder"):
		return FamilyQwenCoder
	case strings.Contains(s, "qwen") || strings.Contains(s, "hermes"):
		return FamilyQwen
	}
	return FamilyGeneric
}

// Instruction returns the system-prompt fragment teaching the family's
// native syntax (instead of forcing every model into Qwen syntax).
func Instruction(fam Family, tools []Tool, choice string, parallel bool) string {
	var b strings.Builder
	b.WriteString("\n\nYou can call tools. Available tools (JSON schema for arguments):\n")
	for _, t := range tools {
		p := string(t.Parameters)
		if p == "" {
			p = `{"type":"object","properties":{}}`
		}
		fmt.Fprintf(&b, "- %s: %s\n  arguments schema: %s\n", t.Name, t.Description, p)
	}
	switch fam {
	case FamilyQwenCoder:
		b.WriteString("When you need a tool, respond with ONLY blocks of the form <function=TOOL_NAME><parameter=ARG>VALUE</parameter></function> and no other text.")
	case FamilyLlama:
		b.WriteString(`When you need a tool, respond with ONLY {"name": "TOOL_NAME", "parameters": {...}} and no other text.`)
	case FamilyMistral:
		b.WriteString(`When you need a tool, respond with ONLY [TOOL_CALLS] [{"name": "TOOL_NAME", "arguments": {...}}] and no other text.`)
	case FamilyDeepSeek:
		b.WriteString("When you need a tool, respond with ONLY DSML function_calls blocks naming the tool and each parameter, and no other text.")
	case FamilyGLM:
		b.WriteString("When you need a tool, respond with ONLY blocks of the form <tool_call>TOOL_NAME<arg_key>ARG</arg_key><arg_value>VALUE</arg_value></tool_call> and no other text.")
	case FamilyGranite:
		b.WriteString(`When you need a tool, respond with ONLY <|tool_call|>[{"name": "TOOL_NAME", "arguments": {...}}] and no other text.`)
	case FamilyGemma:
		b.WriteString("When you need a tool, respond with ONLY <start_function_call>call:TOOL_NAME{ARG:<escape>VALUE<escape>}<end_function_call> and no other text.")
	case FamilyInvoke:
		b.WriteString(`When you need a tool, respond with ONLY <function_calls><invoke name="TOOL_NAME"><parameter name="ARG">VALUE</parameter></invoke></function_calls> and no other text.`)
	default: // qwen, generic
		b.WriteString(`When you need a tool, respond with ONLY one or more blocks of the form <tool_call>{"name":"TOOL_NAME","arguments":{...}}</tool_call> and no other text.`)
	}
	b.WriteString(" Arguments must match the schema. After a tool result is provided, continue the task; call more tools if needed, otherwise answer normally with no tool-call markup.")
	switch {
	case choice == "required":
		b.WriteString(" You MUST call at least one tool in this reply.")
	case choice != "" && choice != "auto" && choice != "none":
		fmt.Fprintf(&b, " You MUST call the tool %q in this reply, and no other tool.", choice)
	case choice == "none":
		b.WriteString(" Do NOT call any tool in this reply.")
	}
	if !parallel {
		b.WriteString(" Call at most ONE tool in this reply (parallel_tool_calls=false).")
	}
	return b.String()
}

type rawCall struct {
	name string
	args json.RawMessage
}

type parser struct {
	tools   map[string]Tool
	opts    Options
	repairs []string
}

func (p *parser) repair(note string) {
	if p.opts.Repair {
		p.repairs = append(p.repairs, note)
	}
}

// Parse extracts, validates and canonicalises tool calls in content.
func Parse(content string, tools []Tool, opts Options) (result Result, parseErr error) {
	// Model output is untrusted and may terminate at any byte. Fail closed
	// at the protocol boundary even if an extractor has an unforeseen bug.
	// Never return a partial batch or execute anything after a parser panic.
	defer func() {
		if recover() != nil {
			result = Result{Attempted: true, Family: opts.Family}
			parseErr = &Error{Kind: ErrInvalidJSON, Format: "parser", Message: "malformed tool reply; emit one complete smaller call"}
		}
	}()
	if len(content) > maxInput {
		return Result{Attempted: true}, &Error{Kind: ErrInputTooLarge, Message: fmt.Sprintf("%d bytes > %d", len(content), maxInput)}
	}
	p := &parser{tools: map[string]Tool{}, opts: opts}
	for _, t := range tools {
		p.tools[t.Name] = t
	}
	raws, rest, format, attempted, err := p.extract(content)
	res := Result{Content: rest, Attempted: attempted, Format: format, Family: opts.Family, Repairs: p.repairs}
	if err != nil {
		return res, err
	}
	if !attempted {
		if opts.Choice == "required" || (opts.Choice != "" && opts.Choice != "auto" && opts.Choice != "none") {
			return res, &Error{Kind: ErrChoice, Format: format, Message: fmt.Sprintf("tool_choice=%q but the reply contains no tool call", opts.Choice)}
		}
		return res, nil
	}
	maxCalls := opts.MaxCalls
	if maxCalls <= 0 {
		maxCalls = 64
	}
	if len(raws) == 0 {
		return res, &Error{Kind: ErrEmpty, Format: format, Message: "tool call block contains no calls"}
	}
	if len(raws) > maxCalls {
		return res, &Error{Kind: ErrTooMany, Format: format, Message: fmt.Sprintf("%d calls > limit %d", len(raws), maxCalls)}
	}
	if !opts.Parallel && len(raws) > 1 {
		return res, &Error{Kind: ErrChoice, Format: format, Message: fmt.Sprintf("parallel_tool_calls=false but %d calls emitted", len(raws))}
	}
	if opts.Choice == "none" {
		return res, &Error{Kind: ErrChoice, Format: format, Message: "tool_choice=none but a tool call was emitted"}
	}
	validated := make([]Call, 0, len(raws))
	for _, rc := range raws {
		call, err := p.validate(rc, format)
		if err != nil {
			return res, err
		}
		if opts.Choice != "" && opts.Choice != "auto" && opts.Choice != "required" && opts.Choice != "none" && call.Name != opts.Choice {
			return res, &Error{Kind: ErrChoice, Format: format, Tool: call.Name, Message: fmt.Sprintf("tool_choice requires %q", opts.Choice)}
		}
		validated = append(validated, call)
	}
	res.Calls = validated
	res.Repairs = p.repairs
	return res, nil
}

func (p *parser) validate(rc rawCall, format string) (Call, error) {
	tool, ok := p.tools[rc.name]
	if !ok {
		msg := fmt.Sprintf("unknown tool %q", rc.name)
		if s := suggest(rc.name, p.tools); s != "" {
			msg += fmt.Sprintf(" (did you mean %q? not auto-corrected)", s)
		}
		return Call{}, &Error{Kind: ErrUnknownTool, Format: format, Tool: rc.name, Message: msg}
	}
	args, err := p.normalizeArgs(rc.args, format, rc.name)
	if err != nil {
		return Call{}, err
	}
	if len(tool.Parameters) > 0 {
		if p.opts.Repair {
			if coerced, notes := coerceToSchema(args, tool.Parameters); len(notes) > 0 {
				args = coerced
				p.repairs = append(p.repairs, notes...)
			}
		}
		if err := ValidateSchema(args, tool.Parameters); err != nil {
			return Call{}, &Error{Kind: ErrSchema, Format: format, Tool: rc.name, Message: err.Error()}
		}
	}
	return Call{ID: newID(), Name: rc.name, Arguments: args}, nil
}

func (p *parser) normalizeArgs(args json.RawMessage, format, tool string) (json.RawMessage, error) {
	if len(args) == 0 || string(args) == "null" {
		return json.RawMessage(`{}`), nil
	}
	var s string
	if json.Unmarshal(args, &s) == nil {
		if strings.TrimSpace(s) == "" {
			return json.RawMessage(`{}`), nil
		}
		if !p.opts.Repair {
			return nil, &Error{Kind: ErrInvalidArgs, Format: format, Tool: tool, Message: "arguments is a string, not an object"}
		}
		p.repair("unwrapped stringified arguments for " + tool)
		args = json.RawMessage(s)
	}
	fixed, notes, err := repairJSON(string(args), p.opts.Repair)
	if err != nil {
		return nil, &Error{Kind: ErrInvalidArgs, Format: format, Tool: tool, Message: "arguments must be a JSON object: " + err.Error()}
	}
	if err := rejectDuplicateJSONKeys(fixed); err != nil {
		return nil, &Error{Kind: ErrInvalidArgs, Format: format, Tool: tool, Message: err.Error()}
	}
	p.repairs = append(p.repairs, notes...)
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(fixed, &obj); err != nil || obj == nil {
		return nil, &Error{Kind: ErrInvalidArgs, Format: format, Tool: tool, Message: "arguments must be a JSON object"}
	}
	out, _ := json.Marshal(obj) // canonical key order, numbers preserved via RawMessage
	return out, nil
}

func suggest(name string, tools map[string]Tool) string {
	best, bestD := "", 3 // distance <= 2 only
	names := make([]string, 0, len(tools))
	for n := range tools {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		if d := levenshtein(strings.ToLower(name), strings.ToLower(n)); d < bestD {
			best, bestD = n, d
		}
	}
	return best
}

func levenshtein(a, b string) int {
	ra, rb := []rune(a), []rune(b)
	prev := make([]int, len(rb)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(ra); i++ {
		cur := []int{i}
		for j := 1; j <= len(rb); j++ {
			cost := 1
			if ra[i-1] == rb[j-1] {
				cost = 0
			}
			cur = append(cur, min3(cur[j-1]+1, prev[j]+1, prev[j-1]+cost))
		}
		prev = cur
	}
	return prev[len(rb)]
}

func min3(a, b, c int) int {
	if a < b {
		if a < c {
			return a
		}
		return c
	}
	if b < c {
		return b
	}
	return c
}

var partialMarkers = []string{
	"<tool_call>", "</tool_call>", "<function=", "[TOOL_CALLS]", "[ARGS]",
	"<|python_tag|>", "<|tool_call|>", "<start_function_call>", "<function_calls>",
	"<｜tool▁calls▁begin｜>", "DSML｜function_calls", "<arg_key>",
}

// HasPartialMarker reports whether s ends with a proper prefix of a
// tool marker, so a streamer can hold that suffix back instead of
// emitting half a marker as prose.
func HasPartialMarker(s string) bool {
	for _, m := range partialMarkers {
		for k := 1; k < len(m) && k <= len(s); k++ {
			if strings.HasSuffix(s, m[:k]) {
				return true
			}
		}
	}
	return false
}

// RepairPrompt builds the single bounded correction round-trip. The
// original reply is truncated; the model is told the exact error, the
// allowed tools, and to re-emit only native markup.
func RepairPrompt(err error, tools []Tool, fam Family, original string) string {
	return RepairPromptWithOptions(err, tools, fam, original, "auto", true)
}

// RepairPromptWithOptions preserves the client's tool choice and
// parallelism constraints on every correction round.
func RepairPromptWithOptions(err error, tools []Tool, fam Family, original, choice string, parallel bool) string {
	if len(original) > 2000 {
		original = original[:2000] + "…[truncated]"
	}
	names := make([]string, 0, len(tools))
	for _, t := range tools {
		names = append(names, t.Name)
	}
	sort.Strings(names)
	if choice == "none" {
		return fmt.Sprintf("Your previous reply was invalid: %v. Answer the user's question directly. Do NOT call any tool or emit tool-call markup.", err)
	}
	return fmt.Sprintf("Your previous reply contained an invalid tool call.\nError: %s\nAllowed tools: %s\nPrevious reply:\n%s\nRe-emit the tool call correctly, using ONLY the native tool-call format and arguments matching the schema. Do not add commentary, do not invent tools or argument values.%s",
		err.Error(), strings.Join(names, ", "), original, Instruction(fam, tools, choice, parallel))
}
