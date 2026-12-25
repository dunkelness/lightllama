package main

// Tool calling + structured output for serve, on top of plain native
// text generation. No architecture here has a native tool-call head:
// the model is instructed (system prompt) to emit <tool_call> JSON
// blocks (Qwen convention) or bare JSON, and the reply is parsed and
// validated against the declared tools / JSON schema before anything
// reaches the client. When tools or a format are in play the reply is
// buffered whole (a half-streamed tool call is worse than none for an
// agent) and one repair round-trip is attempted on invalid output.

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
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

// toolInstruction is appended to the system prompt when tools are
// active. It teaches both shapes the parser accepts and, for
// tool_choice=required/<name>, that a call is mandatory.
func toolInstruction(tools []serveTool, choice string, parallel bool) string {
	var b strings.Builder
	b.WriteString("\n\nYou can call tools. Available tools (JSON schema for arguments):\n")
	for _, t := range tools {
		params := string(t.Parameters)
		if params == "" {
			params = `{"type":"object","properties":{}}`
		}
		fmt.Fprintf(&b, "- %s: %s\n  arguments schema: %s\n", t.Name, t.Description, params)
	}
	b.WriteString("When you need a tool, respond with ONLY one or more blocks of the form " +
		"<tool_call>{\"name\":\"<tool name>\",\"arguments\":{...}}</tool_call> and no other text. " +
		"Arguments must be a JSON object matching the schema. " +
		"After a tool result is provided, continue the task; call more tools if needed, otherwise answer normally without tool_call blocks.")
	switch {
	case choice == "required":
		b.WriteString(" You MUST call at least one tool in this reply.")
	case choice != "" && choice != "auto" && choice != "none":
		fmt.Fprintf(&b, " You MUST call the tool %q in this reply, and no other tool.", choice)
	}
	if !parallel {
		b.WriteString(" Call at most ONE tool in this reply (parallel_tool_calls=false).")
	}
	return b.String()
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

var (
	toolCallBlockRe = regexp.MustCompile(`(?s)<tool_call>\s*(.*?)\s*</tool_call>`)
	// Qwen3-Coder style: <function=name><parameter=k>v</parameter></function>
	functionBlockRe  = regexp.MustCompile(`(?s)<function=([A-Za-z0-9_.\-]+)>(.*?)</function>`)
	parameterBlockRe = regexp.MustCompile(`(?s)<parameter=([A-Za-z0-9_.\-]+)>\s*(.*?)\s*</parameter>`)
	thinkBlockRe     = regexp.MustCompile(`(?s)<think>(.*?)</think>`)
)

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

// parseToolCalls extracts tool calls from model content. attempted
// reports whether the text looks like a tool call at all (so an
// invalid attempt can be repaired/errored instead of silently passed
// to the agent as prose). Remaining prose is returned as content.
func parseToolCalls(content string, tools []serveTool) (calls []serveToolCall, rest string, attempted bool, err error) {
	byName := map[string]serveTool{}
	for _, t := range tools {
		byName[t.Name] = t
	}
	add := func(name string, args json.RawMessage) error {
		tool, ok := byName[name]
		if !ok {
			return fmt.Errorf("tool call to unknown tool %q", name)
		}
		args, err := normalizeArguments(args)
		if err != nil {
			return fmt.Errorf("tool %s: %w", name, err)
		}
		if len(tool.Parameters) > 0 {
			if err := validateJSONSchema(args, tool.Parameters); err != nil {
				return fmt.Errorf("tool %s arguments: %w", name, err)
			}
		}
		calls = append(calls, serveToolCall{ID: serveID("call_"), Name: name, Arguments: args})
		return nil
	}

	rest = content
	if blocks := toolCallBlockRe.FindAllStringSubmatch(content, -1); len(blocks) > 0 {
		attempted = true
		for _, blk := range blocks {
			name, args, perr := parseToolCallJSON(blk[1])
			if perr != nil {
				return nil, "", true, perr
			}
			if err := add(name, args); err != nil {
				return nil, "", true, err
			}
		}
		rest = strings.TrimSpace(toolCallBlockRe.ReplaceAllString(content, ""))
		return calls, rest, true, nil
	}
	if blocks := functionBlockRe.FindAllStringSubmatch(content, -1); len(blocks) > 0 {
		attempted = true
		for _, blk := range blocks {
			args := map[string]any{}
			for _, pm := range parameterBlockRe.FindAllStringSubmatch(blk[2], -1) {
				var v any
				if json.Unmarshal([]byte(pm[2]), &v) == nil {
					args[pm[1]] = v
				} else {
					args[pm[1]] = pm[2]
				}
			}
			raw, _ := json.Marshal(args)
			if err := add(blk[1], raw); err != nil {
				return nil, "", true, err
			}
		}
		rest = strings.TrimSpace(functionBlockRe.ReplaceAllString(content, ""))
		return calls, rest, true, nil
	}
	// Unterminated blocks (max_tokens hit mid-call, or the model
	// forgot the closer): an attempted call, never prose for the
	// agent to execute as text. The repair round / 502 names it.
	if strings.Contains(content, "<tool_call>") || strings.Contains(content, "<function=") {
		return nil, "", true, fmt.Errorf("unterminated tool call block (truncated reply? increase max_tokens, or close the </tool_call> block)")
	}
	// Bare JSON: {"tool_calls":[...]}, {"name":..,"arguments":..} or
	// {"function":{"name":..,"arguments":..}} (fenced or not). Only
	// treated as an attempt when the whole reply is that JSON, so a
	// normal answer that merely mentions JSON stays prose.
	if raw, ok := extractJSONValue(content); ok && strings.TrimSpace(strings.Trim(content, "`")) != "" {
		var probe map[string]json.RawMessage
		if json.Unmarshal(raw, &probe) == nil {
			if _, has := probe["tool_calls"]; has {
				attempted = true
				var wrap struct {
					ToolCalls []json.RawMessage `json:"tool_calls"`
				}
				if err := json.Unmarshal(raw, &wrap); err != nil {
					return nil, "", true, fmt.Errorf("tool_calls: %w", err)
				}
				for _, item := range wrap.ToolCalls {
					name, args, perr := parseToolCallJSON(string(item))
					if perr != nil {
						return nil, "", true, perr
					}
					if err := add(name, args); err != nil {
						return nil, "", true, err
					}
				}
				if len(calls) == 0 {
					return nil, "", true, fmt.Errorf("tool_calls is empty")
				}
				return calls, "", true, nil
			}
			if _, hasName := probe["name"]; hasName {
				if _, hasArgs := probe["arguments"]; hasArgs {
					name, args, perr := parseToolCallJSON(string(raw))
					if perr == nil {
						if _, known := byName[name]; known {
							if err := add(name, args); err != nil {
								return nil, "", true, err
							}
							return calls, "", true, nil
						}
					}
				}
			}
		}
	}
	return nil, content, false, nil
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

// validateJSONSchema checks the JSON-Schema subset agents actually
// send: type (incl. arrays of types), enum, const, properties,
// required, additionalProperties, min/maxProperties, items,
// prefixItems, contains, min/maxItems, minimum/maximum/exclusive*,
// min/maxLength, pattern, allOf/anyOf/oneOf/not, $ref to
// #/$defs|definitions. Unknown keywords (if/then, propertyNames,
// unevaluatedProperties, format, ...) are ignored — a documented
// limit, never silently treated as satisfied constraints we claim
// to enforce.
func validateJSONSchema(value, schema json.RawMessage) error {
	var v any
	if err := json.Unmarshal(value, &v); err != nil {
		return fmt.Errorf("invalid JSON: %w", err)
	}
	var root any
	if err := json.Unmarshal(schema, &root); err != nil {
		return fmt.Errorf("invalid schema: %w", err)
	}
	return validateAgainst(v, root, root, "$")
}

func validateAgainst(v, schema, root any, path string) error {
	s, ok := schema.(map[string]any)
	if !ok {
		if b, isBool := schema.(bool); isBool {
			if b {
				return nil
			}
			return fmt.Errorf("%s: not allowed here", path)
		}
		return nil
	}
	if ref, ok := s["$ref"].(string); ok {
		target := resolveSchemaRef(ref, root)
		if target == nil {
			return fmt.Errorf("%s: unresolvable $ref %q", path, ref)
		}
		if err := validateAgainst(v, target, root, path); err != nil {
			return err
		}
	}
	if all, ok := s["allOf"].([]any); ok {
		for _, sub := range all {
			if err := validateAgainst(v, sub, root, path); err != nil {
				return err
			}
		}
	}
	if anyOf, ok := s["anyOf"].([]any); ok {
		for _, sub := range anyOf {
			if validateAgainst(v, sub, root, path) == nil {
				goto anyOK
			}
		}
		return fmt.Errorf("%s: matches none of anyOf", path)
	anyOK:
	}
	if oneOf, ok := s["oneOf"].([]any); ok {
		n := 0
		for _, sub := range oneOf {
			if validateAgainst(v, sub, root, path) == nil {
				n++
			}
		}
		if n != 1 {
			return fmt.Errorf("%s: matches %d of oneOf, want exactly 1", path, n)
		}
	}
	if not, ok := s["not"]; ok {
		if validateAgainst(v, not, root, path) == nil {
			return fmt.Errorf("%s: matches forbidden 'not' schema", path)
		}
	}
	if enum, ok := s["enum"].([]any); ok {
		for _, e := range enum {
			if jsonEqual(v, e) {
				goto enumOK
			}
		}
		return fmt.Errorf("%s: %v not in enum %v", path, v, enum)
	enumOK:
	}
	if c, ok := s["const"]; ok && !jsonEqual(v, c) {
		return fmt.Errorf("%s: %v != const %v", path, v, c)
	}
	if typ, ok := s["type"]; ok {
		if err := checkJSONType(v, typ, path); err != nil {
			return err
		}
	}
	switch val := v.(type) {
	case map[string]any:
		if n, ok := s["minProperties"].(float64); ok && float64(len(val)) < n {
			return fmt.Errorf("%s: %d properties, want at least %v", path, len(val), n)
		}
		if n, ok := s["maxProperties"].(float64); ok && float64(len(val)) > n {
			return fmt.Errorf("%s: %d properties, want at most %v", path, len(val), n)
		}
		props, _ := s["properties"].(map[string]any)
		if req, ok := s["required"].([]any); ok {
			for _, r := range req {
				if name, ok := r.(string); ok {
					if _, present := val[name]; !present {
						return fmt.Errorf("%s: missing required property %q", path, name)
					}
				}
			}
		}
		additional, hasAdditional := s["additionalProperties"]
		keys := make([]string, 0, len(val))
		for k := range val {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			if sub, ok := props[k]; ok {
				if err := validateAgainst(val[k], sub, root, path+"."+k); err != nil {
					return err
				}
			} else if hasAdditional {
				if b, isBool := additional.(bool); isBool && !b {
					return fmt.Errorf("%s: additional property %q not allowed", path, k)
				}
				if err := validateAgainst(val[k], additional, root, path+"."+k); err != nil {
					return err
				}
			}
		}
	case []any:
		if n, ok := s["minItems"].(float64); ok && float64(len(val)) < n {
			return fmt.Errorf("%s: %d items, want at least %v", path, len(val), n)
		}
		if n, ok := s["maxItems"].(float64); ok && float64(len(val)) > n {
			return fmt.Errorf("%s: %d items, want at most %v", path, len(val), n)
		}
		prefix, _ := s["prefixItems"].([]any)
		for i, sub := range prefix {
			if i < len(val) {
				if err := validateAgainst(val[i], sub, root, fmt.Sprintf("%s[%d]", path, i)); err != nil {
					return err
				}
			}
		}
		if items, ok := s["items"]; ok {
			// With prefixItems, items constrains only the tail.
			for i := len(prefix); i < len(val); i++ {
				if err := validateAgainst(val[i], items, root, fmt.Sprintf("%s[%d]", path, i)); err != nil {
					return err
				}
			}
		}
		if contains, ok := s["contains"]; ok {
			found := false
			for _, item := range val {
				if validateAgainst(item, contains, root, path) == nil {
					found = true
					break
				}
			}
			if !found {
				return fmt.Errorf("%s: no item matches 'contains' schema", path)
			}
		}
	case string:
		if n, ok := s["minLength"].(float64); ok && float64(len([]rune(val))) < n {
			return fmt.Errorf("%s: shorter than minLength %v", path, n)
		}
		if n, ok := s["maxLength"].(float64); ok && float64(len([]rune(val))) > n {
			return fmt.Errorf("%s: longer than maxLength %v", path, n)
		}
		if pat, ok := s["pattern"].(string); ok {
			re, err := regexp.Compile(pat)
			if err == nil && !re.MatchString(val) {
				return fmt.Errorf("%s: %q does not match pattern %q", path, val, pat)
			}
		}
	case float64:
		if n, ok := s["minimum"].(float64); ok && val < n {
			return fmt.Errorf("%s: %v below minimum %v", path, val, n)
		}
		if n, ok := s["maximum"].(float64); ok && val > n {
			return fmt.Errorf("%s: %v above maximum %v", path, val, n)
		}
		if n, ok := s["exclusiveMinimum"].(float64); ok && val <= n {
			return fmt.Errorf("%s: %v not above exclusiveMinimum %v", path, val, n)
		}
		if n, ok := s["exclusiveMaximum"].(float64); ok && val >= n {
			return fmt.Errorf("%s: %v not below exclusiveMaximum %v", path, val, n)
		}
	}
	return nil
}

func resolveSchemaRef(ref string, root any) any {
	if !strings.HasPrefix(ref, "#/") {
		return nil
	}
	cur := root
	for _, part := range strings.Split(ref[2:], "/") {
		part = strings.ReplaceAll(strings.ReplaceAll(part, "~1", "/"), "~0", "~")
		m, ok := cur.(map[string]any)
		if !ok {
			return nil
		}
		cur, ok = m[part]
		if !ok {
			return nil
		}
	}
	return cur
}

func checkJSONType(v any, typ any, path string) error {
	switch t := typ.(type) {
	case string:
		if jsonTypeMatches(v, t) {
			return nil
		}
		return fmt.Errorf("%s: want type %s, got %s", path, t, jsonTypeName(v))
	case []any:
		for _, e := range t {
			if s, ok := e.(string); ok && jsonTypeMatches(v, s) {
				return nil
			}
		}
		return fmt.Errorf("%s: want one of types %v, got %s", path, t, jsonTypeName(v))
	}
	return nil
}

func jsonTypeMatches(v any, t string) bool {
	switch t {
	case "object":
		_, ok := v.(map[string]any)
		return ok
	case "array":
		_, ok := v.([]any)
		return ok
	case "string":
		_, ok := v.(string)
		return ok
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "null":
		return v == nil
	case "number":
		_, ok := v.(float64)
		return ok
	case "integer":
		f, ok := v.(float64)
		return ok && !math.IsNaN(f) && f == math.Trunc(f)
	}
	return true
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

func jsonEqual(a, b any) bool {
	ab, _ := json.Marshal(a)
	bb, _ := json.Marshal(b)
	return string(ab) == string(bb)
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
	var secs float64
	if json.Unmarshal(raw, &secs) == nil {
		v := int64(secs)
		return &v, nil
	}
	var s string
	if json.Unmarshal(raw, &s) != nil {
		return nil, fmt.Errorf("keep_alive must be seconds or a duration string like \"5m\"")
	}
	s = strings.TrimSpace(s)
	if n, err := strconv.ParseInt(s, 10, 64); err == nil {
		return &n, nil
	}
	d, err := parseDurationLoose(s)
	if err != nil {
		return nil, fmt.Errorf("keep_alive %q: want seconds or a duration like \"5m\"", s)
	}
	v := int64(d.Seconds())
	return &v, nil
}
