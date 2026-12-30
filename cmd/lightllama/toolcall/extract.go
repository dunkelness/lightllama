package toolcall

import (
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

var (
	toolCallRe   = regexp.MustCompile(`(?s)<tool_call>\s*(.*?)\s*</tool_call>`)
	functionRe   = regexp.MustCompile(`(?s)<function=([A-Za-z0-9_.\-]+)>(.*?)</function>`)
	parameterRe  = regexp.MustCompile(`(?s)<parameter=([A-Za-z0-9_.\-]+)>\s*(.*?)\s*</parameter>`)
	argKeyRe     = regexp.MustCompile(`(?s)<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>`)
	invokeRe     = regexp.MustCompile(`(?s)<invoke\s+name="([^"]+)">(.*?)</invoke>`)
	invokeParRe  = regexp.MustCompile(`(?s)<parameter\s+name="([^"]+)"(?:\s+string="(?:true|false)")?>\s*(.*?)\s*</parameter>`)
	gemmaRe      = regexp.MustCompile(`(?s)<start_function_call>\s*call:([A-Za-z0-9_.\-]+)\s*(\{.*?\})\s*<end_function_call>`)
	dsmlInvokeRe = regexp.MustCompile(`(?s)<｜DSML｜invoke\s+name="([^"]+)">(.*?)</｜DSML｜invoke>`)
	dsmlParRe    = regexp.MustCompile(`(?s)<｜DSML｜parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?>\s*(.*?)\s*</｜DSML｜parameter>`)
	// DeepSeek V3/R1 special-token form.
	dsCallRe      = regexp.MustCompile("(?s)<｜tool▁call▁begin｜>\\s*(?:function)?\\s*<｜tool▁sep｜>\\s*([A-Za-z0-9_.\\-]+)\\s*(.*?)<｜tool▁call▁end｜>")
	mistralArgsRe = regexp.MustCompile(`(?s)\[TOOL_CALLS\]\s*([A-Za-z0-9_.\-]+)\s*\[ARGS\]\s*(\{.*)`)
)

// extract finds the one explicit format present, or falls back to
// whole-reply bare forms. Two different explicit formats = error:
// silently picking one could execute a call the model quoted as an
// example of another format.
func (p *parser) extract(content string) ([]rawCall, string, string, bool, error) {
	// Qwen-Coder wraps its XML function in a Hermes-looking envelope.
	// Recognise this exact nesting, not arbitrary mixed protocols.
	if i := strings.Index(content, "<tool_call>"); i >= 0 && strings.HasPrefix(strings.TrimSpace(content[i+len("<tool_call>"):]), "<function=") {
		return p.extractWrappedCoder(content)
	}
	// Tool arguments frequently contain source code with literal XML
	// markers. Detect protocol only outside complete JSON payloads.
	probe := MaskJSONToolPayloads(content)
	if m := trailingPartialMarker(probe); m != "" {
		return nil, "", "unterminated", true, &Error{Kind: ErrUnterminated, Format: m, Message: "reply ends mid tool-call marker (truncated reply? increase max_tokens)"}
	}
	type hit struct {
		format string
		found  bool
	}
	probes := []hit{
		{"deepseek-dsml", strings.Contains(probe, "DSML｜invoke")},
		{"deepseek-tokens", strings.Contains(probe, "<｜tool▁call▁begin｜>")},
		{"mistral", strings.Contains(probe, "[TOOL_CALLS]")},
		{"granite", strings.Contains(probe, "<|tool_call|>")},
		{"gemma", strings.Contains(probe, "<start_function_call>")},
		{"invoke", strings.Contains(probe, "<function_calls>") || invokeRe.MatchString(probe)},
		{"llama-python-tag", strings.Contains(probe, "<|python_tag|>")},
		{"qwen-coder", strings.Contains(probe, "<function=") && strings.Contains(probe, "<parameter=")},
		{"llama-function", strings.Contains(probe, "<function=")},
		{"glm", strings.Contains(probe, "<tool_call>") && strings.Contains(probe, "<arg_key>")},
		{"hermes", strings.Contains(probe, "<tool_call>")},
	}
	var formats []string
	for _, h := range probes {
		if h.found {
			formats = append(formats, h.format)
		}
	}
	// qwen-coder is a specialisation of llama-function; glm of hermes.
	filtered := formats[:0]
	for _, f := range formats {
		if f == "llama-function" && contains(formats, "qwen-coder") {
			continue
		}
		if f == "hermes" && contains(formats, "glm") {
			continue
		}
		filtered = append(filtered, f)
	}
	formats = filtered
	if len(formats) > 1 {
		return nil, "", strings.Join(formats, "+"), true,
			&Error{Kind: ErrMixedFormats, Format: strings.Join(formats, "+"), Message: "reply mixes tool-call formats; re-emit in one native format"}
	}
	if len(formats) == 1 {
		switch formats[0] {
		case "deepseek-dsml":
			return p.extractDSML(content)
		case "deepseek-tokens":
			return p.extractDeepSeekTokens(content)
		case "mistral":
			return p.extractMistral(content)
		case "granite":
			return p.extractGranite(content)
		case "gemma":
			return p.extractGemma(content)
		case "invoke":
			return p.extractInvoke(content)
		case "llama-python-tag":
			return p.extractPythonTag(content)
		case "qwen-coder":
			return p.extractFunctionXML(content, true)
		case "llama-function":
			return p.extractFunctionXML(content, false)
		case "glm":
			return p.extractGLM(content)
		case "hermes":
			return p.extractHermes(content)
		}
	}
	// Unterminated explicit markup: attempted, never prose.
	for _, m := range []string{"<tool_call>", "<function=", "[TOOL_CALLS]", "<|tool_call|>", "<start_function_call>", "<function_calls>", "<｜tool▁calls▁begin｜>"} {
		if strings.Contains(probe, m) {
			return nil, "", "unterminated", true, &Error{Kind: ErrUnterminated, Format: m, Message: "unterminated tool call block (truncated reply? increase max_tokens)"}
		}
	}
	return p.extractBare(content)
}

// scanWrappedCoder consumes exactly one Qwen-Coder envelope. Parameter
// values are opaque until their closing delimiter; no inner tag is
// treated as a second call. Missing delimiters or duplicate keys fail.
func scanWrappedCoder(s string, maskValue ...func(int, int)) (rawCall, int, error) {
	bad := func(kind ErrorKind, msg string) (rawCall, int, error) {
		return rawCall{}, 0, &Error{Kind: kind, Format: "qwen-coder", Message: msg}
	}
	rest := strings.TrimLeft(s[len("<tool_call>"):], " \t\r\n")
	m := functionOpenRe.FindStringSubmatchIndex(rest)
	if m == nil {
		return bad(ErrMixedFormats, "expected a wrapped Qwen-Coder function")
	}
	name := rest[m[2]:m[3]]
	rest = rest[m[1]:]
	args := map[string]any{}
	for {
		rest = strings.TrimLeft(rest, " \t\r\n")
		if strings.HasPrefix(rest, "</function>") {
			rest = strings.TrimLeft(rest[len("</function>"):], " \t\r\n")
			if !strings.HasPrefix(rest, "</tool_call>") {
				return bad(ErrUnterminated, "wrapped function is missing </tool_call>")
			}
			rest = rest[len("</tool_call>"):]
			raw, _ := json.Marshal(args)
			return rawCall{name: name, args: raw}, len(s)-len(rest), nil
		}
		m := parameterOpenRe.FindStringSubmatchIndex(rest)
		if m == nil {
			return bad(ErrUnterminated, "expected a complete parameter or </function>")
		}
		key := rest[m[2]:m[3]]
		if _, exists := args[key]; exists {
			return bad(ErrInvalidArgs, "duplicate parameter "+key)
		}
		body := rest[m[1]:]
		end := strings.Index(body, "</parameter>")
		if end < 0 {
			return bad(ErrUnterminated, "parameter "+key+" is truncated")
		}
		if len(maskValue) > 0 {
			start := len(s)-len(body)
			maskValue[0](start, start+end)
		}
		args[key] = typedValue(body[:end])
		rest = body[end+len("</parameter>"):]
	}
}

func (p *parser) extractWrappedCoder(content string) ([]rawCall, string, string, bool, error) {
	var raws []rawCall
	var prose strings.Builder
	rest := content
	for {
		i := strings.Index(rest, "<tool_call>")
		if i < 0 {
			prose.WriteString(rest)
			break
		}
		prose.WriteString(rest[:i])
		rc, end, err := scanWrappedCoder(rest[i:])
		if err != nil {
			return nil, "", "qwen-coder", true, err
		}
		raws = append(raws, rc)
		rest = rest[i+end:]
	}
	tail := strings.TrimSpace(prose.String())
	// No other tool dialect may appear outside the complete envelopes.
	if _, _, _, attempted, err := p.extract(tail); attempted || err != nil || strings.Contains(tail, "</tool_call>") {
		return nil, "", "qwen-coder", true, &Error{Kind: ErrMixedFormats, Format: "qwen-coder", Message: "other tool markup outside wrapped functions"}
	}
	return raws, tail, "qwen-coder", true, nil
}

// MaskJSONToolPayloads returns a same-byte-length structural view.
// It masks complete JSON values after Hermes openers, plus a whole
// bare JSON reply, so tags quoted inside arguments cannot be mistaken
// for another tool format or a reasoning delimiter. Original bytes
// are always used for parsing/execution.
func MaskJSONToolPayloads(content string) string {
	masked := []byte(content)
	mask := func(start, end int) {
		for i := start; i < end; i++ {
			masked[i] = ' '
		}
	}
	trim := strings.TrimLeft(content, " \t\r\n")
	start := len(content) - len(trim)
	if strings.HasPrefix(trim, "{") || strings.HasPrefix(trim, "[") {
		if raw, end, err := scanJSONValue(trim); err == nil && json.Valid(raw) && strings.TrimSpace(trim[end:]) == "" {
			mask(start, start+end)
			return string(masked)
		}
	}
	const open = "<tool_call>"
	for at := 0; at < len(content); {
		i := strings.Index(content[at:], open)
		if i < 0 {
			break
		}
		begin := at + i + len(open)
		body := strings.TrimLeft(content[begin:], " \t\r\n")
		start := len(content) - len(body)
		if strings.HasPrefix(body, "<function=") {
			var ranges [][2]int
			if _, end, err := scanWrappedCoder(content[at+i:], func(lo, hi int) { ranges = append(ranges, [2]int{lo, hi}) }); err == nil {
				for _, r := range ranges { mask(at+i+r[0], at+i+r[1]) }
				at = at+i+end
				continue
			}
		}
		if strings.HasPrefix(body, "{") {
			if _, end, err := scanJSONValue(body); err == nil {
				mask(start, start+end)
				at = start+end
				continue
			}
		}
		at = begin
	}
	return string(masked)
}

func contains(s []string, v string) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

func stripBlocks(content string, re *regexp.Regexp) string {
	return strings.TrimSpace(re.ReplaceAllString(content, ""))
}

// callFromJSON accepts {"name","arguments"|"parameters"},
// {"type":"function","function":{...}} and {"tool","args"|"input"}.
func (p *parser) callFromJSON(s, format string) (rawCall, error) {
	fixed, notes, err := repairJSON(strings.TrimSpace(s), p.opts.Repair)
	if err != nil {
		return rawCall{}, &Error{Kind: ErrInvalidJSON, Format: format, Message: err.Error()}
	}
	if err := rejectDuplicateJSONKeys(fixed); err != nil {
		return rawCall{}, &Error{Kind: ErrInvalidJSON, Format: format, Message: err.Error()}
	}
	p.repairs = append(p.repairs, notes...)
	var v struct {
		Name       string          `json:"name"`
		Tool       string          `json:"tool"`
		Arguments  json.RawMessage `json:"arguments"`
		Parameters json.RawMessage `json:"parameters"`
		Args       json.RawMessage `json:"args"`
		Input      json.RawMessage `json:"input"`
		Function   *struct {
			Name       string          `json:"name"`
			Arguments  json.RawMessage `json:"arguments"`
			Parameters json.RawMessage `json:"parameters"`
		} `json:"function"`
	}
	if err := json.Unmarshal(fixed, &v); err != nil {
		return rawCall{}, &Error{Kind: ErrInvalidJSON, Format: format, Message: err.Error()}
	}
	name, args := v.Name, firstRaw(v.Arguments, v.Parameters, v.Args, v.Input)
	if v.Function != nil && v.Function.Name != "" {
		name, args = v.Function.Name, firstRaw(v.Function.Arguments, v.Function.Parameters)
	}
	if name == "" {
		name = v.Tool
	}
	if name == "" {
		return rawCall{}, &Error{Kind: ErrInvalidJSON, Format: format, Message: "tool call without a name: " + truncate(s, 200)}
	}
	return rawCall{name: name, args: args}, nil
}

func firstRaw(rs ...json.RawMessage) json.RawMessage {
	for _, r := range rs {
		if len(r) > 0 {
			return r
		}
	}
	return nil
}

func truncate(s string, n int) string {
	s = strings.TrimSpace(s)
	if len(s) > n {
		return s[:n] + "…"
	}
	return s
}

// extractHermes: Qwen/Hermes <tool_call>{json}</tool_call> blocks.
// A trailing block whose closing tag was truncated (EOS/max_tokens
// right after a complete JSON object, or after JSON missing only
// its closing braces) is salvaged under Repair and reported: the
// arguments are complete and still schema-validated, so forcing a
// whole re-emit round-trip would only burn another slow step.
// Truncation mid-string / mid-value is never guessed: typed
// ErrUnterminated. Prose around blocks is preserved as rest.
func (p *parser) extractHermes(content string) ([]rawCall, string, string, bool, error) {
	var raws []rawCall
	rest := content
	for {
		i := strings.Index(rest, "<tool_call>")
		if i < 0 {
			break
		}
		before, tail := rest[:i], rest[i+len("<tool_call>"):]
		body := strings.TrimSpace(tail)
		// Find the close only after the balanced JSON object. A literal
		// "</tool_call>" in an HTML/file argument is not the delimiter.
		if raw, end, err := scanJSONValue(body); err == nil {
			after := strings.TrimLeft(body[end:], " \t\r\n")
			if strings.HasPrefix(after, "</tool_call>") {
				rc, err := p.callFromJSON(string(raw), "hermes")
				if err != nil {
					return nil, "", "hermes", true, err
				}
				raws = append(raws, rc)
				rest = before + after[len("</tool_call>"):]
				continue
			}
			first, _ := utf8.DecodeRuneInString(after)
			plainTail := unicode.IsLetter(first) && !strings.ContainsAny(after, "<>{}[]()\"`")
			if p.opts.Repair && (after == "" || plainTail) {
				rc, err := p.callFromJSON(string(raw), "hermes")
				if err != nil {
					return nil, "", "hermes", true, err
				}
				raws = append(raws, rc)
				p.repair("closed missing </tool_call> (truncated reply, JSON complete)")
				rest = before + body[end:]
				break
			}
			return nil, "", "hermes", true, &Error{Kind: ErrUnterminated, Format: "hermes", Message: "complete JSON followed by invalid or missing tool-call closing marker"}
		}
		// Bounded repair for an object missing braces but with an actual
		// closing tag; no arbitrary tail or second call is discarded.
		if j := strings.Index(tail, "</tool_call>"); j >= 0 {
			rc, err := p.callFromJSON(tail[:j], "hermes")
			if err != nil {
				return nil, "", "hermes", true, err
			}
			raws = append(raws, rc)
			rest = before + tail[j+len("</tool_call>"):]
			continue
		}
		// Unclosed trailing block.
		if !p.opts.Repair || body == "" {
			return nil, "", "hermes", true, &Error{Kind: ErrUnterminated, Format: "hermes", Message: "unterminated <tool_call> block (truncated reply? increase max_tokens)"}
		}
		if _, _, err := repairJSON(body, true); err != nil {
			return nil, "", "hermes", true, &Error{Kind: ErrUnterminated, Format: "hermes", Message: "unterminated <tool_call> block, JSON truncated mid-value (increase max_tokens)"}
		}
		rc, err := p.callFromJSON(body, "hermes")
		if err != nil {
			return nil, "", "hermes", true, err
		}
		raws = append(raws, rc)
		p.repair("closed missing </tool_call> (truncated reply)")
		rest = before
		break
	}
	return raws, strings.TrimSpace(rest), "hermes", true, nil
}

func (p *parser) extractGLM(content string) ([]rawCall, string, string, bool, error) {
	var raws []rawCall
	rest := content
	for {
		i := strings.Index(rest, "<tool_call>")
		if i < 0 {
			break
		}
		before, tail := rest[:i], rest[i+len("<tool_call>"):]
		body, after, closed := tail, "", false
		if j := strings.Index(tail, "</tool_call>"); j >= 0 {
			body, after, closed = tail[:j], tail[j+len("</tool_call>"):], true
		}
		keyStart := strings.Index(body, "<arg_key>")
		if keyStart < 0 {
			return nil, "", "glm", true, &Error{Kind: ErrUnterminated, Format: "glm", Message: "tool block missing argument marker"}
		}
		name := strings.TrimSpace(body[:keyStart])
		args := map[string]any{}
		last := 0
		for _, kv := range argKeyRe.FindAllStringSubmatchIndex(body, -1) {
			args[strings.TrimSpace(body[kv[2]:kv[3]])] = typedValue(body[kv[4]:kv[5]])
			last = kv[1]
		}
		if !closed {
			// Salvage only when every arg pair is complete and
			// nothing but whitespace follows the last one.
			if !p.opts.Repair || len(args) == 0 || strings.TrimSpace(body[last:]) != "" {
				return nil, "", "glm", true, &Error{Kind: ErrUnterminated, Format: "glm", Message: "unterminated <tool_call> block (truncated reply? increase max_tokens)"}
			}
			p.repair("closed missing </tool_call> (truncated reply, arg pairs complete)")
		}
		raw, _ := json.Marshal(args)
		raws = append(raws, rawCall{name: name, args: raw})
		rest = before + after
		if !closed {
			break
		}
	}
	return raws, strings.TrimSpace(rest), "glm", true, nil
}

// typedValue: JSON if it parses as JSON, else the literal string.
// (XML parameter bodies are untyped; schema coercion runs later.)
func typedValue(s string) any {
	s = strings.TrimSpace(s)
	var v any
	if json.Unmarshal([]byte(s), &v) == nil {
		return v
	}
	return s
}

var (
	functionOpenRe  = regexp.MustCompile(`^<function=([A-Za-z0-9_.\-]+)>`)
	parameterOpenRe = regexp.MustCompile(`^<parameter=([A-Za-z0-9_.\-]+)>`)
)

// parseCoderParams parses <parameter=k>v</parameter> pairs. Text
// between pairs must be whitespace. An unclosed final parameter is
// salvaged only when allowUnclosedLast (its value is bounded by
// </function>); at end-of-reply the value itself may be truncated,
// so it is reported incomplete instead of guessed.
func parseCoderParams(body string, allowUnclosedLast bool) (args map[string]any, complete, salvaged bool) {
	args = map[string]any{}
	rest := body
	for {
		rest = strings.TrimSpace(rest)
		if rest == "" {
			return args, true, salvaged
		}
		m := parameterOpenRe.FindStringSubmatchIndex(rest)
		if m == nil {
			return args, false, salvaged
		}
		name, tail := rest[m[2]:m[3]], rest[m[1]:]
		if j := strings.Index(tail, "</parameter>"); j >= 0 {
			args[name] = typedValue(tail[:j])
			rest = tail[j+len("</parameter>"):]
			continue
		}
		if !allowUnclosedLast {
			return args, false, salvaged
		}
		args[name] = typedValue(tail)
		return args, true, true
	}
}

// extractFunctionXML: Qwen-Coder <function=name><parameter=k>v
// </parameter></function> and Llama <function=name>{json}</function>.
// Truncated closing markup is salvaged under Repair (reported)
// only when the payload is provably complete: every parameter
// closed, an unclosed last parameter bounded by </function>, or a
// complete/repairable JSON body. A value cut mid-stream stays a
// typed ErrUnterminated, never a guessed argument.
func (p *parser) extractFunctionXML(content string, coder bool) ([]rawCall, string, string, bool, error) {
	format := "llama-function"
	if coder {
		format = "qwen-coder"
	}
	unterminated := func() ([]rawCall, string, string, bool, error) {
		return nil, "", format, true, &Error{Kind: ErrUnterminated, Format: format, Message: "unterminated <function=...> block (truncated reply? increase max_tokens)"}
	}
	var raws []rawCall
	rest := content
	for {
		i := strings.Index(rest, "<function=")
		if i < 0 {
			break
		}
		before, tail := rest[:i], rest[i:]
		m := functionOpenRe.FindStringSubmatchIndex(tail)
		if m == nil {
			return unterminated()
		}
		name, body := tail[m[2]:m[3]], tail[m[1]:]
		after, closed := "", false
		if j := strings.Index(body, "</function>"); j >= 0 {
			body, after, closed = body[:j], body[j+len("</function>"):], true
		}
		if coder {
			args, complete, salvaged := parseCoderParams(body, closed)
			if !complete || (!closed && len(args) == 0) {
				return unterminated()
			}
			if salvaged {
				if !p.opts.Repair {
					return unterminated()
				}
				p.repair("closed missing </parameter> before </function> (truncated reply)")
			}
			if !closed {
				if !p.opts.Repair {
					return unterminated()
				}
				p.repair("closed missing </function> (truncated reply, parameters complete)")
			}
			raw, _ := json.Marshal(args)
			raws = append(raws, rawCall{name: name, args: raw})
		} else {
			body = strings.TrimSpace(body)
			if body == "" && closed {
				body = "{}"
			}
			if !closed {
				if !p.opts.Repair || body == "" {
					return unterminated()
				}
				if raw, end, err := scanJSONValue(body); err == nil && strings.TrimSpace(body[end:]) == "" {
					body = string(raw)
				} else if _, _, err := repairJSON(body, true); err != nil {
					return unterminated()
				}
				p.repair("closed missing </function> (truncated reply, JSON complete)")
			}
			raws = append(raws, rawCall{name: name, args: json.RawMessage(body)})
		}
		rest = before + after
		if !closed {
			break
		}
	}
	return raws, strings.TrimSpace(rest), format, true, nil
}

// trailingPartialMarker returns the marker a reply ends in the
// middle of ("...<tool_ca"), requiring at least 4 bytes so prose
// ending in "<" or "[TO" is not treated as a truncated call.
func trailingPartialMarker(content string) string {
	s := strings.TrimSpace(content)
	for _, m := range partialMarkers {
		for k := 4; k < len(m) && k <= len(s); k++ {
			if strings.HasSuffix(s, m[:k]) {
				return m
			}
		}
	}
	return ""
}

func (p *parser) extractMistral(content string) ([]rawCall, string, string, bool, error) {
	if m := mistralArgsRe.FindStringSubmatch(content); m != nil {
		// [TOOL_CALLS]name[ARGS]{...} possibly repeated; JSON object
		// may be followed by another [TOOL_CALLS] block.
		var raws []rawCall
		rest := content
		for {
			mm := mistralArgsRe.FindStringSubmatchIndex(rest)
			if mm == nil {
				break
			}
			name := rest[mm[2]:mm[3]]
			obj, end, err := scanJSONValue(rest[mm[4]:])
			if err != nil {
				return nil, "", "mistral-args", true, &Error{Kind: ErrInvalidJSON, Format: "mistral-args", Tool: name, Message: err.Error()}
			}
			raws = append(raws, rawCall{name: name, args: obj})
			rest = rest[:mm[0]] + rest[mm[4]+end:]
		}
		return raws, strings.TrimSpace(rest), "mistral-args", true, nil
	}
	i := strings.Index(content, "[TOOL_CALLS]")
	tail := strings.TrimSpace(content[i+len("[TOOL_CALLS]"):])
	raw, end, err := scanJSONValue(tail)
	if err != nil {
		return nil, "", "mistral", true, &Error{Kind: ErrInvalidJSON, Format: "mistral", Message: err.Error()}
	}
	raws, err := p.callsFromJSONValue(raw, "mistral")
	if err != nil {
		return nil, "", "mistral", true, err
	}
	rest := strings.TrimSpace(content[:i] + tail[end:])
	return raws, rest, "mistral", true, nil
}

func (p *parser) extractGranite(content string) ([]rawCall, string, string, bool, error) {
	i := strings.Index(content, "<|tool_call|>")
	tail := strings.TrimSpace(content[i+len("<|tool_call|>"):])
	raw, end, err := scanJSONValue(tail)
	if err != nil {
		return nil, "", "granite", true, &Error{Kind: ErrInvalidJSON, Format: "granite", Message: err.Error()}
	}
	raws, err := p.callsFromJSONValue(raw, "granite")
	if err != nil {
		return nil, "", "granite", true, err
	}
	return raws, strings.TrimSpace(content[:i] + tail[end:]), "granite", true, nil
}

// callsFromJSONValue: array of call objects, or one call object.
func (p *parser) callsFromJSONValue(raw json.RawMessage, format string) ([]rawCall, error) {
	fixed, notes, err := repairJSON(string(raw), p.opts.Repair)
	if err != nil {
		return nil, &Error{Kind: ErrInvalidJSON, Format: format, Message: err.Error()}
	}
	p.repairs = append(p.repairs, notes...)
	var arr []json.RawMessage
	if json.Unmarshal(fixed, &arr) == nil {
		if len(arr) == 0 {
			return nil, &Error{Kind: ErrEmpty, Format: format, Message: "empty tool call array"}
		}
		var raws []rawCall
		for _, item := range arr {
			rc, err := p.callFromJSON(string(item), format)
			if err != nil {
				return nil, err
			}
			raws = append(raws, rc)
		}
		return raws, nil
	}
	rc, err := p.callFromJSON(string(fixed), format)
	if err != nil {
		return nil, err
	}
	return []rawCall{rc}, nil
}

func (p *parser) extractGemma(content string) ([]rawCall, string, string, bool, error) {
	var raws []rawCall
	for _, blk := range gemmaRe.FindAllStringSubmatch(content, -1) {
		args, err := parseLooseObject(blk[2])
		if err != nil {
			return nil, "", "gemma", true, &Error{Kind: ErrInvalidArgs, Format: "gemma", Tool: blk[1], Message: err.Error()}
		}
		raw, _ := json.Marshal(args)
		raws = append(raws, rawCall{name: blk[1], args: raw})
	}
	if len(raws) == 0 {
		return nil, "", "gemma", true, &Error{Kind: ErrUnterminated, Format: "gemma", Message: "malformed <start_function_call> block"}
	}
	return raws, stripBlocks(content, gemmaRe), "gemma", true, nil
}

func (p *parser) extractInvoke(content string) ([]rawCall, string, string, bool, error) {
	var raws []rawCall
	for _, blk := range invokeRe.FindAllStringSubmatch(content, -1) {
		args := map[string]any{}
		for _, pm := range invokeParRe.FindAllStringSubmatch(blk[2], -1) {
			args[pm[1]] = typedValue(pm[2])
		}
		raw, _ := json.Marshal(args)
		raws = append(raws, rawCall{name: blk[1], args: raw})
	}
	if len(raws) == 0 {
		return nil, "", "invoke", true, &Error{Kind: ErrUnterminated, Format: "invoke", Message: "malformed <function_calls> block"}
	}
	rest := regexp.MustCompile(`(?s)<function_calls>.*?</function_calls>`).ReplaceAllString(content, "")
	return raws, strings.TrimSpace(rest), "invoke", true, nil
}

func (p *parser) extractDSML(content string) ([]rawCall, string, string, bool, error) {
	var raws []rawCall
	for _, blk := range dsmlInvokeRe.FindAllStringSubmatch(content, -1) {
		args := map[string]any{}
		for _, pm := range dsmlParRe.FindAllStringSubmatch(blk[2], -1) {
			if pm[2] == "true" {
				args[pm[1]] = pm[3]
			} else {
				args[pm[1]] = typedValue(pm[3])
			}
		}
		raw, _ := json.Marshal(args)
		raws = append(raws, rawCall{name: blk[1], args: raw})
	}
	if len(raws) == 0 {
		return nil, "", "deepseek-dsml", true, &Error{Kind: ErrUnterminated, Format: "deepseek-dsml", Message: "malformed DSML function_calls block"}
	}
	rest := regexp.MustCompile(`(?s)<｜DSML｜function_calls>.*?</｜DSML｜function_calls>`).ReplaceAllString(content, "")
	return raws, strings.TrimSpace(rest), "deepseek-dsml", true, nil
}

func (p *parser) extractDeepSeekTokens(content string) ([]rawCall, string, string, bool, error) {
	var raws []rawCall
	for _, blk := range dsCallRe.FindAllStringSubmatch(content, -1) {
		body := strings.TrimSpace(blk[2])
		body = strings.TrimPrefix(body, "```json")
		body = strings.TrimPrefix(body, "```")
		body = strings.TrimSuffix(strings.TrimSpace(body), "```")
		body = strings.TrimSpace(body)
		if body == "" {
			body = "{}"
		}
		raws = append(raws, rawCall{name: blk[1], args: json.RawMessage(body)})
	}
	if len(raws) == 0 {
		return nil, "", "deepseek-tokens", true, &Error{Kind: ErrUnterminated, Format: "deepseek-tokens", Message: "malformed tool▁call block"}
	}
	rest := dsCallRe.ReplaceAllString(content, "")
	rest = strings.ReplaceAll(rest, "<｜tool▁calls▁begin｜>", "")
	rest = strings.ReplaceAll(rest, "<｜tool▁calls▁end｜>", "")
	return raws, strings.TrimSpace(rest), "deepseek-tokens", true, nil
}

func (p *parser) extractPythonTag(content string) ([]rawCall, string, string, bool, error) {
	i := strings.Index(content, "<|python_tag|>")
	tail := strings.TrimSpace(content[i+len("<|python_tag|>"):])
	// Llama also emits a bare JSON object after the tag.
	if strings.HasPrefix(tail, "{") {
		raw, end, err := scanJSONValue(tail)
		if err != nil {
			return nil, "", "llama-python-tag", true, &Error{Kind: ErrInvalidJSON, Format: "llama-python-tag", Message: err.Error()}
		}
		rc, err := p.callFromJSON(string(raw), "llama-python-tag")
		if err != nil {
			return nil, "", "llama-python-tag", true, err
		}
		return []rawCall{rc}, strings.TrimSpace(content[:i] + tail[end:]), "llama-python-tag", true, nil
	}
	raws, consumed, err := p.parsePythonic(tail)
	if err != nil {
		return nil, "", "llama-python-tag", true, err
	}
	return raws, strings.TrimSpace(content[:i] + tail[consumed:]), "llama-python-tag", true, nil
}

// extractBare: whole-reply JSON shapes and pythonic calls to declared
// tools only. Anything else is prose.
func (p *parser) extractBare(content string) ([]rawCall, string, string, bool, error) {
	s := strings.TrimSpace(content)
	fenced := false
	if strings.HasPrefix(s, "```") {
		lines := strings.Split(s, "\n")
		if len(lines) >= 2 && strings.HasPrefix(strings.TrimSpace(lines[len(lines)-1]), "```") {
			s = strings.TrimSpace(strings.Join(lines[1:len(lines)-1], "\n"))
			fenced = true
		}
	}
	if strings.HasPrefix(s, "{") || strings.HasPrefix(s, "[") {
		if raw, end, err := scanJSONValue(s); err == nil && strings.TrimSpace(s[end:]) == "" {
			// {"tool_calls":[...]}
			var probe map[string]json.RawMessage
			if json.Unmarshal(raw, &probe) == nil {
				if _, has := probe["tool_calls"]; has {
					var wrap struct {
						ToolCalls []json.RawMessage `json:"tool_calls"`
					}
					if err := json.Unmarshal(raw, &wrap); err != nil {
						return nil, "", "bare-json", true, &Error{Kind: ErrInvalidJSON, Format: "bare-json", Message: err.Error()}
					}
					if len(wrap.ToolCalls) == 0 {
						return nil, "", "bare-json", true, &Error{Kind: ErrEmpty, Format: "bare-json", Message: "tool_calls is empty"}
					}
					var raws []rawCall
					for _, item := range wrap.ToolCalls {
						rc, err := p.callFromJSON(string(item), "bare-json")
						if err != nil {
							return nil, "", "bare-json", true, err
						}
						raws = append(raws, rc)
					}
					return raws, "", "bare-json", true, nil
				}
				// {"name":...,"arguments"|"parameters":...} — only an
				// attempt if the name is declared; otherwise it is a
				// normal JSON answer that happens to have those keys.
				if rc, err := p.callFromJSON(string(raw), "bare-json"); err == nil {
					if _, known := p.tools[rc.name]; known {
						return []rawCall{rc}, "", "bare-json", true, nil
					}
				}
				return nil, content, "", false, nil
			}
			// Bare array: attempt only if every element is call-shaped.
			var arr []json.RawMessage
			if json.Unmarshal(raw, &arr) == nil && len(arr) > 0 {
				var raws []rawCall
				for _, item := range arr {
					var keys map[string]json.RawMessage
					if json.Unmarshal(item, &keys) != nil {
						return nil, content, "", false, nil
					}
					_, hasArgs := keys["arguments"]
					_, hasParams := keys["parameters"]
					_, hasFn := keys["function"]
					if !hasArgs && !hasParams && !hasFn {
						return nil, content, "", false, nil
					}
					rc, err := p.callFromJSON(string(item), "bare-json")
					if err != nil {
						return nil, content, "", false, nil
					}
					raws = append(raws, rc)
				}
				return raws, "", "bare-json", true, nil
			}
			// Not valid JSON: may still be pythonic [name(args)].
			if raws, consumed, err := p.parsePythonic(s); err == nil && len(raws) > 0 && strings.TrimSpace(s[consumed:]) == "" {
				return raws, "", "pythonic", true, nil
			}
			return nil, content, "", false, nil
		}
		if fenced {
			// Fenced but unparseable JSON-ish: prose, not a call.
			return nil, content, "", false, nil
		}
	}
	// Bare name{json} / name({json}): small models emit this whole
	// reply shape (observed live: get_weather{"city":"Valencia"}).
	// Declared tools only, whole reply only, arguments still
	// schema-validated downstream — prose mentioning a tool is not
	// a call.
	if rc, ok := p.extractBareNameJSON(s); ok {
		return []rawCall{rc}, "", "bare-name-json", true, nil
	}
	// Embedded pseudo-call in prose/code fence, e.g.
	// list_files({"path":"."}) — declared tools only, JSON object
	// arguments, schema-validated downstream.
	for name := range p.tools {
		idx := strings.Index(s, name+"(")
		if idx < 0 {
			continue
		}
		if rc, ok := p.extractBareNameJSON(s[idx:]); ok {
			p.repairs = append(p.repairs, "extracted embedded pseudo tool call "+name+"({...})")
			return []rawCall{rc}, "", "embedded-pseudo", true, nil
		}
		// Trailing prose after the call: trim to the closing paren.
		rest := s[idx+len(name)+1:]
		if j := strings.Index(rest, "{"); j >= 0 {
			if raw, end, err := scanJSONValue(rest[j:]); err == nil {
				if fixed, notes, err := repairJSON(string(raw), p.opts.Repair); err == nil {
					p.repairs = append(p.repairs, notes...)
					p.repairs = append(p.repairs, "extracted embedded pseudo tool call "+name+"({...})")
					_ = end
					return []rawCall{{name: name, args: fixed}}, "", "embedded-pseudo", true, nil
				}
			}
		}
	}
	// Pythonic: [name(args), ...] or name(args), declared tools only.
	if raws, consumed, err := p.parsePythonic(s); err == nil && len(raws) > 0 && strings.TrimSpace(s[consumed:]) == "" {
		return raws, "", "pythonic", true, nil
	}
	return nil, content, "", false, nil
}

// extractBareNameJSON matches a whole reply of the form
// name{...} or name({...}) for a declared tool.
func (p *parser) extractBareNameJSON(s string) (rawCall, bool) {
	names := make([]string, 0, len(p.tools))
	for name := range p.tools {
		names = append(names, name)
	}
	sort.Slice(names, func(i, j int) bool { return len(names[i]) > len(names[j]) })
	for _, name := range names {
		rest, ok := strings.CutPrefix(s, name)
		if !ok {
			continue
		}
		rest = strings.TrimSpace(rest)
		paren := false
		if strings.HasPrefix(rest, "(") {
			paren = true
			rest = strings.TrimSpace(rest[1:])
		}
		if !strings.HasPrefix(rest, "{") {
			continue
		}
		raw, end, err := scanJSONValue(rest)
		if err != nil {
			continue
		}
		tail := strings.TrimSpace(rest[end:])
		if paren {
			if tail != ")" {
				continue
			}
		} else if tail != "" {
			continue
		}
		fixed, notes, err := repairJSON(string(raw), p.opts.Repair)
		if err != nil {
			continue
		}
		p.repairs = append(p.repairs, notes...)
		return rawCall{name: name, args: fixed}, true
	}
	return rawCall{}, false
}

// scanJSONValue returns the first JSON value and its length. When the
// strict decode fails it falls back to a bracket-balanced scan so the
// bounded repairs (trailing commas, single quotes) can still apply to
// exactly that span, even with prose after it.
func scanJSONValue(s string) (json.RawMessage, int, error) {
	dec := json.NewDecoder(strings.NewReader(s))
	var raw json.RawMessage
	if err := dec.Decode(&raw); err == nil {
		return raw, int(dec.InputOffset()), nil
	}
	if end := balancedEnd(s); end > 0 {
		return json.RawMessage(s[:end]), end, nil
	}
	return nil, 0, fmt.Errorf("invalid JSON: %s", truncate(s, 120))
}

// balancedEnd returns the end offset of the bracket-balanced span
// starting at s[0] ({ or [), honouring both quote styles, or 0.
func balancedEnd(s string) int {
	if len(s) == 0 || (s[0] != '{' && s[0] != '[') {
		return 0
	}
	depth := 0
	var quote byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		if quote != 0 {
			if c == '\\' {
				i++
			} else if c == quote {
				quote = 0
			}
			continue
		}
		switch c {
		case '"', '\'':
			quote = c
		case '{', '[':
			depth++
		case '}', ']':
			depth--
			if depth == 0 {
				return i + 1
			}
			if depth < 0 {
				return 0
			}
		}
	}
	return 0
}
