package toolcall

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// Pythonic calls (Llama 3.1/3.2, xLAM): [name(k=v, ...), ...] or a
// single name(...). Values: strings ('..' or ".."), numbers, booleans
// (True/False/true/false), None/null, lists, tuples, dicts.
// Positional args map onto the schema's "required" order; if there is
// no required list they are an error rather than a guess.
func (p *parser) parsePythonic(s string) ([]rawCall, int, error) {
	lex := &lexer{s: s}
	lex.skipSpace()
	var raws []rawCall
	bracketed := false
	if lex.peek() == '[' {
		// Could be a JSON array; only pythonic if it starts with a
		// declared tool name followed by '('.
		save := lex.i
		lex.i++
		lex.skipSpace()
		name := lex.ident()
		lex.skipSpace()
		if _, known := p.tools[name]; !known || lex.peek() != '(' {
			lex.i = save
			return nil, 0, fmt.Errorf("not pythonic")
		}
		lex.i = save + 1
		bracketed = true
	}
	for {
		lex.skipSpace()
		name := lex.ident()
		if name == "" {
			return nil, 0, fmt.Errorf("expected tool name at %d", lex.i)
		}
		if _, known := p.tools[name]; !known {
			return nil, 0, fmt.Errorf("unknown tool %q in pythonic call", name)
		}
		lex.skipSpace()
		if lex.peek() != '(' {
			return nil, 0, fmt.Errorf("expected '(' after %s", name)
		}
		lex.i++
		args, err := p.parsePyArgs(lex, name)
		if err != nil {
			return nil, 0, err
		}
		raw, _ := json.Marshal(args)
		raws = append(raws, rawCall{name: name, args: raw})
		lex.skipSpace()
		if bracketed {
			if lex.peek() == ',' {
				lex.i++
				lex.skipSpace()
				if lex.peek() == ']' { // trailing comma
					lex.i++
					break
				}
				continue
			}
			if lex.peek() == ']' {
				lex.i++
				break
			}
			return nil, 0, fmt.Errorf("expected ',' or ']' in pythonic call list")
		}
		break
	}
	return raws, lex.i, nil
}

func (p *parser) parsePyArgs(lex *lexer, tool string) (map[string]any, error) {
	args := map[string]any{}
	var positional []any
	lex.skipSpace()
	if lex.peek() == ')' {
		lex.i++
		return args, nil
	}
	for {
		lex.skipSpace()
		save := lex.i
		if key := lex.ident(); key != "" {
			lex.skipSpace()
			if lex.peek() == '=' && lex.peekAt(1) != '=' {
				lex.i++
				v, err := lex.value()
				if err != nil {
					return nil, err
				}
				if _, dup := args[key]; dup {
					return nil, fmt.Errorf("duplicate argument %q for %s", key, tool)
				}
				args[key] = v
			} else {
				lex.i = save
				v, err := lex.value()
				if err != nil {
					return nil, err
				}
				positional = append(positional, v)
			}
		} else {
			v, err := lex.value()
			if err != nil {
				return nil, err
			}
			positional = append(positional, v)
		}
		lex.skipSpace()
		if lex.peek() == ',' {
			lex.i++
			lex.skipSpace()
			if lex.peek() == ')' {
				lex.i++
				break
			}
			continue
		}
		if lex.peek() == ')' {
			lex.i++
			break
		}
		return nil, fmt.Errorf("expected ',' or ')' in %s(...) at %d", tool, lex.i)
	}
	if len(positional) > 0 {
		required := requiredProps(p.tools[tool].Parameters)
		if len(positional) > len(required) {
			return nil, fmt.Errorf("%s: %d positional arguments but schema declares %d required properties; use keyword arguments", tool, len(positional), len(required))
		}
		for i, v := range positional {
			if _, dup := args[required[i]]; dup {
				return nil, fmt.Errorf("argument %q given both positionally and by keyword", required[i])
			}
			args[required[i]] = v
		}
	}
	return args, nil
}

func requiredProps(schema json.RawMessage) []string {
	var s struct {
		Required []string `json:"required"`
	}
	_ = json.Unmarshal(schema, &s)
	return s.Required
}

type lexer struct {
	s string
	i int
}

func (l *lexer) peek() byte {
	if l.i < len(l.s) {
		return l.s[l.i]
	}
	return 0
}

func (l *lexer) peekAt(n int) byte {
	if l.i+n < len(l.s) {
		return l.s[l.i+n]
	}
	return 0
}

func (l *lexer) skipSpace() {
	for l.i < len(l.s) && (l.s[l.i] == ' ' || l.s[l.i] == '\t' || l.s[l.i] == '\n' || l.s[l.i] == '\r') {
		l.i++
	}
}

func (l *lexer) ident() string {
	start := l.i
	for l.i < len(l.s) && (isIdentByte(l.s[l.i]) || l.s[l.i] == '.' || l.s[l.i] == '-') {
		l.i++
	}
	if l.i == start {
		return ""
	}
	return l.s[start:l.i]
}

func (l *lexer) value() (any, error) {
	l.skipSpace()
	switch c := l.peek(); {
	case c == '"' || c == '\'':
		return l.quoted()
	case c == '[' || c == '(':
		close := byte(']')
		if c == '(' {
			close = ')'
		}
		l.i++
		var out []any
		l.skipSpace()
		if l.peek() == close {
			l.i++
			return []any{}, nil
		}
		for {
			v, err := l.value()
			if err != nil {
				return nil, err
			}
			out = append(out, v)
			l.skipSpace()
			if l.peek() == ',' {
				l.i++
				l.skipSpace()
				if l.peek() == close {
					l.i++
					return out, nil
				}
				continue
			}
			if l.peek() == close {
				l.i++
				return out, nil
			}
			return nil, fmt.Errorf("expected ',' or %q in list at %d", close, l.i)
		}
	case c == '{':
		l.i++
		out := map[string]any{}
		l.skipSpace()
		if l.peek() == '}' {
			l.i++
			return out, nil
		}
		for {
			l.skipSpace()
			var key string
			if l.peek() == '"' || l.peek() == '\'' {
				k, err := l.quoted()
				if err != nil {
					return nil, err
				}
				key = k
			} else {
				key = l.ident()
				if key == "" {
					return nil, fmt.Errorf("expected dict key at %d", l.i)
				}
			}
			l.skipSpace()
			if l.peek() != ':' && l.peek() != '=' {
				return nil, fmt.Errorf("expected ':' in dict at %d", l.i)
			}
			l.i++
			v, err := l.value()
			if err != nil {
				return nil, err
			}
			out[key] = v
			l.skipSpace()
			if l.peek() == ',' {
				l.i++
				l.skipSpace()
				if l.peek() == '}' {
					l.i++
					return out, nil
				}
				continue
			}
			if l.peek() == '}' {
				l.i++
				return out, nil
			}
			return nil, fmt.Errorf("expected ',' or '}' in dict at %d", l.i)
		}
	case c == '-' || (c >= '0' && c <= '9'):
		start := l.i
		if c == '-' {
			l.i++
		}
		for l.i < len(l.s) && strings.ContainsRune("0123456789.eE+-", rune(l.s[l.i])) {
			// stop +- unless exponent
			if (l.s[l.i] == '+' || l.s[l.i] == '-') && !(l.i > start && (l.s[l.i-1] == 'e' || l.s[l.i-1] == 'E')) {
				break
			}
			l.i++
		}
		text := l.s[start:l.i]
		if n, err := strconv.ParseInt(text, 10, 64); err == nil {
			return float64(n), nil
		}
		if f, err := strconv.ParseFloat(text, 64); err == nil {
			return f, nil
		}
		return nil, fmt.Errorf("invalid number %q", text)
	default:
		word := l.ident()
		switch word {
		case "True", "true":
			return true, nil
		case "False", "false":
			return false, nil
		case "None", "null":
			return nil, nil
		}
		if word != "" {
			// Bare word value (some templates emit unquoted enums).
			return word, nil
		}
		return nil, fmt.Errorf("unexpected character %q at %d", string(c), l.i)
	}
}

func (l *lexer) quoted() (string, error) {
	quote := l.s[l.i]
	l.i++
	var b strings.Builder
	for l.i < len(l.s) {
		c := l.s[l.i]
		if c == '\\' && l.i+1 < len(l.s) {
			n := l.s[l.i+1]
			switch n {
			case 'n':
				b.WriteByte('\n')
			case 't':
				b.WriteByte('\t')
			case 'r':
				b.WriteByte('\r')
			case 'u':
				if l.i+5 < len(l.s) {
					if code, err := strconv.ParseInt(l.s[l.i+2:l.i+6], 16, 32); err == nil {
						b.WriteRune(rune(code))
						l.i += 4
					} else {
						b.WriteString(l.s[l.i : l.i+2])
					}
				} else {
					b.WriteString(l.s[l.i : l.i+2])
				}
			default:
				b.WriteByte(n)
			}
			l.i += 2
			continue
		}
		if c == quote {
			l.i++
			return b.String(), nil
		}
		b.WriteByte(c)
		l.i++
	}
	return "", fmt.Errorf("unterminated string")
}

// parseLooseObject parses Gemma's {key:<escape>val<escape>,n:1,...}.
func parseLooseObject(s string) (map[string]any, error) {
	s = strings.TrimSpace(s)
	if !strings.HasPrefix(s, "{") || !strings.HasSuffix(s, "}") {
		return nil, fmt.Errorf("expected {...} argument object")
	}
	inner := strings.TrimSpace(s[1 : len(s)-1])
	out := map[string]any{}
	if inner == "" {
		return out, nil
	}
	for _, part := range splitTopLevel(inner) {
		kv := strings.SplitN(part, ":", 2)
		if len(kv) != 2 {
			return nil, fmt.Errorf("malformed argument %q", truncate(part, 60))
		}
		key := strings.Trim(strings.TrimSpace(kv[0]), `"'`)
		out[key] = looseValue(strings.TrimSpace(kv[1]))
	}
	return out, nil
}

func looseValue(s string) any {
	if strings.HasPrefix(s, "<escape>") && strings.HasSuffix(s, "<escape>") {
		return strings.TrimSuffix(strings.TrimPrefix(s, "<escape>"), "<escape>")
	}
	if strings.HasPrefix(s, "{") {
		if obj, err := parseLooseObject(s); err == nil {
			return obj
		}
	}
	if strings.HasPrefix(s, "[") && strings.HasSuffix(s, "]") {
		inner := strings.TrimSpace(s[1 : len(s)-1])
		if inner == "" {
			return []any{}
		}
		var out []any
		for _, part := range splitTopLevel(inner) {
			out = append(out, looseValue(strings.TrimSpace(part)))
		}
		return out
	}
	return typedValue(s)
}

// splitTopLevel splits on commas outside {}, [], <escape>...</escape>
// and quotes.
func splitTopLevel(s string) []string {
	var parts []string
	depth := 0
	inEscape := false
	var quote byte
	start := 0
	for i := 0; i < len(s); i++ {
		if strings.HasPrefix(s[i:], "<escape>") {
			inEscape = !inEscape
			i += len("<escape>") - 1
			continue
		}
		if inEscape {
			continue
		}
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
		case ',':
			if depth == 0 {
				parts = append(parts, s[start:i])
				start = i + 1
			}
		}
	}
	parts = append(parts, s[start:])
	return parts
}
