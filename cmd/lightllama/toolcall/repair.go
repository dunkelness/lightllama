package toolcall

import (
	"encoding/json"
	"fmt"
	"strings"
)

// repairJSON applies ONLY the bounded, deterministic repairs listed in
// the package doc, and only when the strict parse already failed.
// Each applied repair is named so the caller can log/meter it; a
// repaired call is never presented as a clean native call.
func repairJSON(s string, allow bool) (json.RawMessage, []string, error) {
	s = strings.TrimSpace(s)
	// Markdown fence around the whole value.
	if strings.HasPrefix(s, "```") {
		lines := strings.Split(s, "\n")
		if len(lines) >= 2 {
			s = strings.TrimSpace(strings.Join(lines[1:], "\n"))
			s = strings.TrimSpace(strings.TrimSuffix(s, "```"))
		}
	}
	if json.Valid([]byte(s)) {
		return json.RawMessage(s), nil, nil
	}
	if !allow {
		var v any
		err := json.Unmarshal([]byte(s), &v)
		return nil, nil, err
	}
	var notes []string
	cur := s
	steps := []struct {
		name string
		fn   func(string) string
	}{
		{"removed trailing commas", stripTrailingCommas},
		{"python literals True/False/None", pythonLiterals},
		{"single-quoted strings", singleToDoubleQuotes},
		{"closed missing trailing brace/bracket", closeMissing},
	}
	for _, st := range steps {
		next := st.fn(cur)
		if next != cur {
			notes = append(notes, st.name)
			cur = next
			if json.Valid([]byte(cur)) {
				return json.RawMessage(cur), notes, nil
			}
		}
	}
	// One combined retry: earlier steps may only help together.
	if json.Valid([]byte(cur)) {
		return json.RawMessage(cur), notes, nil
	}
	var v any
	if err := json.Unmarshal([]byte(cur), &v); err != nil {
		return nil, notes, fmt.Errorf("invalid JSON after bounded repairs (%s): %w", strings.Join(notes, ", "), err)
	}
	return json.RawMessage(cur), notes, nil
}

// rejectDuplicateJSONKeys prevents last-key-wins from silently
// changing paths, commands or other arguments. json.Valid above
// established syntax; traverse tokens without materializing values.
func rejectDuplicateJSONKeys(raw json.RawMessage) error {
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.UseNumber()
	var read func(int) error
	read = func(depth int) error {
		if depth > 128 {
			return fmt.Errorf("tool JSON exceeds nesting limit")
		}
		token, err := dec.Token()
		if err != nil {
			return err
		}
		switch token {
		case json.Delim('{'):
			keys := make(map[string]bool)
			for dec.More() {
				keyToken, err := dec.Token()
				if err != nil {
					return err
				}
				key, ok := keyToken.(string)
				if !ok {
					return fmt.Errorf("invalid JSON object key")
				}
				if keys[key] {
					return fmt.Errorf("duplicate JSON key %q", key)
				}
				keys[key] = true
				if err := read(depth+1); err != nil {
					return err
				}
			}
			_, err = dec.Token()
			return err
		case json.Delim('['):
			for dec.More() {
				if err := read(depth+1); err != nil {
					return err
				}
			}
			_, err = dec.Token()
			return err
		default:
			return nil
		}
	}
	return read(0)
}

// mapOutsideStrings applies fn to the parts of s outside double-quoted
// strings (escapes honoured), leaving string contents byte-identical.
func mapOutsideStrings(s string, fn func(string) string) string {
	var out strings.Builder
	start := 0
	inStr := false
	for i := 0; i < len(s); i++ {
		c := s[i]
		if inStr {
			if c == '\\' {
				i++
			} else if c == '"' {
				inStr = false
				out.WriteString(s[start : i+1])
				start = i + 1
			}
			continue
		}
		if c == '"' {
			out.WriteString(fn(s[start:i]))
			start = i
			inStr = true
		}
	}
	if inStr {
		out.WriteString(s[start:])
	} else {
		out.WriteString(fn(s[start:]))
	}
	return out.String()
}

func stripTrailingCommas(s string) string {
	return mapOutsideStrings(s, func(seg string) string {
		var b strings.Builder
		for i := 0; i < len(seg); i++ {
			if seg[i] == ',' {
				j := i + 1
				for j < len(seg) && (seg[j] == ' ' || seg[j] == '\t' || seg[j] == '\n' || seg[j] == '\r') {
					j++
				}
				if j < len(seg) && (seg[j] == '}' || seg[j] == ']') {
					continue // drop the comma
				}
			}
			b.WriteByte(seg[i])
		}
		return b.String()
	})
}

func pythonLiterals(s string) string {
	return mapOutsideStrings(s, func(seg string) string {
		for _, pair := range [][2]string{{"True", "true"}, {"False", "false"}, {"None", "null"}} {
			seg = replaceWord(seg, pair[0], pair[1])
		}
		return seg
	})
}

func replaceWord(s, from, to string) string {
	var b strings.Builder
	for {
		i := strings.Index(s, from)
		if i < 0 {
			b.WriteString(s)
			return b.String()
		}
		beforeOK := i == 0 || !isIdentByte(s[i-1])
		after := i + len(from)
		afterOK := after >= len(s) || !isIdentByte(s[after])
		b.WriteString(s[:i])
		if beforeOK && afterOK {
			b.WriteString(to)
		} else {
			b.WriteString(from)
		}
		s = s[after:]
	}
}

func isIdentByte(c byte) bool {
	return c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
}

// singleToDoubleQuotes converts '...' strings (with \' and \" escapes)
// to JSON strings. Only runs after strict JSON failed, so apostrophes
// in otherwise-valid JSON prose are never touched.
func singleToDoubleQuotes(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '"': // copy double-quoted string verbatim
			j := i + 1
			for j < len(s) {
				if s[j] == '\\' {
					// A partial generation can end on the escape byte.
					// Never slice past EOF or invent the missing character.
					if j+1 >= len(s) {
						return s
					}
					j += 2
					continue
				}
				if s[j] == '"' {
					j++
					break
				}
				j++
			}
			b.WriteString(s[i:j])
			i = j - 1
		case '\'':
			var content strings.Builder
			j := i + 1
			closed := false
			for j < len(s) {
				if s[j] == '\\' && j+1 < len(s) {
					if s[j+1] == '\'' {
						content.WriteByte('\'')
					} else {
						content.WriteString(s[j : j+2])
					}
					j += 2
					continue
				}
				if s[j] == '\'' {
					closed = true
					j++
					break
				}
				content.WriteByte(s[j])
				j++
			}
			if !closed {
				return s // give up: not a quoted string
			}
			enc, _ := json.Marshal(content.String())
			b.Write(enc)
			i = j - 1
		default:
			b.WriteByte(s[i])
		}
	}
	return b.String()
}

// closeMissing appends closers for brackets still open at end of input
// (at most 8). It never closes an unterminated string and never
// inserts anything in the middle.
func closeMissing(s string) string {
	var stack []byte
	inStr := false
	for i := 0; i < len(s); i++ {
		c := s[i]
		if inStr {
			if c == '\\' {
				i++
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		switch c {
		case '"':
			inStr = true
		case '{', '[':
			stack = append(stack, c)
		case '}', ']':
			if len(stack) == 0 {
				return s
			}
			stack = stack[:len(stack)-1]
		}
	}
	if inStr || len(stack) == 0 || len(stack) > 8 {
		return s
	}
	// A trailing comma/colon means a value is missing, not a closer.
	trimmed := strings.TrimSpace(s)
	if strings.HasSuffix(trimmed, ",") || strings.HasSuffix(trimmed, ":") {
		return s
	}
	var b strings.Builder
	b.WriteString(s)
	for i := len(stack) - 1; i >= 0; i-- {
		if stack[i] == '{' {
			b.WriteByte('}')
		} else {
			b.WriteByte(']')
		}
	}
	return b.String()
}

// coerceToSchema: schema-directed, value-preserving coercions only:
// "42"->42 for integer/number, "true"->true, and a string containing
// JSON for object/array properties. No rounding, no truncation, no
// dropped keys. Returns notes for each coercion applied.
func coerceToSchema(args, schema json.RawMessage) (json.RawMessage, []string) {
	var v any
	var sch any
	if json.Unmarshal(args, &v) != nil || json.Unmarshal(schema, &sch) != nil {
		return args, nil
	}
	var notes []string
	out := coerceValue(v, sch, "$", &notes)
	if len(notes) == 0 {
		return args, nil
	}
	raw, err := json.Marshal(out)
	if err != nil {
		return args, nil
	}
	return raw, notes
}

func coerceValue(v, sch any, path string, notes *[]string) any {
	s, ok := sch.(map[string]any)
	if !ok {
		return v
	}
	if str, isStr := v.(string); isStr {
		switch s["type"] {
		case "integer", "number":
			var n json.Number
			dec := json.NewDecoder(strings.NewReader(strings.TrimSpace(str)))
			dec.UseNumber()
			if dec.Decode(&n) == nil {
				if f, err := n.Float64(); err == nil {
					if s["type"] == "number" || f == float64(int64(f)) {
						*notes = append(*notes, fmt.Sprintf("coerced %s string %q to number", path, str))
						return f
					}
				}
			}
		case "boolean":
			if str == "true" || str == "false" {
				*notes = append(*notes, fmt.Sprintf("coerced %s string %q to boolean", path, str))
				return str == "true"
			}
		case "object", "array":
			var inner any
			if json.Unmarshal([]byte(str), &inner) == nil {
				*notes = append(*notes, fmt.Sprintf("parsed %s stringified JSON", path))
				return coerceValue(inner, sch, path, notes)
			}
		}
		return v
	}
	switch val := v.(type) {
	case map[string]any:
		props, _ := s["properties"].(map[string]any)
		for k, sub := range props {
			if cur, present := val[k]; present {
				val[k] = coerceValue(cur, sub, path+"."+k, notes)
			}
		}
		return val
	case []any:
		if items, ok := s["items"]; ok {
			for i := range val {
				val[i] = coerceValue(val[i], items, fmt.Sprintf("%s[%d]", path, i), notes)
			}
		}
		return val
	}
	return v
}
