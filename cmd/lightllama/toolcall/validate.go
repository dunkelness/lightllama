package toolcall

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"
)

// ValidateSchema checks the JSON-Schema subset agents actually send:
// type (incl. arrays of types), enum, const, properties, required,
// additionalProperties, min/maxProperties, items, prefixItems,
// contains, min/maxItems, minimum/maximum/exclusive*, min/maxLength,
// pattern, allOf/anyOf/oneOf/not, $ref to local #/... paths.
// Unknown keywords (format, if/then, propertyNames, ...) are ignored
// — a documented limit, not a silently-claimed constraint.
//
// The schema is client-supplied, so validation carries a node
// budget: a self-referential $ref cycle or an exponentially
// branching anyOf over $defs is a validation error, never a
// stack-overflow crash or a CPU hang of the whole server. Legit
// recursive schemas (trees) validate fine: the budget counts
// total node visits, and real values are finite.
var errSchemaBudget = errors.New("schema too complex (validation budget exceeded; cyclic $ref or exponential anyOf/oneOf?)")

const schemaBudget = 100000

func ValidateSchema(value, schema json.RawMessage) error {
	var v, root any
	if err := json.Unmarshal(value, &v); err != nil {
		return fmt.Errorf("invalid JSON: %w", err)
	}
	if err := json.Unmarshal(schema, &root); err != nil {
		return fmt.Errorf("invalid schema: %w", err)
	}
	budget := schemaBudget
	return validateAgainst(v, root, root, "$", &budget)
}

func validateAgainst(v, schema, root any, path string, budget *int) error {
	*budget--
	if *budget < 0 {
		return fmt.Errorf("%s: %w", path, errSchemaBudget)
	}
	s, ok := schema.(map[string]any)
	if !ok {
		if b, isBool := schema.(bool); isBool {
			if !b {
				return fmt.Errorf("%s: not allowed here", path)
			}
			return nil
		}
		return fmt.Errorf("%s: invalid schema (want an object or boolean)", path)
	}
	if ref, ok := s["$ref"].(string); ok {
		target := resolveRef(ref, root)
		if target == nil {
			return fmt.Errorf("%s: unresolvable $ref %q", path, ref)
		}
		if err := validateAgainst(v, target, root, path, budget); err != nil {
			return err
		}
	}
	if all, ok := s["allOf"].([]any); ok {
		for _, sub := range all {
			if err := validateAgainst(v, sub, root, path, budget); err != nil {
				return err
			}
		}
	}
	if anyOf, ok := s["anyOf"].([]any); ok {
		matched := false
		for _, sub := range anyOf {
			err := validateAgainst(v, sub, root, path, budget)
			if errors.Is(err, errSchemaBudget) {
				return err
			}
			if err == nil {
				matched = true
				break
			}
		}
		if !matched {
			return fmt.Errorf("%s: matches none of anyOf", path)
		}
	}
	if oneOf, ok := s["oneOf"].([]any); ok {
		n := 0
		for _, sub := range oneOf {
			err := validateAgainst(v, sub, root, path, budget)
			if errors.Is(err, errSchemaBudget) {
				return err
			}
			if err == nil {
				n++
			}
		}
		if n != 1 {
			return fmt.Errorf("%s: matches %d of oneOf, want exactly 1", path, n)
		}
	}
	if not, ok := s["not"]; ok {
		err := validateAgainst(v, not, root, path, budget)
		if errors.Is(err, errSchemaBudget) {
			return err
		}
		if err == nil {
			return fmt.Errorf("%s: matches forbidden 'not' schema", path)
		}
	}
	if enum, ok := s["enum"].([]any); ok {
		matched := false
		for _, e := range enum {
			if jsonEqual(v, e) {
				matched = true
				break
			}
		}
		if !matched {
			return fmt.Errorf("%s: %v not in enum %v", path, v, enum)
		}
	}
	if c, ok := s["const"]; ok && !jsonEqual(v, c) {
		return fmt.Errorf("%s: %v != const %v", path, v, c)
	}
	if typ, ok := s["type"]; ok {
		if err := checkType(v, typ, path); err != nil {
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
				if err := validateAgainst(val[k], sub, root, path+"."+k, budget); err != nil {
					return err
				}
			} else if hasAdditional {
				if b, isBool := additional.(bool); isBool && !b {
					return fmt.Errorf("%s: additional property %q not allowed", path, k)
				}
				if err := validateAgainst(val[k], additional, root, path+"."+k, budget); err != nil {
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
				if err := validateAgainst(val[i], sub, root, fmt.Sprintf("%s[%d]", path, i), budget); err != nil {
					return err
				}
			}
		}
		if items, ok := s["items"]; ok {
			for i := len(prefix); i < len(val); i++ {
				if err := validateAgainst(val[i], items, root, fmt.Sprintf("%s[%d]", path, i), budget); err != nil {
					return err
				}
			}
		}
		if contains, ok := s["contains"]; ok {
			found := false
			for _, item := range val {
				err := validateAgainst(item, contains, root, path, budget)
				if errors.Is(err, errSchemaBudget) {
					return err
				}
				if err == nil {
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
			if err != nil {
				return fmt.Errorf("%s: invalid pattern %q in schema", path, pat)
			}
			if !re.MatchString(val) {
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

func resolveRef(ref string, root any) any {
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
		if cur, ok = m[part]; !ok {
			return nil
		}
	}
	return cur
}

func checkType(v any, typ any, path string) error {
	known := map[string]bool{"object": true, "array": true, "string": true,
		"boolean": true, "null": true, "number": true, "integer": true}
	switch t := typ.(type) {
	case string:
		if !known[t] {
			return fmt.Errorf("%s: invalid schema type %q", path, t)
		}
		if typeMatches(v, t) {
			return nil
		}
		return fmt.Errorf("%s: want type %s, got %s", path, t, typeName(v))
	case []any:
		for _, e := range t {
			s, ok := e.(string)
			if !ok || !known[s] {
				return fmt.Errorf("%s: invalid schema type %v", path, e)
			}
			if typeMatches(v, s) {
				return nil
			}
		}
		return fmt.Errorf("%s: want one of types %v, got %s", path, t, typeName(v))
	}
	return fmt.Errorf("%s: invalid schema type %v", path, typ)
}

func typeMatches(v any, t string) bool {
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

func typeName(v any) string {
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
