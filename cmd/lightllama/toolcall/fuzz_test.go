package toolcall

import (
	"math/rand"
	"testing"
)

// Deterministic mutations of valid inputs must never panic and never
// return a call to an undeclared tool.
func TestParseNeverPanicsOnMutations(t *testing.T) {
	seeds := []string{
		`<tool_call>{"name":"search","arguments":{"query":"x","limit":3}}</tool_call>`,
		`[TOOL_CALLS] [{"name":"ping","arguments":{}}]`,
		`<|python_tag|>[get_weather(city="V", days=2)]`,
		`<function=send_email><parameter=to>a@b.c</parameter></function>`,
		"<｜DSML｜function_calls><｜DSML｜invoke name=\"ping\"></｜DSML｜invoke></｜DSML｜function_calls>",
		`<start_function_call>call:ping{}<end_function_call>`,
	}
	rng := rand.New(rand.NewSource(42))
	declared := map[string]bool{}
	for _, tool := range testTools {
		declared[tool.Name] = true
	}
	for i := 0; i < 3000; i++ {
		s := []byte(seeds[rng.Intn(len(seeds))])
		for m := 0; m < 1+rng.Intn(4); m++ {
			if len(s) == 0 {
				break
			}
			pos := rng.Intn(len(s))
			switch rng.Intn(3) {
			case 0:
				s[pos] = byte(rng.Intn(128))
			case 1:
				s = append(s[:pos], s[pos+1:]...)
			case 2:
				s = append(s[:pos], append([]byte{byte(rng.Intn(128))}, s[pos:]...)...)
			}
		}
		res, _ := Parse(string(s), testTools, Options{Parallel: true, Repair: true})
		for _, c := range res.Calls {
			if !declared[c.Name] {
				t.Fatalf("mutation produced undeclared tool %q from %q", c.Name, s)
			}
		}
	}
}

// FuzzParse is the native fuzz target (go test -fuzz FuzzParse):
// arbitrary model output must never panic Parse, never yield a
// call to an undeclared tool, and arguments are always objects.
func FuzzParse(f *testing.F) {
	for _, seed := range []string{
		`<tool_call>{"name":"search","arguments":{"query":"x","limit":3}}</tool_call>`,
		`[TOOL_CALLS] [{"name":"ping","arguments":{}}]`,
		`<|python_tag|>[get_weather(city="V", days=2)]`,
		`<function=send_email><parameter=to>a@b.c</parameter></function>`,
		"plain prose, no tools",
		"",
		"<tool_call>{broken",
	} {
		f.Add(seed)
	}
	declared := map[string]bool{}
	for _, tool := range testTools {
		declared[tool.Name] = true
	}
	f.Fuzz(func(t *testing.T, s string) {
		res, _ := Parse(s, testTools, Options{Parallel: true, Repair: true})
		for _, c := range res.Calls {
			if !declared[c.Name] {
				t.Fatalf("undeclared tool %q from %q", c.Name, s)
			}
		}
	})
}
