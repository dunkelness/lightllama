package toolcall

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

var testTools = []Tool{
	{Name: "get_weather", Description: "weather", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer","minimum":1,"maximum":7},"units":{"type":"string","enum":["c","f"]}},"required":["city"],"additionalProperties":false}`)},
	{Name: "send_email", Description: "mail", Parameters: json.RawMessage(`{"type":"object","properties":{"to":{"type":"string"},"subject":{"type":"string"},"priority":{"type":"boolean"}},"required":["to","subject"],"additionalProperties":false}`)},
	{Name: "search", Description: "search", Parameters: json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}},"required":["query"],"additionalProperties":false}`)},
	{Name: "ping", Description: "ping", Parameters: json.RawMessage(`{"type":"object","properties":{},"additionalProperties":false}`)},
}

type corpusCase struct {
	name    string
	input   string
	opts    Options
	want    []string // "tool {canonical-args}" per call; nil = prose/no call
	wantErr ErrorKind
}

func corpus() []corpusCase {
	par := Options{Parallel: true, Repair: true}
	noRepair := Options{Parallel: true, Repair: false}
	return []corpusCase{
		// --- valid, one per native format ---
		{"hermes", `<tool_call>{"name":"get_weather","arguments":{"city":"Valencia","days":3}}</tool_call>`, par,
			[]string{`get_weather {"city":"Valencia","days":3}`}, ""},
		{"hermes-parallel+prose", "Checking.\n<tool_call>{\"name\":\"search\",\"arguments\":{\"query\":\"x\"}}</tool_call>\n<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>", par,
			[]string{`search {"query":"x"}`, `ping {}`}, ""},
		{"hermes-parameters-alias", `<tool_call>{"name":"search","parameters":{"query":"y","limit":5}}</tool_call>`, par,
			[]string{`search {"limit":5,"query":"y"}`}, ""},
		{"qwen-coder", `<function=send_email><parameter=to>a@b.c</parameter><parameter=subject>Hi there</parameter><parameter=priority>true</parameter></function>`, par,
			[]string{`send_email {"priority":true,"subject":"Hi there","to":"a@b.c"}`}, ""},
		{"llama-function-json", `<function=get_weather>{"city":"Sueca"}</function>`, par,
			[]string{`get_weather {"city":"Sueca"}`}, ""},
		{"llama-python-tag", `<|python_tag|>[get_weather(city="Valencia", days=2)]`, par,
			[]string{`get_weather {"city":"Valencia","days":2}`}, ""},
		{"llama-python-tag-json", `<|python_tag|>{"name":"search","parameters":{"query":"q"}}`, par,
			[]string{`search {"query":"q"}`}, ""},
		{"pythonic-bare", `[search(query='hola', limit=10), ping()]`, par,
			[]string{`search {"limit":10,"query":"hola"}`, `ping {}`}, ""},
		{"pythonic-positional", `search("solo")`, par,
			[]string{`search {"query":"solo"}`}, ""},
		{"mistral-array", `[TOOL_CALLS] [{"name":"get_weather","arguments":{"city":"Alicante","units":"c"}}]`, par,
			[]string{`get_weather {"city":"Alicante","units":"c"}`}, ""},
		{"mistral-args", `[TOOL_CALLS]search[ARGS]{"query":"mistral","limit":1}`, par,
			[]string{`search {"limit":1,"query":"mistral"}`}, ""},
		{"mistral-args-twice", `[TOOL_CALLS]ping[ARGS]{}[TOOL_CALLS]search[ARGS]{"query":"z"}`, par,
			[]string{`ping {}`, `search {"query":"z"}`}, ""},
		{"deepseek-dsml", "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Teruel</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">4</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>", par,
			[]string{`get_weather {"city":"Teruel","days":4}`}, ""},
		{"deepseek-tokens", "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>search\n```json\n{\"query\":\"ds\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>", par,
			[]string{`search {"query":"ds"}`}, ""},
		{"glm", `<tool_call>get_weather<arg_key>city</arg_key><arg_value>Castellón</arg_value><arg_key>days</arg_key><arg_value>1</arg_value></tool_call>`, par,
			[]string{`get_weather {"city":"Castellón","days":1}`}, ""},
		{"granite", `<|tool_call|>[{"name":"ping","arguments":{}}]`, par,
			[]string{`ping {}`}, ""},
		{"gemma", `<start_function_call>call:get_weather{city:<escape>Valencia, España<escape>,days:2}<end_function_call>`, par,
			[]string{`get_weather {"city":"Valencia, España","days":2}`}, ""},
		{"invoke", `<function_calls><invoke name="send_email"><parameter name="to">a@b.c</parameter><parameter name="subject">Hola</parameter></invoke></function_calls>`, par,
			[]string{`send_email {"subject":"Hola","to":"a@b.c"}`}, ""},
		{"bare-json", `{"name":"search","arguments":{"query":"bare"}}`, par,
			[]string{`search {"query":"bare"}`}, ""},
		{"bare-tool-calls", `{"tool_calls":[{"type":"function","function":{"name":"ping","arguments":"{}"}}]}`, par,
			[]string{`ping {}`}, ""},
		{"bare-array", `[{"name":"ping","arguments":{}},{"name":"search","arguments":{"query":"a"}}]`, par,
			[]string{`ping {}`, `search {"query":"a"}`}, ""},
		{"bare-fenced", "```json\n{\"name\":\"ping\",\"arguments\":{}}\n```", par,
			[]string{`ping {}`}, ""},
		{"bare-name-json", `get_weather{"city":"Valencia"}`, par,
			[]string{`get_weather {"city":"Valencia"}`}, ""},
		{"bare-name-json-paren", `search({"query":"hola"})`, par,
			[]string{`search {"query":"hola"}`}, ""},
		{"bare-name-json-prose", `get_weather{"city":"Valencia"} is what I would call`, par,
			nil, ""},
		{"bare-name-json-undeclared", `unknown_tool{"city":"Valencia"}`, par,
			nil, ""},

		// --- bounded repairs (must succeed AND be reported) ---
		{"repair-trailing-comma", `<tool_call>{"name":"search","arguments":{"query":"x",},}</tool_call>`, par,
			[]string{`search {"query":"x"}`}, ""},
		{"repair-single-quotes", `<tool_call>{'name':'search','arguments':{'query':'it\'s'}}</tool_call>`, par,
			[]string{`search {"query":"it's"}`}, ""},
		{"repair-python-literals", `<tool_call>{"name":"send_email","arguments":{"to":"a@b.c","subject":"s","priority":True}}</tool_call>`, par,
			[]string{`send_email {"priority":true,"subject":"s","to":"a@b.c"}`}, ""},
		{"repair-missing-brace", `<tool_call>{"name":"search","arguments":{"query":"x"}</tool_call>`, par,
			[]string{`search {"query":"x"}`}, ""},
		{"repair-stringified-args", `<tool_call>{"name":"search","arguments":"{\"query\":\"x\"}"}</tool_call>`, par,
			[]string{`search {"query":"x"}`}, ""},
		{"repair-coerce-int", `<tool_call>{"name":"get_weather","arguments":{"city":"V","days":"3"}}</tool_call>`, par,
			[]string{`get_weather {"city":"V","days":3}`}, ""},
		{"repair-coerce-bool", `<function=send_email><parameter=to>a@b.c</parameter><parameter=subject>s</parameter><parameter=priority>yes</parameter></function>`, par,
			nil, ErrSchema}, // "yes" is NOT coerced: no guessing
		{"no-repair-trailing-comma", `<tool_call>{"name":"search","arguments":{"query":"x",}}</tool_call>`, noRepair,
			nil, ErrInvalidJSON},

		// --- invalid: typed errors, never silent prose ---
		{"unknown-tool", `<tool_call>{"name":"get_wether","arguments":{"city":"V"}}</tool_call>`, par,
			nil, ErrUnknownTool},
		{"schema-missing-required", `<tool_call>{"name":"get_weather","arguments":{"days":2}}</tool_call>`, par,
			nil, ErrSchema},
		{"schema-range", `<tool_call>{"name":"get_weather","arguments":{"city":"V","days":99}}</tool_call>`, par,
			nil, ErrSchema},
		{"schema-enum", `<tool_call>{"name":"get_weather","arguments":{"city":"V","units":"k"}}</tool_call>`, par,
			nil, ErrSchema},
		{"schema-additional", `<tool_call>{"name":"search","arguments":{"query":"x","bogus":1}}</tool_call>`, par,
			nil, ErrSchema},
		{"schema-type", `<tool_call>{"name":"search","arguments":{"query":42}}</tool_call>`, par,
			nil, ErrSchema},
		{"args-not-object", `<tool_call>{"name":"search","arguments":[1,2]}</tool_call>`, par,
			nil, ErrInvalidArgs},
		// --- truncated Qwen markup: complete payload salvaged
		// under Repair (reported), mid-value truncation never guessed ---
		{"hermes-truncated-close", `<tool_call>{"name":"search","arguments":{"query":"x"}}`, par,
			[]string{`search {"query":"x"}`}, ""},
		{"hermes-truncated-close-no-repair", `<tool_call>{"name":"search","arguments":{"query":"x"}}`, noRepair,
			nil, ErrUnterminated},
		{"hermes-truncated-brace-and-close", `<tool_call>{"name":"search","arguments":{"query":"x"}`, par,
			[]string{`search {"query":"x"}`}, ""},
		{"hermes-truncated-mid-string", `<tool_call>{"name":"search","arguments":{"query":"x`, par,
			nil, ErrUnterminated},
		{"hermes-truncated-mid-value", `<tool_call>{"name":"search","arguments":{"query":`, par,
			nil, ErrUnterminated},
		{"hermes-empty-truncated", `<tool_call>`, par, nil, ErrUnterminated},
		{"hermes-closed-plus-truncated", `<tool_call>{"name":"ping","arguments":{}}</tool_call><tool_call>{"name":"search","arguments":{"query":"y"}}`, par,
			[]string{`ping {}`, `search {"query":"y"}`}, ""},
		{"hermes-closed-plus-midstring", `<tool_call>{"name":"ping","arguments":{}}</tool_call><tool_call>{"name":"search","arguments":{"query":"y`, par,
			nil, ErrUnterminated},
		{"qwen-coder-truncated-close", `<function=send_email><parameter=to>a@b.c</parameter><parameter=subject>Hi</parameter>`, par,
			[]string{`send_email {"subject":"Hi","to":"a@b.c"}`}, ""},
		{"qwen-coder-truncated-close-no-repair", `<function=send_email><parameter=to>a@b.c</parameter><parameter=subject>Hi</parameter>`, noRepair,
			nil, ErrUnterminated},
		{"qwen-coder-unclosed-last-param", `<function=send_email><parameter=to>a@b.c</parameter><parameter=subject>Hi</function>`, par,
			[]string{`send_email {"subject":"Hi","to":"a@b.c"}`}, ""},
		{"qwen-coder-truncated-mid-param", `<function=send_email><parameter=to>a@b.c</parameter><parameter=subject>H`, par,
			nil, ErrUnterminated},
		{"qwen-coder-truncated-no-params", `<function=ping>`, par, nil, ErrUnterminated},
		{"llama-function-truncated-close", `<function=get_weather>{"city":"Sueca"}`, par,
			[]string{`get_weather {"city":"Sueca"}`}, ""},
		{"llama-function-truncated-mid-json", `<function=get_weather>{"city":"Sue`, par,
			nil, ErrUnterminated},
		{"glm-truncated-close", `<tool_call>get_weather<arg_key>city</arg_key><arg_value>Teruel</arg_value>`, par,
			[]string{`get_weather {"city":"Teruel"}`}, ""},
		{"partial-marker-trailing", `Voy a buscar. <tool_ca`, par, nil, ErrUnterminated},
		{"closed-plus-partial-marker", `<tool_call>{"name":"ping","arguments":{}}</tool_call><tool_ca`, par,
			nil, ErrUnterminated},
		{"prose-ends-angle", `si a < b y c <`, par, nil, ""},
		{"empty-tool-calls", `{"tool_calls":[]}`, par, nil, ErrEmpty},
		{"mixed-formats", `<tool_call>{"name":"ping","arguments":{}}</tool_call>[TOOL_CALLS] [{"name":"ping","arguments":{}}]`, par,
			nil, ErrMixedFormats},
		{"choice-required-none", `Just an answer.`, Options{Parallel: true, Repair: true, Choice: "required"},
			nil, ErrChoice},
		{"choice-none-called", `<tool_call>{"name":"ping","arguments":{}}</tool_call>`, Options{Parallel: true, Repair: true, Choice: "none"},
			nil, ErrChoice},
		{"choice-specific-wrong", `<tool_call>{"name":"ping","arguments":{}}</tool_call>`, Options{Parallel: true, Repair: true, Choice: "search"},
			nil, ErrChoice},
		{"parallel-false", `<tool_call>{"name":"ping","arguments":{}}</tool_call><tool_call>{"name":"ping","arguments":{}}</tool_call>`,
			Options{Parallel: false, Repair: true}, nil, ErrChoice},

		// --- prose: must NOT be treated as calls ---
		{"prose-plain", `The weather in Valencia is sunny.`, par, nil, ""},
		{"prose-json-answer", `{"name":"Valencia","arguments":"none, it is a city"}`, par, nil, ""},
		{"prose-mentions-function", `You could call search(query="x") to find it.`, par, nil, ""},
		{"prose-json-array", `[{"name":"a"},{"name":"b"}]`, par, nil, ""},
		{"prose-fenced-code", "```python\nprint(search(query='x'))\n```", par, nil, ""},
	}
}

func TestCorpusAccuracy(t *testing.T) {
	cases := corpus()
	pass := 0
	for _, c := range cases {
		res, err := Parse(c.input, testTools, c.opts)
		ok := true
		var why string
		if c.wantErr != "" {
			var terr *Error
			if !errors.As(err, &terr) || terr.Kind != c.wantErr {
				ok, why = false, "want error "+string(c.wantErr)+", got "+errStr(err)
			}
			if !res.Attempted && c.wantErr != ErrChoice {
				ok, why = false, "error case not marked attempted"
			}
		} else if err != nil {
			ok, why = false, "unexpected error: "+err.Error()
		} else if len(res.Calls) != len(c.want) {
			ok, why = false, "call count mismatch"
		} else {
			for i, w := range c.want {
				got := res.Calls[i].Name + " " + canonical(t, res.Calls[i].Arguments)
				if got != w {
					ok, why = false, "got "+got+" want "+w
				}
				if !strings.HasPrefix(res.Calls[i].ID, "call_") {
					ok, why = false, "bad call id"
				}
			}
			if len(c.want) == 0 && res.Attempted {
				ok, why = false, "prose marked attempted"
			}
		}
		if ok {
			pass++
		} else {
			t.Errorf("%s: %s (input %q)", c.name, why, c.input)
		}
	}
	t.Logf("corpus accuracy: %d/%d = %.1f%%", pass, len(cases), 100*float64(pass)/float64(len(cases)))
	if pass != len(cases) {
		t.Fatalf("accuracy %d/%d, want %d/%d", pass, len(cases), len(cases), len(cases))
	}
}

func errStr(err error) string {
	if err == nil {
		return "<nil>"
	}
	return err.Error()
}

func canonical(t *testing.T, raw json.RawMessage) string {
	t.Helper()
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatalf("args not JSON: %s", raw)
	}
	out, _ := json.Marshal(v)
	return string(out)
}

func TestRepairsAreReported(t *testing.T) {
	res, err := Parse(`<tool_call>{"name":"search","arguments":{"query":"x",},}</tool_call>`, testTools, Options{Parallel: true, Repair: true})
	if err != nil || len(res.Repairs) == 0 {
		t.Fatalf("repairs not reported: %+v err=%v", res, err)
	}
	res, err = Parse(`<tool_call>{"name":"search","arguments":{"query":"x"}}</tool_call>`, testTools, Options{Parallel: true, Repair: true})
	if err != nil || len(res.Repairs) != 0 {
		t.Fatalf("clean call reported repairs: %+v err=%v", res, err)
	}
}

func TestDetectFamily(t *testing.T) {
	cases := []struct {
		template, arch, model string
		want                  Family
	}{
		{"...<tool_call>{{...}}</tool_call>", "", "qwen3-32b", FamilyQwen},
		{"<function={{name}}><parameter={{k}}>", "", "qwen3-coder", FamilyQwenCoder},
		{"<|python_tag|>", "llama", "", FamilyLlama},
		{"[TOOL_CALLS] {{calls}}", "", "mistral-small", FamilyMistral},
		{"<｜DSML｜function_calls>", "", "deepseek-v4", FamilyDeepSeek},
		{"<tool_call>{{name}}<arg_key>", "", "glm-4.6", FamilyGLM},
		{"<|tool_call|>", "", "granite-4", FamilyGranite},
		{"<start_function_call>call:", "", "gemma-3", FamilyGemma},
		{"", "qwen3moe", "Qwen3-30B-A3B", FamilyQwen},
		{"", "deepseek2", "", FamilyDeepSeek},
		{"", "", "some-unknown-model", FamilyGeneric},
		// Template wins over a misleading model name.
		{"[TOOL_CALLS]", "", "qwen-lookalike", FamilyMistral},
	}
	for _, c := range cases {
		if got := DetectFamily(c.template, c.arch, c.model); got != c.want {
			t.Errorf("DetectFamily(%q,%q,%q)=%s want %s", c.template, c.arch, c.model, got, c.want)
		}
	}
}

func TestInstructionAndRepairPrompt(t *testing.T) {
	for _, fam := range []Family{FamilyQwen, FamilyQwenCoder, FamilyLlama, FamilyMistral, FamilyDeepSeek, FamilyGLM, FamilyGranite, FamilyGemma, FamilyInvoke, FamilyGeneric} {
		s := Instruction(fam, testTools, "required", false)
		if !strings.Contains(s, "get_weather") || !strings.Contains(s, "MUST call at least one") || !strings.Contains(s, "at most ONE") {
			t.Errorf("instruction for %s incomplete", fam)
		}
	}
	_, err := Parse(`<tool_call>{"name":"nope","arguments":{}}</tool_call>`, testTools, Options{Parallel: true, Repair: true})
	prompt := RepairPrompt(err, testTools, FamilyQwen, strings.Repeat("x", 5000))
	if !strings.Contains(prompt, "unknown_tool") || !strings.Contains(prompt, "truncated") || len(prompt) > 6000 {
		t.Errorf("repair prompt unbounded or missing error: %d bytes", len(prompt))
	}
}

func TestHasPartialMarker(t *testing.T) {
	if !HasPartialMarker("text <tool_ca") || !HasPartialMarker("[TOOL_C") {
		t.Error("partial marker not detected")
	}
	if HasPartialMarker("plain text") {
		t.Error("false partial marker")
	}
}

func TestSchemaSubset(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","properties":{"a":{"anyOf":[{"type":"string"},{"type":"integer"}]},"b":{"$ref":"#/$defs/pos"}},"$defs":{"pos":{"type":"number","exclusiveMinimum":0}},"required":["a"]}`)
	if err := ValidateSchema(json.RawMessage(`{"a":3,"b":1.5}`), schema); err != nil {
		t.Error(err)
	}
	if err := ValidateSchema(json.RawMessage(`{"a":true}`), schema); err == nil {
		t.Error("anyOf violation accepted")
	}
	if err := ValidateSchema(json.RawMessage(`{"a":"x","b":-1}`), schema); err == nil {
		t.Error("$ref/exclusiveMinimum violation accepted")
	}
}

// Truncated-Qwen salvage is a reported repair, and prose after a
// salvaged call (content after the call) is preserved, not eaten.
func TestTruncatedQwenSalvageReportedAndProseKept(t *testing.T) {
	res, err := Parse("Busco.\n<tool_call>{\"name\":\"search\",\"arguments\":{\"query\":\"x\"}} y luego sigo",
		testTools, Options{Parallel: true, Repair: true})
	if err != nil || len(res.Calls) != 1 || len(res.Repairs) == 0 {
		t.Fatalf("salvage: %+v err=%v", res, err)
	}
	if !strings.Contains(res.Content, "Busco.") || !strings.Contains(res.Content, "y luego sigo") {
		t.Fatalf("prose lost: %q", res.Content)
	}
	res, err = Parse(`<function=search><parameter=query>x</parameter>`, testTools, Options{Parallel: true, Repair: true})
	if err != nil || len(res.Calls) != 1 || len(res.Repairs) == 0 {
		t.Fatalf("coder salvage: %+v err=%v", res, err)
	}
}

func TestToolJSONLiteralProtocolMarkersAndDuplicateKeys(t *testing.T) {
	protocol := "<think>literal</think></tool_call> [TOOL_CALLS] <function=quoted> You can call tools."
	raw, _ := json.Marshal(map[string]any{"name":"search", "arguments":map[string]string{"query":protocol}})
	res, err := Parse("<tool_call>"+string(raw)+"</tool_call>", testTools, Options{Parallel:true, Repair:true})
	if err != nil || len(res.Calls) != 1 {
		t.Fatalf("quoted markup rejected: %+v %v", res, err)
	}
	var args map[string]string
	if err := json.Unmarshal(res.Calls[0].Arguments, &args); err != nil || args["query"] != protocol {
		t.Fatalf("argument changed: %q, err=%v", args["query"], err)
	}
	for _, bad := range []string{
		`<tool_call>{"name":"search","arguments":{"query":"safe","query":"other"}}</tool_call>`,
		`<tool_call>{"name":"search","name":"ping","arguments":{}}</tool_call>`,
		`<tool_call>{"name":"search","arguments":{"query":"x"}}</tool_call><tool_call>{"name":"search","arguments":{"query":"unfinished`,
		`<tool_call>{"name":"ping","arguments":{}} [TOOL_CALLS] [{"name":"ping","arguments":{}}]`,
	} {
		res, err := Parse(bad, testTools, Options{Parallel:true, Repair:true})
		if err == nil || len(res.Calls) != 0 {
			t.Fatalf("ambiguous/incomplete batch accepted: %s => %+v %v", bad, res, err)
		}
	}
}

func TestQwenCoderWrappedFunction(t *testing.T) {
	good := "<tool_call>\n<function=search>\n<parameter=query>styles.css <think>literal</think> [TOOL_CALLS]</parameter>\n</function>\n</tool_call>"
	res, err := Parse(good + "<tool_call><function=ping></function></tool_call>", testTools, Options{Repair: true, Parallel: true})
	if err != nil || len(res.Calls) != 2 || res.Calls[0].Name != "search" || res.Calls[1].Name != "ping" {
		t.Fatalf("Qwen wrapped: %+v %v", res, err)
	}
	var args map[string]string
	if err := json.Unmarshal(res.Calls[0].Arguments, &args); err != nil || args["query"] != "styles.css <think>literal</think> [TOOL_CALLS]" {
		t.Fatalf("literal source changed: %+v %v", args, err)
	}
	for _, bad := range []string{
		good + "<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>",
		good + "<function=ping>{}</function>",
		good + "<tool_call><function=search><parameter=query>unfinished",
		"<tool_call><function=search><parameter=query>a</parameter><parameter=query>b</parameter></function></tool_call>",
	} {
		res, err := Parse(bad, testTools, Options{Repair: true, Parallel: true})
		if err == nil || len(res.Calls) != 0 {
			t.Fatalf("accepted malformed batch: %+v %v", res, err)
		}
	}
}


// Mac M1 reproduction: generation stopped on a JSON escape byte while
// writing an HTML/JS argument. The original process panicked in repair.go.
func TestTrailingEscapeDoesNotPanicOrExecute(t *testing.T) {
	body := `{"name":"search","arguments":{"query":"<script>let x = ` + "\\"
	if got := singleToDoubleQuotes(body); got != body {
		t.Fatalf("truncated string was modified: %q", got)
	}
	for _, suffix := range []string{"", "</tool_call>"} {
		res, err := Parse("<tool_call>"+body+suffix, testTools, Options{Family: FamilyQwen, Parallel: true, Repair: true})
		if err == nil || !res.Attempted || len(res.Calls) != 0 {
			t.Fatalf("truncated source accepted: %+v %v", res, err)
		}
	}
}

func TestMalformedGLMBatchFailsClosed(t *testing.T) {
	res, err := Parse("<tool_call>ping</tool_call><tool_call>search<arg_key>query</arg_key><arg_value>x</arg_value></tool_call>", testTools, Options{Parallel: true, Repair: true})
	if err == nil || len(res.Calls) != 0 {
		t.Fatalf("malformed mixed batch accepted: %+v %v", res, err)
	}
}

func FuzzToolReplyTruncation(f *testing.F) {
	for _, seed := range []string{
		`<tool_call>{"name":"search","arguments":{"query":"a\\b\"c"}}</tool_call>`,
		`<tool_call><function=search><parameter=query>html</parameter></function></tool_call>`,
		`<tool_call>search<arg_key>query</arg_key><arg_value>x</arg_value></tool_call>`,
		`[TOOL_CALLS] [{"name":"ping","arguments":{}}]`,
	} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, input string) {
		if len(input) > 1024 { return }
		for i := 0; i <= len(input); i++ {
			// Exercise the underlying repair directly, not just the
			// fail-closed wrapper, at every possible byte boundary.
			_ = singleToDoubleQuotes(input[:i])
			res, err := Parse(input[:i], testTools, Options{Parallel: true, Repair: true})
			if err != nil && len(res.Calls) != 0 {
				t.Fatalf("invalid reply produced executable calls: %q", input[:i])
			}
		}
	})
}
