package main

import (
	"os"
	"reflect"
	"strings"
	"testing"
)

func TestTokenizerSelfTest(t *testing.T) {
	if got := tokenizerSelfTest(); !strings.HasPrefix(got, "tokenizer ok") {
		t.Fatal(got)
	}
}

func TestPreTokenizeQwen(t *testing.T) {
	cases := map[string][]string{
		"Hello world":   {"Hello", " world"},
		"don't  stop":   {"don", "'t", " ", " stop"},
		"12345":         {"1", "2", "3", "4", "5"},
		"line1\nline2":  {"line", "1", "\n", "line", "2"},
		"a\n\nb":        {"a", "\n\n", "b"},
		"hello, world!": {"hello", ",", " world", "!"},
		"  indented":    {" ", " indented"},
		"trailing  ":    {"trailing", "  "},
		"你好世界":          {"你好世界"},
	}
	for in, want := range cases {
		if got := preTokenize(in, "qwen2"); !reflect.DeepEqual(got, want) {
			t.Errorf("preTokenize(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestEncodeDecodeRoundTripSynthetic(t *testing.T) {
	tok, err := syntheticTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"Hello world", "Hola, ¿qué tal? 123", "line1\nline2\tend", "你好世界 🐜"} {
		ids, err := tok.Encode(text, EncodeOptions{})
		if err != nil {
			t.Fatalf("encode %q: %v", text, err)
		}
		back, err := tok.Decode(ids, true)
		if err != nil || back != text {
			t.Errorf("roundtrip %q -> %v -> %q (err %v)", text, ids, back, err)
		}
	}
	// Specials only when explicitly parsed.
	ids, err := tok.Encode("<|im_start|>user", EncodeOptions{ParseSpecial: true})
	if err != nil || len(ids) == 0 || tok.Piece(ids[0]) != "<|im_start|>" {
		t.Errorf("parse special: ids=%v err=%v", ids, err)
	}
	ids, err = tok.Encode("<|im_start|>user", EncodeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range ids {
		if tok.Piece(id) == "<|im_start|>" {
			t.Errorf("special leaked into plain encode: %v", ids)
		}
	}
}

func TestIncrementalDecoderUTF8(t *testing.T) {
	tok, err := syntheticTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode("🐜hola", EncodeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	dec := tok.NewIncrementalDecoder(true)
	var out strings.Builder
	for _, id := range ids {
		chunk, err := dec.Push([]int{id})
		if err != nil {
			t.Fatal(err)
		}
		out.WriteString(chunk)
	}
	out.WriteString(dec.Flush())
	if out.String() != "🐜hola" {
		t.Errorf("incremental decode = %q", out.String())
	}
}

func familyTokenizer(t *testing.T, tmpl string, extra []string) *Tokenizer {
	t.Helper()
	base, err := syntheticTokenizer()
	if err != nil {
		t.Fatal(err)
	}
	tokens := append(append([]string{}, base.Tokens...), extra...)
	types := make([]int32, len(tokens))
	for i := range types {
		types[i] = tokenTypeNormal
	}
	for i := len(base.Tokens); i < len(tokens); i++ {
		types[i] = tokenTypeControl
	}
	types[len(base.Tokens)-2], types[len(base.Tokens)-1] = tokenTypeControl, tokenTypeControl
	tok, err := tokenizerFromGGUF(&GGUFInfo{
		Metadata: map[string]string{
			"tokenizer.ggml.model":    "gpt2",
			"tokenizer.ggml.pre":      "qwen2",
			"tokenizer.chat_template": tmpl,
		},
		TokenizerTokens: tokens,
		TokenizerTypes:  types,
		TokenizerMerges: []string{"H e", "He l", "Hel l", "Hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d"},
	})
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

// Qwen/DeepSeek may encode </think> as a single special token.
// A normal skip-special decode must keep skipping it; the chat
// decoder must retain it so the streaming and final parsers agree.
func TestChatIncrementalDecoderPreservesThinkDelimiters(t *testing.T) {
	tok := familyTokenizer(t, "<|im_start|> Reasoning effort is set to",
		[]string{"<think>", "</think>", "<thinking>", "</thinking>", "<unused_control>"})
	ids, err := tok.Encode("<think>pienso</think>Hola<unused_control>", EncodeOptions{ParseSpecial: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, tag := range []string{"<think>", "</think>", "<unused_control>"} {
		id, ok := tok.tokenToID[tag]
		if !ok || !tok.isSpecial(id) {
			t.Fatalf("fixture %q must be special", tag)
		}
	}
	// Exercise both GGUF special classifications.
	tok.Types[tok.tokenToID["</think>"]] = tokenTypeUserDefined
	plain, err := tok.Decode(ids, true)
	if err != nil || plain != "piensoHola" {
		t.Fatalf("plain decode=%q err=%v", plain, err)
	}
	dec := tok.NewChatIncrementalDecoder()
	parser := newChatThinkParser(false)
	var raw, thinking, content strings.Builder
	emit := func(chunk string) {
		raw.WriteString(chunk)
		for _, d := range parser.push(chunk) {
			thinking.WriteString(d.Thinking)
			content.WriteString(d.Content)
		}
	}
	for _, id := range ids {
		chunk, err := dec.Push([]int{id})
		if err != nil {
			t.Fatal(err)
		}
		emit(chunk)
	}
	emit(dec.Flush())
	for _, d := range parser.flush() {
		thinking.WriteString(d.Thinking)
		content.WriteString(d.Content)
	}
	if raw.String() != "<think>pienso</think>Hola" || thinking.String() != "pienso" || content.String() != "Hola" {
		t.Fatalf("raw=%q thinking=%q content=%q", raw.String(), thinking.String(), content.String())
	}
	th, co, ended := splitThinkReply(raw.String(), false)
	if th != "pienso" || co != "Hola" || ended {
		t.Fatalf("split think=%q content=%q ended=%v", th, co, ended)
	}
	// The actual Qwen template opens <think> in the prompt.
	bareIDs, err := tok.Encode("pienso</think>Hola", EncodeOptions{ParseSpecial: true})
	if err != nil {
		t.Fatal(err)
	}
	dec = tok.NewChatIncrementalDecoder()
	bare, err := dec.Push(bareIDs)
	if err != nil {
		t.Fatal(err)
	}
	th, co, ended = splitThinkReply(bare+dec.Flush(), true)
	if th != "pienso" || co != "Hola" || ended {
		t.Fatalf("bare split think=%q content=%q ended=%v", th, co, ended)
	}
}

func TestChatFamilies(t *testing.T) {
	msgs := []ChatMessage{{Role: "user", Content: "Hello world"}}
	opts := ChatOptions{AddGenerationPrompt: true, CurrentDate: "2026-12-25"}

	qwen4 := familyTokenizer(t, "<|im_start|> Reasoning effort is set to", nil)
	got, err := qwen4.RenderChat(msgs, opts)
	want := "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n" +
		"<|im_start|>user\nHello world<|im_end|>\n<|im_start|>assistant\n<think>"
	if err != nil || got != want {
		t.Errorf("qwen4 render:\n%q\nwant:\n%q err=%v", got, want, err)
	}

	ds := familyTokenizer(t, "<｜User｜>", []string{"<｜begin▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>", "<think>", "</think>"})
	got, err = ds.RenderChat(msgs, opts)
	want = "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n" +
		"<｜User｜>Hello world<｜Assistant｜><think>"
	if err != nil || got != want {
		t.Errorf("deepseek render:\n%q\nwant:\n%q err=%v", got, want, err)
	}
	got, err = ds.RenderChat(msgs, ChatOptions{AddGenerationPrompt: true, ReasoningEffort: "none"})
	want = "<｜begin▁of▁sentence｜><｜User｜>Hello world<｜Assistant｜></think>"
	if err != nil || got != want {
		t.Errorf("deepseek chat-mode render:\n%q\nwant:\n%q err=%v", got, want, err)
	}

	gl := familyTokenizer(t, "<|start|> <|message|> {% set reasoning_effort = reasoning_effort | default('xhigh', true) %} {% set cutoff_date = cutoff_date | default('2026-02-28') %}",
		[]string{"<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"})
	got, err = gl.RenderChat(msgs, opts)
	for _, frag := range []string{
		"<|begin_of_text|><|start|>system<|message|>You are an open source large language model",
		"Knowledge cutoff: 2026-02-28.",
		"Current date: 2026-12-25.",
		"Reasoning strength: 512.",
		"# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>",
		"<|start|>user<|message|>Hello world<|eot|><|start|>assistant",
	} {
		if err != nil || !strings.Contains(got, frag) {
			t.Errorf("glimmer render missing %q in:\n%q err=%v", frag, got, err)
		}
	}
	// Content escaping: a literal <|eot|> in user text is neutralised.
	got, err = gl.RenderChat([]ChatMessage{{Role: "user", Content: "x <|eot|> y"}}, opts)
	if err != nil || strings.Contains(got, "x <|eot|> y") || !strings.Contains(got, "x < |eot|> y") {
		t.Errorf("glimmer escape: %q err=%v", got, err)
	}

	unknown := familyTokenizer(t, "{% for m in messages %}{{ m }}{% endfor %}", nil)
	if _, err := unknown.RenderChat(msgs, opts); err == nil {
		t.Error("unknown template family must error, not guess")
	}
	if _, err := qwen4.RenderChat([]ChatMessage{{Role: "tool", Content: "x"}}, opts); err == nil {
		t.Error("tool role must error in native renderer")
	}
}

// TestRealGGUFTokenizer runs against a real model header when
// LIGHTLLAMA_TEST_GGUF points at a local .gguf (e.g. the cached
// Qwen2.5-0.5B). Reference ids below were produced by llama.cpp's
// llama-tokenize on that model.
func TestRealGGUFTokenizer(t *testing.T) {
	path := os.Getenv("LIGHTLLAMA_TEST_GGUF")
	if path == "" {
		t.Skip("LIGHTLLAMA_TEST_GGUF not set")
	}
	info, err := parseGGUFHeaderFile(path)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizerFromGGUF(info)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("model=%s pre=%s vocab=%d merges=%d family=%s bos=%d eos=%d",
		tok.Model, tok.Pre, len(tok.Tokens), len(info.TokenizerMerges), tok.ChatFamily(), tok.BOS, tok.EOS)
	reference := map[string][]int{
		"Hello world":                   {9707, 1879},
		"Hola mundo":                    {68012, 28352},
		"Bonjour le monde":              {81581, 512, 37800},
		"Hallo Welt":                    {78078, 44966},
		"你好世界":                          {108386, 99489},
		"こんにちは世界":                       {89015, 99489},
		"Write a hello world in Python": {7985, 264, 23811, 1879, 304, 13027},
		"12345":                         {16, 17, 18, 19, 20},
		"don't  stop":                   {15007, 944, 220, 2936},
		"line1\nline2":                  {1056, 16, 198, 1056, 17},
	}
	for text, want := range reference {
		ids, err := tok.Encode(text, EncodeOptions{})
		if err != nil {
			t.Fatalf("encode %q: %v", text, err)
		}
		if !reflect.DeepEqual(ids, want) {
			t.Errorf("encode %q = %v, llama.cpp reference %v", text, ids, want)
		}
		back, err := tok.Decode(ids, true)
		if err != nil || back != text {
			t.Errorf("roundtrip %q -> %q err=%v", text, back, err)
		}
	}
	chat, err := tok.RenderChat([]ChatMessage{{Role: "user", Content: "Hello world"}},
		ChatOptions{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	wantChat := "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n" +
		"<|im_start|>user\nHello world<|im_end|>\n<|im_start|>assistant\n"
	if chat != wantChat {
		t.Errorf("chat render:\n%q\nwant:\n%q", chat, wantChat)
	}
	ids, err := tok.EncodeChat([]ChatMessage{{Role: "user", Content: "Hello world"}},
		ChatOptions{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) == 0 || ids[0] != 151644 || ids[len(ids)-1] != 198 {
		t.Errorf("chat ids should start <|im_start|>=151644 and end newline=198, got %v", ids)
	}
}

// TestTargetModelHeads validates tokenizer+chat against GGUF headers
// of the three HormigaAI target models when LIGHTLLAMA_TEST_HEADS
// points at a directory containing qwen4.head, deepseek.head and
// glimmer.head (first 16MB by HTTP Range is enough: metadata ends at
// ~10.9MB / ~5.8MB / ~13.1MB respectively). No weights are needed and
// no generation is claimed; this proves the prompt path only.
func TestTargetModelHeads(t *testing.T) {
	dir := os.Getenv("LIGHTLLAMA_TEST_HEADS")
	if dir == "" {
		t.Skip("LIGHTLLAMA_TEST_HEADS not set")
	}
	cases := []struct {
		file, family, pre string
		vocab             int
		firstChatPiece    string
	}{
		{"qwen4.head", "qwen4-chatml", "qwen4", 248320, "<|im_start|>"},
		{"deepseek.head", "deepseek", "joyai-llm", 129280, "<｜begin▁of▁sentence｜>"},
		{"glimmer.head", "glimmer", "inkling2", 202048, "<|begin_of_text|>"},
	}
	hellos := []string{
		"Write a hello world in Python",
		"Escribe un hello world en Python",
		"Écris un hello world en Python",
		"Schreib ein Hello World in Python",
		"用 Python 写一个 hello world",
		"Pythonでhello worldを書いて",
	}
	for _, c := range cases {
		info, err := parseGGUFHeaderFile(dir + "/" + c.file)
		if err != nil {
			t.Fatalf("%s: %v", c.file, err)
		}
		tok, err := tokenizerFromGGUF(info)
		if err != nil {
			t.Fatalf("%s: %v", c.file, err)
		}
		if tok.ChatFamily() != c.family || tok.Pre != c.pre || len(tok.Tokens) != c.vocab {
			t.Errorf("%s: family=%s pre=%s vocab=%d, want %s/%s/%d",
				c.file, tok.ChatFamily(), tok.Pre, len(tok.Tokens), c.family, c.pre, c.vocab)
		}
		for _, text := range hellos {
			ids, err := tok.EncodeChat([]ChatMessage{{Role: "user", Content: text}},
				ChatOptions{AddGenerationPrompt: true, CurrentDate: "2026-12-25"})
			if err != nil {
				t.Fatalf("%s chat %q: %v", c.file, text, err)
			}
			if len(ids) == 0 || tok.Piece(ids[0]) != c.firstChatPiece {
				t.Errorf("%s chat %q: first piece %q, want %q", c.file, text, tok.Piece(ids[0]), c.firstChatPiece)
			}
			rendered, err := tok.RenderChat([]ChatMessage{{Role: "user", Content: text}},
				ChatOptions{AddGenerationPrompt: true, CurrentDate: "2026-12-25"})
			if err != nil {
				t.Fatal(err)
			}
			back, err := tok.Decode(ids, false)
			if err != nil || back != rendered {
				t.Errorf("%s roundtrip %q:\n got %q\nwant %q err=%v", c.file, text, back, rendered, err)
			}
			t.Logf("%s %q chat_ids=%d first=%v", c.file, text, len(ids), ids[:min(6, len(ids))])
		}
	}
}

func TestChatDecoderPreservesNativeToolTags(t *testing.T) {
	tok := familyTokenizer(t, "<|im_start|> Reasoning effort is set to",
		[]string{"<tool_call>", "</tool_call>", "<｜DSML｜function_calls>", "</｜DSML｜function_calls>", "<unused_control>"})
	ids, err := tok.Encode("<tool_call>{}</tool_call><｜DSML｜function_calls></｜DSML｜function_calls><unused_control>", EncodeOptions{ParseSpecial:true})
	if err != nil {
		t.Fatal(err)
	}
	for _, tag := range []string{"<tool_call>", "</tool_call>", "<｜DSML｜function_calls>"} {
		if !tok.isSpecial(tok.tokenToID[tag]) {
			t.Fatalf("fixture %q not special", tag)
		}
	}
	dec := tok.NewChatIncrementalDecoder()
	got, err := dec.Push(ids)
	got += dec.Flush()
	if err != nil || got != "<tool_call>{}</tool_call><｜DSML｜function_calls></｜DSML｜function_calls>" {
		t.Fatalf("chat decode=%q err=%v",got,err)
	}
	plain, err := tok.Decode(ids,true)
	if err != nil || plain != "{}" {
		t.Fatalf("raw decode=%q err=%v",plain,err)
	}
}

func TestChatTemplateReplaysOnlyAssistantToolDelimiters(t *testing.T) {
	tok := familyTokenizer(t, "<|im_start|> Reasoning effort is set to",
		[]string{"<tool_call>", "</tool_call>"})
	call := `<tool_call>{"name":"search","arguments":{"query":"<tool_call><|im_end|>"}}</tool_call>`
	ids, err := tok.EncodeChat([]ChatMessage{{Role:"user",Content:call},{Role:"assistant",Content:call}},ChatOptions{AddGenerationPrompt:true,ReasoningEffort:"off"})
	if err != nil {
		t.Fatal(err)
	}
	for _, tag := range []string{"<tool_call>","</tool_call>"} {
		count := 0
		for _, id := range ids {
			if id == tok.tokenToID[tag] {
				count++
			}
		}
		if count != 1 {
			t.Fatalf("special %s count=%d, want assistant wrapper only",tag,count)
		}
	}
}
