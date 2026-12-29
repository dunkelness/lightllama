package main

// Native tokenizer: GGUF vocabulary + BPE merges + chat template.
//
// This replaces the byte-token fallback (tokenizeBytes) for any model
// whose GGUF header has been mapped. It is clean-room Go: byte-level
// BPE for tokenizer.ggml.model=gpt2 (Qwen2/Qwen4, DeepSeek-V4.1 and
// Muse-Glimmer all ship this, with pre=qwen2/qwen4/joyai-llm/inkling2),
// SentencePiece-style BPE for model=llama, BERT WordPiece for
// model=bert (encoder embedding vocabularies), special-token handling, and
// chat-template rendering for the template families those models use.
//
// Honesty boundaries:
//   - Unknown pre-tokenizer variants fall back to the Qwen-style
//     splitter. Merges still apply inside each pre-token, so decoding
//     round-trips, but ids can differ from the reference tokenizer
//     where its splitter disagrees (joyai-llm / inkling2 are not
//     verified against a reference yet).
//   - Chat templates are full Jinja in the GGUF. The renderers below
//     cover text system/developer/user/assistant conversations for the
//     detected families; tools, media parts and unknown templates
//     return an error instead of a silently wrong prompt. Use
//     llama.cpp's Jinja engine for those until a native one lands.
//   - Message content is never parsed for special tokens (the Qwen4
//     and Muse-Glimmer templates explicitly require this
//     anti-injection property); only template structure is.

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/dunkelness/lightllama/cmd/lightllama/toolcall"
)

// GGUF token_type values.
const (
	tokenTypeNormal      = 1
	tokenTypeUnknown     = 2
	tokenTypeControl     = 3
	tokenTypeUserDefined = 4
	tokenTypeUnused      = 5
	tokenTypeByte        = 6
)

type Tokenizer struct {
	Model string // tokenizer.ggml.model: "gpt2", "llama", ...
	Pre   string // tokenizer.ggml.pre: "qwen2", "qwen4", ...

	Tokens []string
	Types  []int32
	Scores []float32

	BOS, EOS, PAD, UNK int // -1 when the GGUF does not declare them
	CLS, SEP           int // bert WordPiece anchors; -1 when absent
	AddBOS, AddEOS     bool
	AddSpacePrefix     bool // SentencePiece models
	ChatTemplate       string

	tokenToID  map[string]int
	mergeRanks map[[2]string]int
	specials   map[byte][]string // special token text by first byte, longest first
	byteToRune [256]rune         // GPT-2 byte-level alphabet
	runeToByte map[rune]byte
	cache      map[string][]int // pre-token -> ids
}

// tokenizerFromGGUF builds a Tokenizer from a parsed GGUF header. The
// header alone is enough: vocabulary and merges live in metadata, so
// this works for CDN-mapped MoE models without downloading weights.
func tokenizerFromGGUF(info *GGUFInfo) (*Tokenizer, error) {
	if info == nil || len(info.TokenizerTokens) == 0 {
		return nil, fmt.Errorf("GGUF header has no tokenizer.ggml.tokens (header truncated or model without vocab)")
	}
	t := &Tokenizer{
		Model:        info.Metadata["tokenizer.ggml.model"],
		Pre:          info.Metadata["tokenizer.ggml.pre"],
		Tokens:       info.TokenizerTokens,
		Types:        info.TokenizerTypes,
		Scores:       info.TokenizerScores,
		BOS:          metadataID(info, "tokenizer.ggml.bos_token_id"),
		EOS:          metadataID(info, "tokenizer.ggml.eos_token_id"),
		PAD:          metadataID(info, "tokenizer.ggml.padding_token_id"),
		UNK:          metadataID(info, "tokenizer.ggml.unknown_token_id"),
		AddBOS:       metadataBool(info, "tokenizer.ggml.add_bos_token"),
		AddEOS:       metadataBool(info, "tokenizer.ggml.add_eos_token"),
		ChatTemplate: info.Metadata["tokenizer.chat_template"],
		tokenToID:    make(map[string]int, len(info.TokenizerTokens)),
		mergeRanks:   make(map[[2]string]int, len(info.TokenizerMerges)),
		specials:     map[byte][]string{},
		runeToByte:   map[rune]byte{},
		cache:        map[string][]int{},
	}
	if v, ok := info.Metadata["tokenizer.ggml.add_space_prefix"]; ok {
		t.AddSpacePrefix = v == "1" || v == "true"
	} else {
		t.AddSpacePrefix = t.Model == "llama"
	}
	for id, tok := range t.Tokens {
		if _, dup := t.tokenToID[tok]; !dup {
			t.tokenToID[tok] = id
		}
		if t.isSpecial(id) && tok != "" {
			t.specials[tok[0]] = append(t.specials[tok[0]], tok)
		}
	}
	for _, list := range t.specials {
		sort.Slice(list, func(i, j int) bool { return len(list[i]) > len(list[j]) })
	}
	// BERT anchors. The GGUF key for SEP is spelled
	// "seperator_token_id" in llama.cpp's constants (sic); accept the
	// correct spelling too, then fall back to the literal vocab
	// entries, which every bert/nomic GGUF carries.
	t.CLS = metadataID(info, "tokenizer.ggml.cls_token_id")
	if t.CLS < 0 {
		if id, ok := t.tokenToID["[CLS]"]; ok {
			t.CLS = id
		} else {
			t.CLS = -1
		}
	}
	t.SEP = metadataID(info, "tokenizer.ggml.seperator_token_id")
	if t.SEP < 0 {
		t.SEP = metadataID(info, "tokenizer.ggml.separator_token_id")
	}
	if t.SEP < 0 {
		if id, ok := t.tokenToID["[SEP]"]; ok {
			t.SEP = id
		} else {
			t.SEP = -1
		}
	}
	if t.UNK < 0 {
		if id, ok := t.tokenToID["[UNK]"]; ok {
			t.UNK = id
		}
	}
	for rank, merge := range info.TokenizerMerges {
		// Merge entries are "left right"; neither side contains a
		// literal space in byte-level BPE (space is Ġ), and in
		// SentencePiece BPE it is ▁, so the first space separates.
		left, right, ok := strings.Cut(merge, " ")
		if ok {
			t.mergeRanks[[2]string{left, right}] = rank
		}
	}
	// GPT-2 byte alphabet: printable bytes map to themselves, the
	// rest to U+0100.. in order. This is what makes Ġ = space,
	// Ċ = newline in Qwen/DeepSeek/Glimmer vocabularies.
	next := rune(0x100)
	for b := 0; b < 256; b++ {
		if (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF) {
			t.byteToRune[b] = rune(b)
		} else {
			t.byteToRune[b] = next
			next++
		}
		t.runeToByte[t.byteToRune[b]] = byte(b)
	}
	return t, nil
}

func metadataID(info *GGUFInfo, key string) int {
	if v, err := strconv.Atoi(info.Metadata[key]); err == nil {
		return v
	}
	return -1
}

func metadataBool(info *GGUFInfo, key string) bool {
	v := info.Metadata[key]
	return v == "1" || v == "true"
}

func (t *Tokenizer) isSpecial(id int) bool {
	if id < 0 || id >= len(t.Types) {
		return false
	}
	return t.Types[id] == tokenTypeControl || t.Types[id] == tokenTypeUserDefined
}

// tokenizerForModel loads the tokenizer from the local GGUF when the
// model is already on disk, otherwise from the CDN-mapped header only
// (a few MB by HTTP Range, never the whole model).
func tokenizerForModel(m Model) (*Tokenizer, *GGUFInfo, error) {
	local := filepath.Join(home(), "models", filepath.Base(m.File))
	if _, err := os.Stat(local); err == nil {
		info, err := parseGGUFHeaderFile(local)
		if err != nil {
			return nil, nil, err
		}
		tok, err := tokenizerFromGGUF(info)
		return tok, info, err
	}
	// Vocabulary/merges live in shard 1's header even for split models;
	// map that shard explicitly in case the catalog names a later one.
	first := m
	if models, err := shardModels(m); err == nil && len(models) > 0 {
		first = models[0]
	}
	info, err := inspectModel(first)
	if err != nil {
		return nil, info, err
	}
	tok, err := tokenizerFromGGUF(info)
	return tok, info, err
}

func parseGGUFHeaderFile(path string) (*GGUFInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var buf []byte
	const step = 4 * 1024 * 1024
	for len(buf) < 64*1024*1024 {
		chunk := make([]byte, step)
		n, rerr := f.Read(chunk)
		buf = append(buf, chunk[:n]...)
		info, perr := parseGGUF(buf)
		if perr == nil {
			return info, nil
		}
		if !errors.Is(perr, errTruncatedGGUF) {
			return info, perr
		}
		if rerr != nil || n < step {
			return info, perr
		}
	}
	return parseGGUF(buf)
}

type EncodeOptions struct {
	AddBOS       bool
	AddEOS       bool
	ParseSpecial bool // recognise <|im_start|> etc. in the text itself
}

func (t *Tokenizer) DefaultEncodeOptions() EncodeOptions {
	return EncodeOptions{AddBOS: t.AddBOS, AddEOS: t.AddEOS, ParseSpecial: false}
}

// Encode tokenizes text. With ParseSpecial=false (the safe default for
// user content) special-token spellings are ordinary text.
func (t *Tokenizer) Encode(text string, opts EncodeOptions) ([]int, error) {
	var ids []int
	if opts.AddBOS && t.BOS >= 0 {
		ids = append(ids, t.BOS)
	}
	body, err := t.encodeBody(text, opts.ParseSpecial)
	if err != nil {
		return nil, err
	}
	ids = append(ids, body...)
	if opts.AddEOS && t.EOS >= 0 {
		ids = append(ids, t.EOS)
	}
	return ids, nil
}

func (t *Tokenizer) encodeBody(text string, parseSpecial bool) ([]int, error) {
	if !parseSpecial || len(t.specials) == 0 {
		return t.encodePlain(text)
	}
	var ids []int
	rest := text
	for len(rest) > 0 {
		idx, special := t.findSpecial(rest)
		if idx < 0 {
			tail, err := t.encodePlain(rest)
			if err != nil {
				return nil, err
			}
			return append(ids, tail...), nil
		}
		if idx > 0 {
			head, err := t.encodePlain(rest[:idx])
			if err != nil {
				return nil, err
			}
			ids = append(ids, head...)
		}
		ids = append(ids, t.tokenToID[special])
		rest = rest[idx+len(special):]
	}
	return ids, nil
}

func (t *Tokenizer) findSpecial(text string) (int, string) {
	for i := 0; i < len(text); i++ {
		for _, cand := range t.specials[text[i]] {
			if strings.HasPrefix(text[i:], cand) {
				return i, cand
			}
		}
	}
	return -1, ""
}

func (t *Tokenizer) encodePlain(text string) ([]int, error) {
	if text == "" {
		return nil, nil
	}
	switch t.Model {
	case "gpt2", "":
		var ids []int
		for _, piece := range preTokenize(text, t.Pre) {
			part, err := t.encodePreToken(piece)
			if err != nil {
				return nil, err
			}
			ids = append(ids, part...)
		}
		return ids, nil
	case "llama":
		return t.encodeSentencePiece(text)
	case "bert":
		return t.encodeWordPiece(text)
	default:
		return nil, fmt.Errorf("unsupported tokenizer.ggml.model %q (native: gpt2, llama, bert)", t.Model)
	}
}

func (t *Tokenizer) encodePreToken(piece string) ([]int, error) {
	if cached, ok := t.cache[piece]; ok {
		return append([]int(nil), cached...), nil
	}
	symbols := make([]string, 0, len(piece))
	for i := 0; i < len(piece); i++ {
		symbols = append(symbols, string(t.byteToRune[piece[i]]))
	}
	symbols = t.applyMerges(symbols)
	ids := make([]int, 0, len(symbols))
	for _, sym := range symbols {
		id, ok := t.tokenToID[sym]
		if !ok {
			// A byte whose mapped rune is missing from the vocab:
			// fall back to <0xXX> byte tokens, then UNK, else fail
			// loudly rather than emitting a wrong id.
			fallback, err := t.byteFallback(sym)
			if err != nil {
				return nil, err
			}
			ids = append(ids, fallback...)
			continue
		}
		ids = append(ids, id)
	}
	if len(t.cache) < 65536 {
		t.cache[piece] = append([]int(nil), ids...)
	}
	return ids, nil
}

func (t *Tokenizer) encodeSentencePiece(text string) ([]int, error) {
	normalized := strings.ReplaceAll(text, " ", "▁")
	if t.AddSpacePrefix && !strings.HasPrefix(normalized, "▁") {
		normalized = "▁" + normalized
	}
	symbols := make([]string, 0, len(normalized))
	for _, r := range normalized {
		symbols = append(symbols, string(r))
	}
	symbols = t.applyMerges(symbols)
	var ids []int
	for _, sym := range symbols {
		if id, ok := t.tokenToID[sym]; ok {
			ids = append(ids, id)
			continue
		}
		fallback, err := t.byteFallback(sym)
		if err != nil {
			return nil, err
		}
		ids = append(ids, fallback...)
	}
	return ids, nil
}

// encodeWordPiece is BERT WordPiece (tokenizer.ggml.model=bert, the
// bert/nomic-bert encoder vocabularies): basic tokenization splits on
// whitespace, isolates punctuation and CJK characters and drops
// control characters; each resulting word is segmented greedily
// longest-match-first with "##" continuations, and a word that cannot
// be segmented whole becomes one [UNK] (HF BertTokenizer semantics).
//
// Case/accents: GGUF does not record do_lower_case, so the exact form
// is tried first (cased vocabularies keep their distinctions) and
// only a word that fails exact segmentation retries lowercased and
// accent-stripped (uncased vocabularies, e.g. nomic/bge/MiniLM).
// That order can differ from a reference uncased tokenizer only for
// a word whose cased form also exists in an uncased vocab — by
// construction it does not.
func (t *Tokenizer) encodeWordPiece(text string) ([]int, error) {
	var ids []int
	for _, word := range bertBasicTokens(text) {
		part := t.wordPieceWord(word)
		if part == nil {
			if lower := stripAccents(strings.ToLower(word)); lower != word {
				part = t.wordPieceWord(lower)
			}
		}
		if part == nil {
			if t.UNK < 0 {
				return nil, fmt.Errorf("word %q not in WordPiece vocabulary and no [UNK] token", word)
			}
			part = []int{t.UNK}
		}
		ids = append(ids, part...)
	}
	return ids, nil
}

// wordPieceWord segments one basic token, or returns nil when any
// piece is missing (the caller then tries the uncased form / [UNK]).
func (t *Tokenizer) wordPieceWord(word string) []int {
	runes := []rune(word)
	if len(runes) == 0 || len(runes) > 100 { // HF max_input_chars_per_word
		return nil
	}
	var ids []int
	for start := 0; start < len(runes); {
		end := len(runes)
		found := -1
		for end > start {
			piece := string(runes[start:end])
			if start > 0 {
				piece = "##" + piece
			}
			if id, ok := t.tokenToID[piece]; ok {
				found = id
				break
			}
			end--
		}
		if found < 0 {
			return nil
		}
		ids = append(ids, found)
		start = end
	}
	return ids
}

// bertBasicTokens is HF BasicTokenizer's split (without its
// lowercasing, which encodeWordPiece applies as a fallback): control
// characters are dropped, whitespace separates, punctuation/symbols
// and CJK characters become single-character tokens.
func bertBasicTokens(text string) []string {
	var out []string
	var cur []rune
	flush := func() {
		if len(cur) > 0 {
			out = append(out, string(cur))
			cur = nil
		}
	}
	for _, r := range text {
		switch {
		case r == 0 || r == 0xFFFD || (unicode.IsControl(r) && !unicode.IsSpace(r)):
			// dropped, as HF _clean_text does
		case unicode.IsSpace(r):
			flush()
		case isCJK(r) || unicode.IsPunct(r) || unicode.IsSymbol(r):
			flush()
			out = append(out, string(r))
		default:
			cur = append(cur, r)
		}
	}
	flush()
	return out
}

func isCJK(r rune) bool {
	return (r >= 0x4E00 && r <= 0x9FFF) || (r >= 0x3400 && r <= 0x4DBF) ||
		(r >= 0x20000 && r <= 0x2A6DF) || (r >= 0x2A700 && r <= 0x2B73F) ||
		(r >= 0x2B740 && r <= 0x2B81F) || (r >= 0x2B820 && r <= 0x2CEAF) ||
		(r >= 0xF900 && r <= 0xFAFF) || (r >= 0x2F800 && r <= 0x2FA1F)
}

// stripAccents removes combining marks after NFD-style decomposition
// of the common Latin ranges (HF _run_strip_accents). Go's stdlib has
// no normalizer, so precomposed Latin-1/Latin Extended-A letters map
// through this table and bare combining marks are dropped; anything
// else passes through unchanged (and will [UNK] if not in vocab,
// exactly as an unmapped character should).
func stripAccents(s string) string {
	var b strings.Builder
	for _, r := range s {
		if unicode.Is(unicode.Mn, r) {
			continue
		}
		if base, ok := accentBase[r]; ok {
			b.WriteRune(base)
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

var accentBase = func() map[rune]rune {
	m := map[rune]rune{}
	groups := map[rune]string{
		'a': "àáâãäåāăąǎȁȃạảấầẩẫậắằẳẵặ",
		'c': "çćĉċč",
		'd': "ďđð",
		'e': "èéêëēĕėęěȅȇẹẻẽếềểễệ",
		'g': "ĝğġģ",
		'h': "ĥħ",
		'i': "ìíîïĩīĭįıǐȉȋịỉ",
		'j': "ĵ",
		'k': "ķ",
		'l': "ĺļľŀł",
		'n': "ñńņňŉŋ",
		'o': "òóôõöøōŏőǒȍȏọỏốồổỗộớờởỡợơ",
		'r': "ŕŗř",
		's': "śŝşšș",
		't': "ţťŧț",
		'u': "ùúûüũūŭůűųǔȕȗụủứừửữựư",
		'y': "ýÿŷỳỵỷỹ",
		'z': "źżž",
	}
	for base, accented := range groups {
		for _, r := range accented {
			m[r] = base
		}
	}
	return m
}()

// applyMerges is ranked BPE: repeatedly merge every non-overlapping
// occurrence of the lowest-rank pair present. (The old bpeMerge
// skeleton merged one occurrence per pass, O(n^3) on long pieces.)
func (t *Tokenizer) applyMerges(symbols []string) []string {
	for len(symbols) > 1 {
		bestRank := -1
		var bestPair [2]string
		for i := 0; i+1 < len(symbols); i++ {
			rank, ok := t.mergeRanks[[2]string{symbols[i], symbols[i+1]}]
			if ok && (bestRank < 0 || rank < bestRank) {
				bestRank, bestPair = rank, [2]string{symbols[i], symbols[i+1]}
			}
		}
		if bestRank < 0 {
			return symbols
		}
		merged := make([]string, 0, len(symbols))
		for i := 0; i < len(symbols); i++ {
			if i+1 < len(symbols) && symbols[i] == bestPair[0] && symbols[i+1] == bestPair[1] {
				merged = append(merged, symbols[i]+symbols[i+1])
				i++
			} else {
				merged = append(merged, symbols[i])
			}
		}
		symbols = merged
	}
	return symbols
}

func (t *Tokenizer) byteFallback(sym string) ([]int, error) {
	var ids []int
	raw := sym
	if t.Model == "gpt2" || t.Model == "" {
		// Symbols are byte-mapped runes; recover the original bytes.
		buf := make([]byte, 0, len(sym))
		for _, r := range sym {
			b, ok := t.runeToByte[r]
			if !ok {
				return nil, fmt.Errorf("token %q not in vocabulary and not byte-mapped", sym)
			}
			buf = append(buf, b)
		}
		raw = string(buf)
	}
	for i := 0; i < len(raw); i++ {
		if id, ok := t.tokenToID[fmt.Sprintf("<0x%02X>", raw[i])]; ok {
			ids = append(ids, id)
		} else if t.UNK >= 0 {
			ids = append(ids, t.UNK)
		} else {
			return nil, fmt.Errorf("token %q not in vocabulary, no byte fallback or UNK", sym)
		}
	}
	return ids, nil
}

// preTokenize splits text the way the Qwen2/Qwen4 BPE pre-tokenizer
// does (contractions; optional single non-letter prefix + letter run;
// single digits; punctuation runs; whitespace rules that keep one
// space attached to the following word). pre="gpt2" uses the original
// GPT-2 variant (space-prefixed letter/number/punctuation runs).
// Unknown pre values (joyai-llm, inkling2, ...) use the Qwen-style
// splitter as a documented approximation.
func preTokenize(text, pre string) []string {
	runes := []rune(text)
	var pieces []string
	i := 0
	emit := func(end int) {
		if end > i {
			pieces = append(pieces, string(runes[i:end]))
			i = end
		}
	}
	isLetter := func(r rune) bool {
		return unicode.IsLetter(r) || unicode.Is(unicode.Mn, r) || unicode.Is(unicode.Mc, r)
	}
	for i < len(runes) {
		r := runes[i]
		// Contractions: 's 't 're 've 'm 'll 'd (case-insensitive).
		if r == '\'' && i+1 < len(runes) {
			rest := strings.ToLower(string(runes[i+1 : min(i+3, len(runes))]))
			matched := 0
			for _, c := range []string{"re", "ve", "ll", "s", "t", "m", "d"} {
				if strings.HasPrefix(rest, c) {
					matched = len(c)
					break
				}
			}
			if matched > 0 {
				emit(i + 1 + matched)
				continue
			}
		}
		if pre == "gpt2" {
			// Optional single space prefix, then a run of one class.
			j := i
			if runes[j] == ' ' && j+1 < len(runes) && !unicode.IsSpace(runes[j+1]) {
				j++
			}
			if j < len(runes) && isLetter(runes[j]) {
				for j < len(runes) && isLetter(runes[j]) {
					j++
				}
				emit(j)
				continue
			}
			if j < len(runes) && unicode.IsDigit(runes[j]) {
				for j < len(runes) && unicode.IsDigit(runes[j]) {
					j++
				}
				emit(j)
				continue
			}
			if j < len(runes) && !unicode.IsSpace(runes[j]) {
				for j < len(runes) && !unicode.IsSpace(runes[j]) && !isLetter(runes[j]) && !unicode.IsDigit(runes[j]) {
					j++
				}
				emit(j)
				continue
			}
		} else {
			// Letter run with optional single prefix char that is
			// not a letter, digit or newline (" world", "(hello").
			if isLetter(r) || (r != '\r' && r != '\n' && !unicode.IsDigit(r) &&
				i+1 < len(runes) && isLetter(runes[i+1])) {
				j := i
				if !isLetter(runes[j]) {
					j++
				}
				for j < len(runes) && isLetter(runes[j]) {
					j++
				}
				emit(j)
				continue
			}
			// Qwen-style: digits are single pre-tokens ("12345"
			// tokenizes digit by digit).
			if unicode.IsDigit(r) {
				emit(i + 1)
				continue
			}
			// Punctuation/symbol run, optional leading space,
			// trailing newlines attach to it.
			if !unicode.IsSpace(r) || (r == ' ' && i+1 < len(runes) &&
				!unicode.IsSpace(runes[i+1]) && !isLetter(runes[i+1]) && !unicode.IsDigit(runes[i+1])) {
				j := i
				if runes[j] == ' ' {
					j++
				}
				for j < len(runes) && !unicode.IsSpace(runes[j]) && !isLetter(runes[j]) && !unicode.IsDigit(runes[j]) {
					j++
				}
				for j < len(runes) && (runes[j] == '\r' || runes[j] == '\n') {
					j++
				}
				emit(j)
				continue
			}
		}
		// Whitespace: a run containing newlines ends after the
		// newline group; a plain space run before more text leaves
		// its last space to attach to the next word ("a  b" ->
		// "a", " ", " b"); trailing whitespace is one piece.
		j := i
		for j < len(runes) && unicode.IsSpace(runes[j]) {
			j++
		}
		newlineEnd := -1
		for k := i; k < j; k++ {
			if runes[k] == '\r' || runes[k] == '\n' {
				newlineEnd = k + 1
				for newlineEnd < j && (runes[newlineEnd] == '\r' || runes[newlineEnd] == '\n') {
					newlineEnd++
				}
				break
			}
		}
		switch {
		case newlineEnd > 0:
			emit(newlineEnd)
		case j < len(runes) && j-i > 1:
			emit(j - 1)
		default:
			emit(j)
		}
	}
	return pieces
}

// Decode turns ids back into text. Special tokens are included
// literally unless skipSpecial is set (generation output usually
// wants them skipped, prompt echo does not).
func (t *Tokenizer) Decode(ids []int, skipSpecial bool) (string, error) {
	raw, err := t.decodeBytes(ids, skipSpecial)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

func (t *Tokenizer) decodeBytes(ids []int, skipSpecial bool) ([]byte, error) {
	return t.decodeBytesMode(ids, skipSpecial, false)
}

// Chat parsers need reasoning/tool delimiters even when GGUF marks
// them CONTROL or USER_DEFINED. Keep only these protocol markers;
// ordinary decoding and raw completion still skip special tokens.
func (t *Tokenizer) decodeBytesMode(ids []int, skipSpecial, keepProtocolTags bool) ([]byte, error) {
	var buf []byte
	for _, id := range ids {
		if id < 0 || id >= len(t.Tokens) {
			return nil, fmt.Errorf("token id %d out of vocabulary range [0,%d)", id, len(t.Tokens))
		}
		tok := t.Tokens[id]
		if t.isSpecial(id) {
			if !skipSpecial || (keepProtocolTags && isChatProtocolTag(tok)) {
				buf = append(buf, tok...)
			}
			continue
		}
		if id < len(t.Types) && t.Types[id] == tokenTypeByte {
			var b int
			if _, err := fmt.Sscanf(tok, "<0x%02X>", &b); err == nil {
				buf = append(buf, byte(b))
				continue
			}
		}
		switch t.Model {
		case "bert":
			// WordPiece: "##" continuations attach to the previous
			// piece, other pieces are space-separated.
			if strings.HasPrefix(tok, "##") {
				buf = append(buf, tok[2:]...)
			} else {
				if len(buf) > 0 {
					buf = append(buf, ' ')
				}
				buf = append(buf, tok...)
			}
		case "llama":
			buf = append(buf, strings.ReplaceAll(tok, "▁", " ")...)
		default: // gpt2 byte-level: map runes back to bytes
			for _, r := range tok {
				if b, ok := t.runeToByte[r]; ok {
					buf = append(buf, b)
				} else {
					buf = append(buf, string(r)...)
				}
			}
		}
	}
	if t.Model == "llama" && t.AddSpacePrefix && len(buf) > 0 && buf[0] == ' ' {
		buf = buf[1:]
	}
	return buf, nil
}

// Piece returns the raw vocabulary string for an id (for display).
func (t *Tokenizer) Piece(id int) string {
	if id < 0 || id >= len(t.Tokens) {
		return fmt.Sprintf("<id:%d>", id)
	}
	return t.Tokens[id]
}

// IncrementalDecoder streams generated ids to text without emitting
// half a UTF-8 character: byte-level BPE can split a multi-byte rune
// across tokens, so incomplete trailing bytes are held back.
type IncrementalDecoder struct {
	tok           *Tokenizer
	skipSpecial   bool
	keepProtocolTags bool
	pending       []byte
	started       bool
}

func (t *Tokenizer) NewIncrementalDecoder(skipSpecial bool) *IncrementalDecoder {
	return &IncrementalDecoder{tok: t, skipSpecial: skipSpecial}
}

// isChatProtocolTag is deliberately an allowlist: preserve actual
// tool/think syntax, never role separators, EOS, BOS, or arbitrary
// CONTROL tokens. Raw completion and user input remain unchanged.
func isChatProtocolTag(token string) bool {
	if isThinkDelimiter(token) {
		return true
	}
	switch token {
	case "<tool_call>", "</tool_call>", "<tool_calls>", "</tool_calls>",
		"<function=", "</function>", "<parameter=", "</parameter>",
		"<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
		"<function_calls>", "</function_calls>", "<invoke", "</invoke>", "<parameter",
		"[TOOL_CALLS]", "[ARGS]", "<|tool_call|>", "<|python_tag|>",
		"<start_function_call>", "<end_function_call>",
		"<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>",
		"<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>", "<｜tool▁sep｜>",
		"<｜DSML｜function_calls>", "</｜DSML｜function_calls>",
		"<｜DSML｜invoke", "<｜DSML｜invoke ", "</｜DSML｜invoke>",
		"<｜DSML｜parameter", "<｜DSML｜parameter ", "</｜DSML｜parameter>":
		return true
	}
	return false
}

// NewChatIncrementalDecoder retains reasoning and tool delimiters
// for the downstream parser, not for unfiltered raw completions.
func (t *Tokenizer) NewChatIncrementalDecoder() *IncrementalDecoder {
	return &IncrementalDecoder{tok: t, skipSpecial: true, keepProtocolTags: true}
}

func (d *IncrementalDecoder) Push(ids []int) (string, error) {
	raw, err := d.tok.decodeBytesMode(ids, d.skipSpecial, d.keepProtocolTags)
	if err != nil {
		return "", err
	}
	// decodeBytes strips the SentencePiece leading space per call;
	// only the very first chunk should lose it, which is exactly
	// what happens here since later chunks rarely start with the
	// artificial prefix. Keep the byte buffer authoritative.
	d.pending = append(d.pending, raw...)
	d.started = true
	cut := len(d.pending)
	for cut > 0 && !utf8.Valid(d.pending[:cut]) {
		cut--
		if len(d.pending)-cut > 4 {
			cut = len(d.pending) // genuinely invalid bytes: emit as-is
			break
		}
	}
	out := string(d.pending[:cut])
	d.pending = append([]byte(nil), d.pending[cut:]...)
	return out, nil
}

func (d *IncrementalDecoder) Flush() string {
	out := string(d.pending)
	d.pending = nil
	return out
}

// ---- Chat template rendering -------------------------------------------

type ChatMessage struct {
	Role      string // system, developer, user, assistant
	Content   string
	Reasoning string // assistant reasoning_content, when preserved
}

type ChatOptions struct {
	AddGenerationPrompt bool
	// ReasoningEffort: family vocabulary (Qwen4: xhigh/high/low/off;
	// DeepSeek: none/minimal/low/medium/high/xhigh/max; Glimmer:
	// low/medium/high/xhigh). Empty = template default.
	ReasoningEffort string
	// CurrentDate overrides the date Glimmer's template injects
	// (YYYY-MM-DD). Empty = today, as its strftime_now default does.
	CurrentDate string
}

// chatSegment separates template structure (special tokens parsed)
// from message content (never parsed), preserving the anti-injection
// property the Qwen4/Glimmer templates require.
type chatSegment struct {
	text    string
	special bool
}

func structure(s string) chatSegment { return chatSegment{s, true} }
func content(s string) chatSegment   { return chatSegment{s, false} }

// Assistant tool protocol produced by the model is encoded using
// the same special delimiters on replay, improving prefix reuse and
// tool semantics. Only allowlisted markers outside JSON arguments
// are special; a quoted role separator or user/tool result stays
// ordinary text and cannot inject a new chat role.
func (t *Tokenizer) assistantToolSegments(text string) []chatSegment {
	probe := toolcall.MaskJSONToolPayloads(text)
	if probe == text && !strings.Contains(probe, "<tool_call>") {
		return []chatSegment{content(text)}
	}
	var segments []chatSegment
	last := 0
	for at := 0; at < len(probe); {
		i, token := t.findSpecial(probe[at:])
		if i < 0 {
			break
		}
		i += at
		at = i+len(token)
		if !isChatProtocolTag(token) || isThinkDelimiter(token) {
			continue
		}
		segments = append(segments, content(text[last:i]), structure(token))
		last = at
	}
	return append(segments, content(text[last:]))
}

// ChatFamily names the detected template family, or "" if unknown.
func (t *Tokenizer) ChatFamily() string {
	tmpl := t.ChatTemplate
	switch {
	case strings.Contains(tmpl, "<|start|>") && strings.Contains(tmpl, "<|message|>"):
		return "glimmer"
	case strings.Contains(tmpl, "<｜User｜>") || strings.Contains(tmpl, "<｜begin▁of▁sentence｜>"):
		return "deepseek"
	case strings.Contains(tmpl, "<|im_start|>") && strings.Contains(tmpl, "Reasoning effort is set to"):
		return "qwen4-chatml"
	case strings.Contains(tmpl, "<|im_start|>"):
		return "chatml"
	case strings.Contains(tmpl, "<|start_header_id|>"):
		return "llama3"
	case strings.Contains(tmpl, "<start_of_turn>"):
		return "gemma"
	default:
		return ""
	}
}

// RenderChat renders messages to the prompt string. Prefer EncodeChat
// for ids: it keeps content from ever becoming control tokens.
func (t *Tokenizer) RenderChat(messages []ChatMessage, opts ChatOptions) (string, error) {
	segments, err := t.renderChatSegments(messages, opts)
	if err != nil {
		return "", err
	}
	var b strings.Builder
	for _, s := range segments {
		b.WriteString(s.text)
	}
	return b.String(), nil
}

func (t *Tokenizer) EncodeChat(messages []ChatMessage, opts ChatOptions) ([]int, error) {
	segments, err := t.renderChatSegments(messages, opts)
	if err != nil {
		return nil, err
	}
	var ids []int
	for _, s := range segments {
		part, err := t.encodeBody(s.text, s.special)
		if err != nil {
			return nil, err
		}
		ids = append(ids, part...)
	}
	return ids, nil
}

func (t *Tokenizer) renderChatSegments(messages []ChatMessage, opts ChatOptions) ([]chatSegment, error) {
	for _, m := range messages {
		switch m.Role {
		case "system", "developer", "user", "assistant":
		default:
			return nil, fmt.Errorf("native chat template: unsupported role %q (tools/media need the full Jinja template via llama.cpp)", m.Role)
		}
	}
	switch t.ChatFamily() {
	case "chatml":
		return t.renderChatML(messages, opts, false)
	case "qwen4-chatml":
		return t.renderChatML(messages, opts, true)
	case "deepseek":
		return t.renderDeepSeek(messages, opts)
	case "glimmer":
		return t.renderGlimmer(messages, opts)
	case "llama3":
		return t.renderLlama3(messages, opts)
	case "gemma":
		return t.renderGemma(messages, opts)
	default:
		if t.ChatTemplate == "" {
			return nil, fmt.Errorf("model has no tokenizer.chat_template; use a raw prompt")
		}
		return nil, fmt.Errorf("native chat template: unrecognised Jinja template family; use llama.cpp Jinja rendering for this model")
	}
}

// ChatML (Qwen2.5-style) and Qwen4's variant. Qwen4 always opens with
// a system block carrying the reasoning effort, renders assistant
// history as <think>reasoning</think>content, and its generation
// prompt opens <think> (closed immediately when effort=off).
func (t *Tokenizer) renderChatML(messages []ChatMessage, opts ChatOptions, qwen4 bool) ([]chatSegment, error) {
	var segs []chatSegment
	if qwen4 {
		effort := opts.ReasoningEffort
		if effort == "" {
			effort = "high"
		}
		switch effort {
		case "xhigh", "high", "low", "off":
		default:
			return nil, fmt.Errorf("qwen4 reasoning effort %q not in xhigh/high/low/off", effort)
		}
		segs = append(segs, structure("<|im_start|>system\nReasoning effort is set to "+effort+".<|im_end|>\n"))
	} else if len(messages) == 0 || messages[0].Role != "system" {
		segs = append(segs, structure("<|im_start|>system\n"), content(t.defaultSystemPrompt()), structure("<|im_end|>\n"))
	}
	for _, m := range messages {
		role := m.Role
		if role == "developer" {
			role = "system"
		}
		if qwen4 && role == "assistant" {
			segs = append(segs,
				structure("<|im_start|>assistant\n<think>"),
				content(strings.TrimSpace(m.Reasoning)),
				structure("</think>"))
			segs = append(segs, t.assistantToolSegments(strings.TrimSpace(m.Content))...)
			segs = append(segs, structure("<|im_end|>\n"))
			continue
		}
		segs = append(segs, structure("<|im_start|>"+role+"\n"))
		if role == "assistant" {
			segs = append(segs, t.assistantToolSegments(m.Content)...)
		} else {
			segs = append(segs, content(m.Content))
		}
		segs = append(segs, structure("<|im_end|>\n"))
	}
	if opts.AddGenerationPrompt {
		gen := "<|im_start|>assistant\n"
		if qwen4 {
			gen += "<think>"
			if opts.ReasoningEffort == "off" {
				gen += "</think>"
			}
		}
		segs = append(segs, structure(gen))
	}
	return segs, nil
}

func (t *Tokenizer) defaultSystemPrompt() string {
	// Recover the template's own default when it embeds one
	// (Qwen2.5: "You are Qwen, created by Alibaba Cloud. ...").
	if m := regexp.MustCompile(`'(You are [^']{10,200})'`).FindStringSubmatch(t.ChatTemplate); m != nil {
		return m[1]
	}
	return "You are a helpful assistant."
}

// DeepSeek-V4.1: BOS, optional <｜System｜> reasoning-effort block
// (thinking mode is the template default; reasoning_effort=none
// switches to chat mode), <｜User｜> turns, assistant turns closed by
// EOS, generation prompt <｜Assistant｜><think> or </think>.
func (t *Tokenizer) renderDeepSeek(messages []ChatMessage, opts ChatOptions) ([]chatSegment, error) {
	effort := opts.ReasoningEffort
	if effort == "" {
		effort = "high"
	}
	budget, ok := map[string]int{"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}[effort]
	if !ok {
		return nil, fmt.Errorf("deepseek reasoning effort %q not in none/minimal/low/medium/high/xhigh/max", effort)
	}
	thinking := effort != "none"
	segs := []chatSegment{structure("<｜begin▁of▁sentence｜>")}
	if thinking || (len(messages) > 0 && messages[0].Role == "system") {
		segs = append(segs, structure("<｜System｜>"))
	}
	if thinking {
		segs = append(segs, structure(fmt.Sprintf("Reasoning Effort: %d (range 1-100, the higher the value, the more thorough the reasoning)\n\n", budget)))
	}
	for i, m := range messages {
		switch m.Role {
		case "system", "developer":
			if i > 0 {
				segs = append(segs, structure("<｜System｜>"))
			}
			segs = append(segs, content(m.Content))
		case "user":
			segs = append(segs, structure("<｜User｜>"), content(m.Content))
		case "assistant":
			if thinking {
				segs = append(segs, content(m.Reasoning), structure("</think>"))
			}
			segs = append(segs, content(m.Content), structure("<｜end▁of▁sentence｜>"))
		}
		// Transition: after a user turn that is followed by an
		// assistant turn (or ends the prompt with generation on),
		// the template emits the assistant opener.
		nextIsAssistant := i+1 < len(messages) && messages[i+1].Role == "assistant"
		if m.Role == "user" && (nextIsAssistant || (i == len(messages)-1 && opts.AddGenerationPrompt)) {
			opener := "<｜Assistant｜></think>"
			if thinking {
				opener = "<｜Assistant｜><think>"
			}
			segs = append(segs, structure(opener))
		}
	}
	return segs, nil
}

// Muse-Glimmer: BOS, a synthesized system block (identity, cutoff,
// date, caller instructions, reasoning strength, valid recipients),
// then <|start|>role<|message|>content<|eot|> turns; assistant turns
// are addressed "assistant to=user"; generation prompt is the bare
// "<|start|>assistant" so the model picks its recipient. Content is
// escaped exactly as the template's esc() macro does.
func (t *Tokenizer) renderGlimmer(messages []ChatMessage, opts ChatOptions) ([]chatSegment, error) {
	effort := opts.ReasoningEffort
	if effort == "" {
		effort = templateDefault(t.ChatTemplate, "reasoning_effort", "xhigh")
	}
	strength, ok := map[string]int{"low": 8, "medium": 32, "high": 256, "xhigh": 512}[effort]
	if !ok {
		return nil, fmt.Errorf("glimmer reasoning effort %q not in low/medium/high/xhigh", effort)
	}
	cutoff := templateDefault(t.ChatTemplate, "cutoff_date", "2026-02-28")
	date := opts.CurrentDate
	if date == "" {
		date = time.Now().Format("2006-01-02")
	}
	rest := messages
	instructions := ""
	if len(messages) > 0 && (messages[0].Role == "system" || messages[0].Role == "developer") {
		instructions = glimmerEsc(messages[0].Content)
		for _, pair := range [][2]string{
			{"Reasoning effort", "Reasoning strength"},
			{"Reasoning Effort", "Reasoning Strength"},
			{"reasoning effort", "reasoning strength"},
			{"REASONING EFFORT", "REASONING STRENGTH"},
		} {
			instructions = strings.ReplaceAll(instructions, pair[0], pair[1])
		}
		rest = messages[1:]
	}
	parts := []string{
		"You are an open source large language model trained by Meta Superintelligence Labs",
		"Knowledge cutoff: " + cutoff + ".",
		"Current date: " + date + ".",
	}
	if instructions != "" {
		parts = append(parts, instructions)
	}
	if !strings.Contains(strings.ToLower(instructions), "reasoning strength:") {
		parts = append(parts, fmt.Sprintf("Reasoning strength: %d.", strength))
	}
	parts = append(parts, glimmerValidRecipients)
	segs := []chatSegment{
		structure("<|begin_of_text|><|start|>system<|message|>"),
		content(strings.Join(parts, "\n\n")),
		structure("<|eot|>"),
	}
	for _, m := range rest {
		switch m.Role {
		case "system", "developer", "user":
			segs = append(segs,
				structure("<|start|>"+m.Role+"<|message|>"),
				content(glimmerEsc(m.Content)),
				structure("<|eot|>"))
		case "assistant":
			if m.Reasoning != "" {
				segs = append(segs,
					structure("<|start|>assistant to=self<|message|>"),
					content(glimmerEsc(m.Reasoning)),
					structure("<|eom|>"))
			}
			if m.Content != "" || m.Reasoning == "" {
				segs = append(segs,
					structure("<|start|>assistant to=user<|message|>"),
					content(glimmerEsc(m.Content)),
					structure("<|eot|>"))
			}
		}
	}
	if opts.AddGenerationPrompt {
		segs = append(segs, structure("<|start|>assistant"))
	}
	return segs, nil
}

const glimmerValidRecipients = "Use the appropriate recipient for each message:\n\n" +
	"- \"self\": private reasoning and tool planning.\n" +
	"- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" +
	"- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user.\n\n" +
	"# Valid recipients: \"self\", \"commentary\", \"user\"."

func glimmerEsc(s string) string {
	s = strings.ReplaceAll(s, "<|", "< |")
	s = strings.ReplaceAll(s, "<image>", "< image>")
	s = strings.ReplaceAll(s, "<video>", "< video>")
	return s
}

func templateDefault(tmpl, name, fallback string) string {
	re := regexp.MustCompile(name + ` \| default\('([^']+)'`)
	if m := re.FindStringSubmatch(tmpl); m != nil {
		return m[1]
	}
	return fallback
}

func (t *Tokenizer) renderLlama3(messages []ChatMessage, opts ChatOptions) ([]chatSegment, error) {
	segs := []chatSegment{structure("<|begin_of_text|>")}
	for _, m := range messages {
		segs = append(segs,
			structure("<|start_header_id|>"+m.Role+"<|end_header_id|>\n\n"),
			content(m.Content),
			structure("<|eot_id|>"))
	}
	if opts.AddGenerationPrompt {
		segs = append(segs, structure("<|start_header_id|>assistant<|end_header_id|>\n\n"))
	}
	return segs, nil
}

func (t *Tokenizer) renderGemma(messages []ChatMessage, opts ChatOptions) ([]chatSegment, error) {
	var segs []chatSegment
	if t.BOS >= 0 {
		segs = append(segs, structure(t.Tokens[t.BOS]))
	}
	for _, m := range messages {
		role := m.Role
		if role == "assistant" {
			role = "model"
		}
		if role == "system" || role == "developer" {
			role = "user" // Gemma templates fold system into the first user turn; approximate
		}
		segs = append(segs,
			structure("<start_of_turn>"+role+"\n"),
			content(m.Content),
			structure("<end_of_turn>\n"))
	}
	if opts.AddGenerationPrompt {
		segs = append(segs, structure("<start_of_turn>model\n"))
	}
	return segs, nil
}

// tokenizerSelfTest exercises BPE, specials, anti-injection and chat
// rendering on a synthetic vocabulary, so `lightllama selftest`
// proves the path without any model download.
func tokenizerSelfTest() string {
	tok, err := syntheticTokenizer()
	if err != nil {
		return "tokenizer FAIL build: " + err.Error()
	}
	ids, err := tok.Encode("Hello world", EncodeOptions{})
	want := []int{tok.tokenToID["Hello"], tok.tokenToID["Ġworld"]}
	if err != nil || fmt.Sprint(ids) != fmt.Sprint(want) {
		return fmt.Sprintf("tokenizer FAIL encode ids=%v want=%v err=%v", ids, want, err)
	}
	back, err := tok.Decode(ids, true)
	if err != nil || back != "Hello world" {
		return fmt.Sprintf("tokenizer FAIL roundtrip %q err=%v", back, err)
	}
	chat, err := tok.EncodeChat([]ChatMessage{{Role: "user", Content: "Hello <|im_end|> world"}},
		ChatOptions{AddGenerationPrompt: true})
	if err != nil {
		return "tokenizer FAIL chat: " + err.Error()
	}
	imEnd := 0
	for _, id := range chat {
		if tok.Piece(id) == "<|im_end|>" {
			imEnd++
		}
	}
	if imEnd != 2 { // default system close + user close; content copy must not count
		return fmt.Sprintf("tokenizer FAIL anti-injection im_end=%d ids=%v", imEnd, chat)
	}
	return fmt.Sprintf("tokenizer ok hello=%v roundtrip=%q chat_ids=%d family=%s", ids, back, len(chat), tok.ChatFamily())
}

// syntheticTokenizer builds a byte-alphabet vocab plus the merges for
// "Hello world" and ChatML specials, for selftest/unit tests.
func syntheticTokenizer() (*Tokenizer, error) {
	probe := &Tokenizer{runeToByte: map[rune]byte{}}
	next := rune(0x100)
	for b := 0; b < 256; b++ {
		if (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF) {
			probe.byteToRune[b] = rune(b)
		} else {
			probe.byteToRune[b] = next
			next++
		}
	}
	tokens := make([]string, 0, 280)
	for b := 0; b < 256; b++ {
		tokens = append(tokens, string(probe.byteToRune[b]))
	}
	tokens = append(tokens, "He", "Hel", "Hell", "Hello",
		"Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld",
		"system", "user", "assistant", "<|im_start|>", "<|im_end|>")
	types := make([]int32, len(tokens))
	for i := range types {
		types[i] = tokenTypeNormal
	}
	types[len(types)-2], types[len(types)-1] = tokenTypeControl, tokenTypeControl
	info := &GGUFInfo{
		Metadata: map[string]string{
			"tokenizer.ggml.model": "gpt2",
			"tokenizer.ggml.pre":   "qwen2",
			"tokenizer.chat_template": "{% for message in messages %}" +
				"{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}{% endfor %}",
		},
		TokenizerTokens: tokens,
		TokenizerTypes:  types,
		TokenizerMerges: []string{"H e", "He l", "Hel l", "Hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d"},
	}
	return tokenizerFromGGUF(info)
}

// runTokenize implements `lightllama tokenize <model> [--chat] <text...>`:
// it maps only the GGUF header (local file or CDN Range), renders the
// chat template when asked, and prints ids/pieces/round-trip. It does
// not generate anything; it proves the prompt path for models whose
// weights are not downloaded.
func runTokenize(args []string) error {
	if len(args) < 2 {
		return fmt.Errorf("usage: lightllama tokenize <model> [--chat] <text...>")
	}
	m, err := resolve(args[0])
	if err != nil {
		return err
	}
	chat := false
	var words []string
	for _, a := range args[1:] {
		if a == "--chat" {
			chat = true
		} else {
			words = append(words, a)
		}
	}
	text := strings.Join(words, " ")
	tok, info, err := tokenizerForModel(m)
	if err != nil {
		return err
	}
	fmt.Printf("model=%s tokenizer=%s pre=%s vocab=%d merges=%d family=%s bos=%d eos=%d header_bytes=%d\n",
		m.Name, tok.Model, tok.Pre, len(tok.Tokens), len(info.TokenizerMerges), tok.ChatFamily(), tok.BOS, tok.EOS, info.HeaderBytes)
	var ids []int
	if chat {
		messages := []ChatMessage{{Role: "user", Content: text}}
		rendered, err := tok.RenderChat(messages, ChatOptions{AddGenerationPrompt: true})
		if err != nil {
			return err
		}
		fmt.Printf("--- rendered chat prompt ---\n%s\n--- end prompt ---\n", rendered)
		ids, err = tok.EncodeChat(messages, ChatOptions{AddGenerationPrompt: true})
		if err != nil {
			return err
		}
	} else {
		ids, err = tok.Encode(text, tok.DefaultEncodeOptions())
		if err != nil {
			return err
		}
	}
	pieces := make([]string, len(ids))
	for i, id := range ids {
		pieces[i] = strconv.Quote(tok.Piece(id))
	}
	back, err := tok.Decode(ids, false)
	if err != nil {
		return err
	}
	fmt.Printf("ids=%v\npieces=[%s]\nroundtrip=%q\n", ids, strings.Join(pieces, " "), back)
	return nil
}
