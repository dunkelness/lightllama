package main

// Thinking visibility for `lightllama run` / agent.
//
// Diagnosis (Santos, Mac M1, Qwen4 agent, 20 min blind): three
// things stacked. (1) Agent replies were fully buffered to keep
// stdout clean of tool calls, so NOTHING streamed — neither
// thinking nor content — until a whole step finished. (2) The
// Qwen4/DeepSeek chat template opens <think> in the generation
// prompt at effort=high by default, so most of a step is thinking.
// (3) max_new=512/step at ~0.15 tok/s is ~1 h worst case per step.
// Only the live status line (elapsed/ETA) moved.
//
// Fix: thinking streams live, dimmed, on stderr (stdout stays the
// clean final answer / tool protocol), controlled by
// /think on|off|auto (env LIGHTLLAMA_THINK). auto = visible in
// interactive/agent sessions, hidden in pipes. Auto uses low effort
// for native thinking templates (and agent steps). Agent+auto also
// caps thinking tokens
// (LIGHTLLAMA_AGENT_THINK_TOKENS, default adaptive 192; 0 =
// unlimited): hitting the cap stops the step and agentTurn asks
// the model to act now with thinking off, instead of silently
// burning an hour. /think off also sets effort=off in the
// template, so the model does not think at all.

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/dunkelness/lightllama/cmd/lightllama/toolcall"
)

func thinkModeFromEnv() string {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("LIGHTLLAMA_THINK"))) {
	case "on", "1", "true", "yes":
		return "on"
	case "off", "0", "false", "no":
		return "off"
	default:
		return "auto"
	}
}

// showThinking: on always, off never, auto when a human is
// watching (interactive REPL or agent turn).
func (s *chatSession) showThinking() bool {
	switch s.thinkMode {
	case "on":
		return true
	case "off":
		return false
	default:
		return s.interactive || s.agentWS != nil
	}
}

// thinkEffort is the family-neutral effort for the next turn:
// off kills thinking in the template; auto prefers low effort on
// native thinking templates and agent steps. Explicit on restores
// the template default ("") for deeper reasoning.
func (s *chatSession) thinkEffort() string {
	if s.thinkMode == "off" || s.thinkForceOff {
		return "off"
	}
	if s.thinkMode == "auto" && (s.agentWS != nil || (s.deps.setEffort != nil && s.usesThinkingPrompt())) {
		return "low"
	}
	return ""
}

// agentThinkBudget caps thinking tokens per agent step.
// LIGHTLLAMA_AGENT_THINK_TOKENS overrides; 0 = unlimited.
// Default 192 in automatic agent mode; explicit on/override remain available.
// This limits slow speculative reasoning rather than output tokens.
func (s *chatSession) agentThinkBudget() int {
	if s.thinkEffort() == "off" { return 0 }
	if s.thinkBudgetSet {
		return s.thinkBudget
	}
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_AGENT_THINK_TOKENS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}
	if s.agentWS == nil || s.thinkMode == "on" {
		return 0 // plain chat / explicit on: user asked to watch it think
	}
	return 192
}

// startsInThinkGuess: templates that open <think> in the
// generation prompt (qwen4/deepseek) stream thinking WITHOUT an
// opening tag; the parser must start inside the block or the
// whole reasoning leaks as content (and, in agent mode, was
// buffered invisibly). Name/architecture heuristic mirrors
// startsInThink(family) for the CLI, which has no tokenizer yet.
func (s *chatSession) startsInThinkGuess() bool {
	if s.thinkEffort() == "off" {
		return false
	}
	return s.usesThinkingPrompt()
}

func (s *chatSession) usesThinkingPrompt() bool {
	id := strings.ToLower(s.opts.model.Name + " " + s.opts.model.Architecture)
	return strings.Contains(id, "qwen4") || strings.Contains(id, "qwen3.5") ||
		strings.Contains(id, "deepseek-v4") || strings.Contains(id, "deepseek41")
}

const (
	dimOn  = "\x1b[2m"
	dimOff = "\x1b[0m"
)

// thinkPrinter streams thinking deltas dimmed to stderr, with a
// one-time header carrying budget + ETA (from the last measured
// decode rate when known; never invented).
type thinkPrinter struct {
	s       *chatSession
	started bool
	closed  bool
	chars   int
	budget  int
}

func (p *thinkPrinter) write(delta string) {
	if delta == "" || !p.s.showThinking() {
		return
	}
	if !p.started {
		p.started = true
		if p.s.live != nil {
			p.s.live.Stop()
		}
		eta := ""
		if p.budget > 0 && p.s.lastTokPerS > 0 {
			eta = fmt.Sprintf(", ETA ≤%s at %.2f tok/s",
				(time.Duration(float64(p.budget)/p.s.lastTokPerS) * time.Second).Round(time.Second), p.s.lastTokPerS)
		} else if p.budget > 0 {
			eta = fmt.Sprintf(", budget %d think tokens (LIGHTLLAMA_AGENT_THINK_TOKENS)", p.budget)
		}
		fmt.Fprintf(p.s.errOut, "%s[think]%s%s\n", dimOn, eta, dimOff)
	}
	p.chars += len(delta)
	fmt.Fprintf(p.s.errOut, "%s%s%s", dimOn, delta, dimOff)
}

func (p *thinkPrinter) close() {
	if p.started && !p.closed {
		p.closed = true
		fmt.Fprintf(p.s.errOut, "\n%s[/think]%s\n", dimOn, dimOff)
	}
}

// --- Think reply splitting (chat path) ---
//
// splitThinking (serve_tools.go) only handles one closed block or
// one stray close; the chat/agent path needs the truncated shapes
// a slow giant model actually produces at EOS / max_new: bare
// thinking closed by </think> (template opened it in the prompt),
// content before AND after a think block, a second unclosed think
// block after a usable answer/tool call, and a partial closing
// tag at the very end. Content after </think> is never dropped:
// endedInThink only reports that generation stopped inside a
// think block, so the caller can force an answer when (and only
// when) no content arrived yet.

var thinkOpenTags = []string{"<think>", "<thinking>"}
var thinkCloseTags = []string{"</think>", "</thinking>"}

func isThinkDelimiter(token string) bool {
	switch token {
	case "<think>", "</think>", "<thinking>", "</thinking>":
		return true
	}
	return false
}

// nextThinkTag finds the earliest think open/close tag in s.
func nextThinkTag(s string) (idx int, tag string, open bool) {
	idx = -1
	for _, t := range thinkOpenTags {
		if i := strings.Index(s, t); i >= 0 && (idx < 0 || i < idx) {
			idx, tag, open = i, t, true
		}
	}
	for _, t := range thinkCloseTags {
		if i := strings.Index(s, t); i >= 0 && (idx < 0 || i < idx) {
			idx, tag, open = i, t, false
		}
	}
	return idx, tag, open
}

// splitThinkReply separates reasoning from visible content.
// startsInThink: the generation prompt already opened <think>
// (qwen4/deepseek), so the reply begins as reasoning until the
// first close tag. A stray close tag before any opener likewise
// means everything before it was bare thinking (template opened
// it, name guess missed); a stray close after a real block is
// swallowed, never printed and never eats the content around it.
func splitThinkReply(raw string, startsInThink bool) (reasoning, content string, endedInThink bool) {
	var thinkParts, contentParts []string
	inThink := startsInThink
	sawThink := startsInThink
	rest := raw
	probe := toolcall.MaskJSONToolPayloads(raw)
	for {
		i, tag, open := nextThinkTag(probe)
		if i < 0 {
			break
		}
		seg := rest[:i]
		rest = rest[i+len(tag):]
		probe = toolcall.MaskJSONToolPayloads(rest)
		switch {
		case open && inThink:
			thinkParts = append(thinkParts, seg+tag) // nested opener: literal
		case open:
			contentParts = append(contentParts, seg)
			inThink, sawThink = true, true
		case inThink: // close
			thinkParts = append(thinkParts, seg)
			inThink = false
		case !sawThink:
			// Bare thinking: reclassify what came before the close.
			thinkParts = append(thinkParts, strings.Join(contentParts, "")+seg)
			contentParts = nil
			sawThink = true
		default: // stray close after a real block: swallow the tag
			contentParts = append(contentParts, seg)
		}
	}
	if inThink {
		// A partial closing tag at EOS/max_new ("...</thi") is
		// markup fragment, not thought: drop that suffix.
		rest = stripPartialTagSuffix(rest, thinkCloseTags)
		thinkParts = append(thinkParts, rest)
	} else {
		contentParts = append(contentParts, rest)
	}
	return strings.TrimSpace(strings.Join(thinkParts, "\n")),
		strings.TrimSpace(strings.Join(contentParts, "")), inThink
}

func stripPartialTagSuffix(s string, tags []string) string {
	best := 0
	for _, t := range tags {
		for k := 1; k < len(t) && k <= len(s); k++ {
			if strings.HasSuffix(s, t[:k]) && k > best {
				best = k
			}
		}
	}
	return s[:len(s)-best]
}

// chatThinkParser is the streaming counterpart for chat/agent:
// like thinkStreamParser (serve) but it also recognises
// <thinking>, swallows stray close tags instead of printing them,
// and reclassifies a bare-thinking prefix when the close tag
// arrives in the same chunk (non-token-streaming backends deliver
// the whole reply at once). A suffix that could still become a
// tag is held back until the next chunk or flush.
type chatThinkParser struct {
	inThink  bool
	sawThink bool
	emitted  bool // any delta emitted (prefix can no longer be reclassified)
	pending  string
}

func newChatThinkParser(startsInThink bool) *chatThinkParser {
	return &chatThinkParser{inThink: startsInThink, sawThink: startsInThink}
}

func (p *chatThinkParser) delta(s string) thinkDelta {
	p.emitted = true
	if p.inThink {
		return thinkDelta{Thinking: s}
	}
	return thinkDelta{Content: s}
}

func (p *chatThinkParser) push(chunk string) []thinkDelta {
	p.pending += chunk
	var out []thinkDelta
	for {
		i, tag, open := nextThinkTag(p.pending)
		if i < 0 {
			hold := 0
			for _, t := range append(append([]string{}, thinkOpenTags...), thinkCloseTags...) {
				for k := 1; k < len(t) && k <= len(p.pending); k++ {
					if strings.HasSuffix(p.pending, t[:k]) && k > hold {
						hold = k
					}
				}
			}
			if emit := p.pending[:len(p.pending)-hold]; emit != "" {
				out = append(out, p.delta(emit))
			}
			p.pending = p.pending[len(p.pending)-hold:]
			return out
		}
		seg := p.pending[:i]
		p.pending = p.pending[i+len(tag):]
		switch {
		case open && p.inThink:
			out = append(out, p.delta(seg+tag))
		case open:
			if seg != "" {
				out = append(out, p.delta(seg))
			}
			p.inThink, p.sawThink = true, true
		case p.inThink: // close
			if seg != "" {
				out = append(out, p.delta(seg))
			}
			p.inThink = false
		case !p.sawThink && !p.emitted:
			// Bare thinking in one chunk: prefix is reasoning.
			p.sawThink = true
			if seg != "" {
				p.emitted = true
				out = append(out, thinkDelta{Thinking: seg})
			}
		default: // stray close: swallow tag, keep surrounding content
			p.sawThink = true
			if seg != "" {
				out = append(out, p.delta(seg))
			}
		}
	}
}

func (p *chatThinkParser) flush() []thinkDelta {
	if p.pending == "" {
		return nil
	}
	s := p.pending
	p.pending = ""
	if p.inThink {
		s = stripPartialTagSuffix(s, thinkCloseTags)
		if s == "" {
			return nil
		}
	}
	return []thinkDelta{p.delta(s)}
}
