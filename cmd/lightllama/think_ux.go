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
// interactive/agent sessions, hidden in pipes. Agent+auto also
// drops reasoning effort to low and caps thinking tokens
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
// off kills thinking in the template; agent+auto thinks low
// (tool steps need action, not essays); otherwise template
// default ("").
func (s *chatSession) thinkEffort() string {
	if s.thinkMode == "off" || s.thinkForceOff {
		return "off"
	}
	if s.agentWS != nil && s.thinkMode == "auto" {
		return "low"
	}
	return ""
}

// agentThinkBudget caps thinking tokens per agent step.
// LIGHTLLAMA_AGENT_THINK_TOKENS overrides; 0 = unlimited.
// Default 192: at Santos' measured ~0.15 tok/s that is ~21 min
// worst case — still long, hence the ETA warning up front; the
// effort=low template usually closes far earlier.
func (s *chatSession) agentThinkBudget() int {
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
