package main

// `lightllama run <model> [prompt...]`: Ollama-style chat on the
// native engine, for every model — dense and MoE alike. The native
// session (decode.go) is opened once and reused across turns; the
// full message history is re-encoded with the model's chat template
// each turn and the reply streams token by token to stdout.
//
// Engine selection / fallback (explicit, never a fake answer):
//   - default (LIGHTLLAMA_ENGINE unset, "auto" or "native"): native
//     engine first. If it fails before emitting any text and the
//     model is a small runnable dense alias, fall back to the
//     llama.cpp backend with a clear stderr note (disable with
//     LIGHTLLAMA_FALLBACK=none). MoE aliases have no llama.cpp
//     fallback: the native error is the answer.
//   - LIGHTLLAMA_ENGINE=llama: llama.cpp only; a non-runnable model
//     is a clear error pointing at the native engine.
//   - Any other LIGHTLLAMA_ENGINE value is a clear error.
// A failure after partial streaming never falls back (that would
// duplicate text); the partial reply is kept in history.
//
// UX: normal mode is clean like Ollama (reply only; errors and
// important fallbacks still speak). --verbose/--debug or
// LIGHTLLAMA_DEBUG=1 starts with debug on: technical logs plus an
// automatic per-response stats block on stderr. In the REPL,
// /debug toggles that live and /stats shows last-response +
// session statistics whether debug is on or off (chat_stats.go).
// LIGHTLLAMA_ENGINE=mlx routes turns to the MLX adaptor (Apple
// Silicon, mlx.go) instead of the GGUF engines.

import (
	"bufio"
	"bytes"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

const runUsage = "lightllama run [--verbose|--debug] [--files <dir>] [--permission ask|auto|full] <model> [prompt...]"

// chatTurnFunc generates one assistant reply for the full history,
// streaming decoded chunks to onText (return false to stop early).
// It returns the full reply text; on error it may still return the
// partial text generated before the failure.
type chatTurnFunc func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error)

// chatDeps are the injectable engines for runChat (tests use fakes).
type chatDeps struct {
	native    chatTurnFunc // nil = native unavailable
	fallback  chatTurnFunc // llama.cpp; nil = no fallback for this model
	mlx       chatTurnFunc // MLX adaptor; only when mode == "mlx"
	mode      string       // "native" (native-first), "llama" or "mlx"
	autoLlama bool         // mode=llama chosen by auto routing, not explicit LIGHTLLAMA_ENGINE=llama
	// Stats plumbing (chat_stats.go): each returns and clears the
	// last turn's real counts / parsed backend footer, nil = none.
	nativeStats  func() *nativeGenStats
	backendStats func() *backendGenStats
	// routeStatus reports the index route state for /stats and
	// /show info (ml_route=... deep=on/default-on,pending/off).
	// nil = no native index behind this chat (llama/MLX/tests).
	routeStatus func() string
	// setEffort sets family-neutral reasoning effort (off|low|"")
	// for the next native turn; nil = backend cannot honour it.
	setEffort func(string)
}

type runOptions struct {
	model      Model
	prompt     string // "" = interactive / piped stdin
	verbose    bool
	files      string // agent root granted via --files ("" = no agent)
	permission agentPermission
}

// parseRunArgs parses `run [--verbose] [--nowordwrap] <model>
// [prompt...]`. Flags Ollama accepts but LightLlama cannot honour
// (--keepalive, --format) are clear errors, not silently ignored.
func parseRunArgs(args []string) (runOptions, error) {
	var opts runOptions
	i := 0
	for i < len(args) {
		switch a := args[i]; {
		case a == "--verbose" || a == "--debug":
			opts.verbose = true
			i++
		case a == "--nowordwrap":
			i++ // output is never word-wrapped, so this is honoured
		case a == "--files" && i+1 < len(args):
			opts.files = args[i+1]
			i += 2
		case strings.HasPrefix(a, "--files="):
			opts.files = strings.TrimPrefix(a, "--files=")
			i++
		case a == "--permission" && i+1 < len(args):
			perm, err := parseAgentPermission(args[i+1])
			if err != nil {
				return opts, err
			}
			opts.permission = perm
			i += 2
		case strings.HasPrefix(a, "--permission="):
			perm, err := parseAgentPermission(strings.TrimPrefix(a, "--permission="))
			if err != nil {
				return opts, err
			}
			opts.permission = perm
			i++
		case a == "--keepalive" || strings.HasPrefix(a, "--keepalive="):
			return opts, fmt.Errorf("run: --keepalive is not supported (the model is unloaded when the chat exits; usage: %s)", runUsage)
		case a == "--format" || strings.HasPrefix(a, "--format="):
			return opts, fmt.Errorf("run: --format is not supported (usage: %s)", runUsage)
		case strings.HasPrefix(a, "-") && a != "-":
			return opts, fmt.Errorf("run: unknown flag %q (usage: %s)", a, runUsage)
		default:
			goto model
		}
	}
model:
	if i >= len(args) {
		return opts, fmt.Errorf("usage: %s", runUsage)
	}
	m, err := resolve(args[i])
	if err != nil {
		return opts, err
	}
	opts.model = m
	opts.prompt = strings.Join(args[i+1:], " ")
	return opts, nil
}

// engineMode resolves LIGHTLLAMA_ENGINE to "native", "llama" or "mlx".
func engineMode(getenv func(string) string) (string, error) {
	switch v := strings.ToLower(strings.TrimSpace(getenv("LIGHTLLAMA_ENGINE"))); v {
	case "", "auto", "native":
		return "native", nil
	case "llama", "llama.cpp", "llamacpp":
		return "llama", nil
	case "mlx":
		return "mlx", nil
	default:
		return "", fmt.Errorf("run: LIGHTLLAMA_ENGINE=%q, want native, llama or mlx", v)
	}
}

// envTruthy reports a boolean env knob (1/true/yes/on).
func envTruthy(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "yes", "on":
		return true
	}
	return false
}

// productionChatDeps wires the real engines for one model: a lazily
// opened, reused native session, plus the llama.cpp fallback for
// runnable dense aliases (unless disabled).
func productionChatDeps(m Model) (chatDeps, error) {
	mode, err := engineMode(os.Getenv)
	if err != nil {
		return chatDeps{}, err
	}
	deps := chatDeps{mode: mode}
	// Operative auto: small dense GGUF within fallback budget uses
	// llama.cpp immediately (native dense cold can take minutes);
	// MoE/huge uses native CDN/SSD. ENGINE=native forces native.
	if mode == "native" && os.Getenv("LIGHTLLAMA_ENGINE") == "" || mode == "native" && strings.EqualFold(os.Getenv("LIGHTLLAMA_ENGINE"), "auto") {
		if fallbackEligible(m) && !strings.Contains(m.Kind, "moe") {
			deps.mode = "llama"
			deps.autoLlama = true
		}
	}
	if mode == "llama" && !fallbackEligible(m) {
		return deps, fallbackUnavailableError(m)
	}
	if mode == "mlx" {
		return mlxChatDeps(m)
	}
	var session *nativeSession
	var openErr error
	opened := false
	effort := ""
	deps.setEffort = func(e string) { effort = e }
	deps.native = func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
		if !opened {
			opened = true
			session, openErr = openNativeSession(m)
		}
		if openErr != nil {
			return "", openErr
		}
		session.effort = effort
		return session.generateText(messages, maxNew, plan, onText)
	}
	deps.nativeStats = func() *nativeGenStats {
		if session == nil {
			return nil
		}
		st := session.lastGen
		session.lastGen = nil
		return st
	}
	deps.routeStatus = func() string {
		if session != nil {
			// Actual state: deep=on with bytes on MoE (built at
			// session open), deep=off(reason) otherwise.
			return session.index.routeStatus()
		}
		// Session not opened yet: the honest default for this
		// model kind, never a bare deep=off on a MoE.
		if cfg := deepIndexConfigFromEnv(); !cfg.Enabled {
			return "deep=off(" + cfg.Reason + ")"
		}
		if strings.Contains(m.Kind, "moe") {
			return "deep=default-on,pending (builds when the model loads)"
		}
		if strings.Contains(m.Kind, "dense") {
			return "deep=off (dense model: no routed experts)"
		}
		return "deep=default-on,pending (MoE) / off (dense), decided when the model loads"
	}
	if fallbackEligible(m) && !strings.EqualFold(os.Getenv("LIGHTLLAMA_FALLBACK"), "none") {
		deps.fallback = func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
			// llama.cpp backend is not token-streamed here: the whole
			// reply arrives at once and runChat prints it.
			takeLlamaTiming() // clear any stale footer
			return runModel(m, transcriptPrompt(messages))
		}
		deps.backendStats = takeLlamaTiming
	}
	return deps, nil
}

// mlxChatDeps wires LIGHTLLAMA_ENGINE=mlx turns to the MLX adaptor
// (mlx.go): one mlx_lm.generate call per turn over the transcript,
// footer parsed for /stats. Apple Silicon only; clear errors, and
// no silent reroute to a GGUF engine the user did not ask for.
func mlxChatDeps(m Model) (chatDeps, error) {
	deps := chatDeps{mode: "mlx"}
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return deps, fmt.Errorf("run: LIGHTLLAMA_ENGINE=mlx requires Apple Silicon (darwin/arm64); this binary is %s/%s — use the native engine or LIGHTLLAMA_ENGINE=llama", runtime.GOOS, runtime.GOARCH)
	}
	repo, err := mlxModelFor(m.Name)
	if err != nil {
		return deps, fmt.Errorf("run: LIGHTLLAMA_ENGINE=mlx: %w", err)
	}
	bin, err := mlxBinary(os.Getenv, exec.LookPath)
	if err != nil {
		return deps, fmt.Errorf("run: LIGHTLLAMA_ENGINE=mlx: mlx_lm.generate not found: install with `pip install mlx-lm` in an arm64 Python venv and put it on PATH or set LIGHTLLAMA_MLX_BIN=/path/to/mlx_lm.generate")
	}
	var last *backendGenStats
	deps.mlx = func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
		argv := mlxCommand(bin, repo, transcriptPrompt(messages), maxNew)
		cmd := exec.Command(argv[0], argv[1:]...)
		var out bytes.Buffer
		cmd.Stdout = &out
		cmd.Stderr = &out
		runErr := cmd.Run()
		raw := out.String()
		last = nil
		if st, ok := parseMLXTiming(raw); ok {
			cp := st
			last = &cp
		}
		text := stripMLXFooter(raw)
		if runErr != nil {
			return text, fmt.Errorf("MLX (mlx-lm) failed: %w", runErr)
		}
		return text, nil
	}
	deps.backendStats = func() *backendGenStats {
		st := last
		last = nil
		return st
	}
	return deps, nil
}

// trimHistory drops the oldest user/assistant pairs (keeping any
// system message and the newest user message) until the estimated
// history fits budgetTokens. Returns the trimmed history and how
// many messages were dropped.
func trimHistory(messages []ChatMessage, budgetTokens int) ([]ChatMessage, int) {
	est := func(ms []ChatMessage) int {
		n := 0
		for _, msg := range ms {
			n += estimateTokens(msg.Content) + 8 // template overhead
		}
		return n
	}
	dropped := 0
	for len(messages) > 1 && est(messages) > budgetTokens {
		// Drop the oldest non-system message, plus its pair reply.
		idx := 0
		if messages[0].Role == "system" {
			idx = 1
		}
		if idx >= len(messages)-1 {
			break // only system + newest user left; native budget errors clearly
		}
		end := idx + 1
		if end < len(messages)-1 && messages[end].Role == "assistant" {
			end++
		}
		dropped += end - idx
		messages = append(append([]ChatMessage(nil), messages[:idx]...), messages[end:]...)
	}
	return messages, dropped
}

// chatSession carries one `run` conversation.
type chatSession struct {
	opts     runOptions
	deps     chatDeps
	depsFor func(Model) (chatDeps,error)
	out      io.Writer
	errOut   io.Writer
	history  []ChatMessage
	nativeOK bool // false once native failed and fallback took over
	debug    bool // technical logs + automatic per-response stats
	stats    sessionStats
	// progressSet: we set LIGHTLLAMA_PROGRESS for debug; unset it
	// again when debug goes off / the session ends (a user-set
	// value is never touched).
	progressSet bool
	// Terminal agent state (terminal_agent.go); agentWS nil = off.
	agentWS         *agentWorkspace
	agentPerm       agentPermission
	agentFirstChunk atomic.Bool
	agentNewLimit   int // temporary bounded output allowance for agent actions
	agentLastMaxNew int // actual context-aware cap for diagnostics
	agentInterrupted bool
	// Live one-line progress (progress_ux.go): statusPrefix is set
	// by agentTurn ("[agent] step 2/20"); live is the current
	// turn's renderer, nil between turns.
	statusPrefix string
	live         *liveStatus
	// Thinking UX (think_ux.go): mode auto|on|off, per-step
	// budget override, cap-hit flag for agentTurn, last measured
	// decode rate for honest think ETAs.
	thinkMode      string
	thinkBudget    int
	thinkBudgetSet bool
	thinkBudgetHit bool
	thinkForceOff  bool
	lastTokPerS    float64
	in             io.Reader
	scanner        *bufio.Scanner
	interactive    bool
}

// plannedEngine names the engine the next turn will use, honestly:
// auto-routed llama.cpp and post-failure llama.cpp are not the same
// claim as an explicit LIGHTLLAMA_ENGINE=llama.
func (s *chatSession) plannedEngine() string {
	switch {
	case s.deps.mode == "mlx":
		return "MLX (mlx-lm)"
	case s.deps.mode == "llama" && s.deps.autoLlama:
		return "llama.cpp (auto)"
	case s.deps.mode == "llama":
		return "llama.cpp"
	case !s.nativeOK:
		return "llama.cpp (fallback)"
	default:
		return "LightLlama native"
	}
}

// setDebug flips technical logging (decode.go techLogf, per-token
// progress where the backend checks LIGHTLLAMA_PROGRESS per
// generation) and automatic stats after each response.
func (s *chatSession) setDebug(on bool) {
	s.debug = on
	setTechLogs(on)
	if on && os.Getenv("LIGHTLLAMA_PROGRESS") == "" {
		os.Setenv("LIGHTLLAMA_PROGRESS", "1")
		s.progressSet = true
	}
	if !on && s.progressSet {
		os.Unsetenv("LIGHTLLAMA_PROGRESS")
		s.progressSet = false
	}
}

func (s *chatSession) plan() ContextPlan {
	return autoContextPlan(s.opts.model, transcriptPrompt(s.history), 0)
}

// errPrintf prints a permanent stderr line, above the live status
// line when one is running (progress_ux.go).
func (s *chatSession) errPrintf(format string, args ...any) {
	if s.live != nil {
		s.live.Printf(format, args...)
		return
	}
	fmt.Fprintf(s.errOut, format, args...)
}

// turn sends the current history (last message = new user turn),
// streams the reply to out, and appends the assistant reply to
// history. On error with no partial text the user turn is rolled
// back so the next turn does not send two user messages in a row.
func (s *chatSession) turn() error {
	maxNew := maxNewFromEnv(512)
	if s.agentWS != nil && strings.TrimSpace(os.Getenv("LIGHTLLAMA_MAX_NEW")) == "" && s.agentNewLimit > maxNew {
		maxNew = s.agentNewLimit
	}
	plan := s.plan()
	if s.agentWS!=nil {
		automatic:=strings.TrimSpace(os.Getenv("LIGHTLLAMA_MAX_NEW"))==""
		if automatic && plan.ContextTokens>0 {maxNew=min(maxNew,max(128,plan.ContextTokens/2))}
		s.agentLastMaxNew=maxNew
		mode:="manual";if automatic {mode="auto"}
		fmt.Fprintf(s.errOut,"[agent] max_new=%d (%s; context=%d)\n",maxNew,mode,plan.ContextTokens)
	}
	if budget := plan.ContextTokens - maxNew - 64; budget > 0 {
		var dropped int
		s.history, dropped = trimHistory(s.history, budget)
		if dropped > 0 {
			fmt.Fprintf(s.errOut, "run: dropped %d oldest message(s) to fit context=%d\n", dropped, plan.ContextTokens)
			plan = s.plan()
		}
	}
	if s.debug {
		fmt.Fprintf(s.errOut, "run model=%s kind=%s engine=%s context=%d kv=%s max_new=%d history=%d\n",
			s.opts.model.Name, s.opts.model.Kind, s.plannedEngine(), plan.ContextTokens, plan.KVType, maxNew, len(s.history))
	}
	// Stats instrumentation (chat_stats.go): measured around the
	// whole turn, whichever engine ends up producing the reply.
	if s.deps.nativeStats != nil {
		s.deps.nativeStats() // clear stale counts
	}
	if s.deps.backendStats != nil {
		s.deps.backendStats()
	}
	promptEst := estimateTokens(transcriptPrompt(s.history))
	cacheBefore := expertFetchCacheMetrics()
	perfBefore := capturePerfSnapshot()
	tracker := startExpertTracking()
	ioTracker := startIOWaitTracking()
	rss := startRSSSampler(20 * time.Millisecond)
	turnStart := time.Now()
	// One live status line on stderr (phase/bar/layer/experts/
	// chunk/cache/CDN/elapsed/ETA/tok/s, redrawn in place) instead of
	// silence until the first token. Terminal only; debug mode
	// keeps its per-token logs, and an explicit LIGHTLLAMA_PROGRESS
	// keeps the legacy per-token lines — never both on stderr.
	telemetryResetActivity()
	var gen *genStatusTracker
	if !s.debug && os.Getenv("LIGHTLLAMA_PROGRESS") == "" {
		gen = &genStatusTracker{
			prefix: s.statusPrefix, model: s.opts.model.Name,
			start: turnStart, cacheBefore: cacheBefore,
		}
		s.live = startLiveStatus(s.errOut, 200*time.Millisecond, gen.frame)
		defer func() {
			s.live.Stop()
			s.live = nil
		}()
	}
	var firstChunkAt time.Duration
	streamed := 0
	lastStreamed := byte(0)
	var interrupted atomic.Bool
	stop := watchInterrupt(&interrupted)
	// Thinking streams live, dimmed, on stderr (think_ux.go);
	// content streams to stdout in chat and stays buffered in
	// agent mode (tool calls must not pollute stdout) — but the
	// user is no longer blind: thinking + live line token count
	// show exactly what the model is doing.
	if s.deps.setEffort != nil {
		s.deps.setEffort(s.thinkEffort())
	}
	s.thinkBudgetHit = false
	s.agentInterrupted = false
	startsInThink := s.startsInThinkGuess()
	parser := newChatThinkParser(startsInThink)
	budget := s.agentThinkBudget()
	printer := &thinkPrinter{s: s, budget: budget}
	thinkChars := 0
	contentChars := 0
	var agentStream strings.Builder
	stopCompleteAction:=s.agentWS!=nil&&speedEnvEnabled("LIGHTLLAMA_AGENT_STOP_COMPLETE_TOOL")
	resumeStatus := func() {
		if gen == nil || !statusLineEnabled(s.errOut) {
			return
		}
		select {
		case <-s.live.done:
			s.live = startLiveStatus(s.errOut, 200*time.Millisecond, gen.frame)
		default:
		}
	}
	emitDelta := func(d thinkDelta) {
		if d.Thinking != "" {
			thinkChars += len(d.Thinking)
			if s.showThinking() && s.live != nil {
				s.live.Stop()
			}
			printer.write(d.Thinking)
			if strings.HasSuffix(d.Thinking, "\n") {
				resumeStatus()
			}
		}
		if d.Content != "" {
			contentChars += len(d.Content)
			if stopCompleteAction {agentStream.WriteString(d.Content)}
			if printer.started && !printer.closed && s.live != nil {
				s.live.Stop()
			}
			printer.close()
			if s.agentWS == nil {
				if s.live != nil {
					s.live.Stop()
				}
				fmt.Fprint(s.out, d.Content)
				streamed += len(d.Content)
				lastStreamed = d.Content[len(d.Content)-1]
			}
			// The agent buffers tool calls; plain chat can safely refresh
			// only at a new line. Never erase streamed user-visible text.
			if s.agentWS != nil || lastStreamed == '\n' {
				resumeStatus()
			}
		}
	}
	onText := func(chunk string) bool {
		if chunk != "" {
			if firstChunkAt == 0 {
				firstChunkAt = time.Since(turnStart)
				if s.agentWS != nil {
					s.agentFirstChunk.Store(true)
					s.errPrintf("[agent] first token after %s (TTFT), streaming...\n", firstChunkAt.Round(time.Millisecond))
				}
			}
			for _, d := range parser.push(chunk) {
				emitDelta(d)
			}
			if stopCompleteAction&&!parser.inThink&&agentCompleteStreamAction(agentStream.String(),s.opts.model){return false}
			// Budget forcing only while still inside think with
			// no content yet: a chunk that closes </think> and
			// already carries the answer/tool call must not be
			// discarded for a forced re-ask (content after think
			// is the whole point). thinkChars/4 is the token
			// estimate available on a text stream.
			if budget > 0 && parser.inThink && contentChars == 0 && thinkChars/4 >= budget {
				s.thinkBudgetHit = true
				return false
			}
		}
		return !interrupted.Load()
	}
	engine := s.plannedEngine()
	telemetrySetModel(s.opts.model, engine)
	if s.deps.mode == "mlx" || s.deps.mode == "llama" || !s.nativeOK {
		// External backend: no layer/token stream to report,
		// phase is honestly just "generating".
		defer telemetryBeginGeneration(s.opts.model, engine, promptEst, maxNew, plan.ContextTokens)()
		telemetrySetPhase("generating")
	}
	var text string
	var err error
	if s.deps.mode == "mlx" {
		if s.deps.mlx == nil {
			err = fmt.Errorf("run: MLX engine unavailable for %s", s.opts.model.Name)
		} else {
			text, err = s.deps.mlx(s.history, maxNew, plan, onText)
		}
	} else if s.deps.mode == "llama" || !s.nativeOK {
		if s.deps.fallback == nil {
			err = fmt.Errorf("run: model %s has no llama.cpp backend (kind=%s); use the native engine: LIGHTLLAMA_ENGINE=native lightllama run %s", s.opts.model.Name, s.opts.model.Kind, s.opts.model.Name)
		} else {
			text, err = s.deps.fallback(s.history, maxNew, plan, onText)
		}
		if err != nil && s.deps.autoLlama && s.deps.native != nil && streamed == 0 && strings.TrimSpace(text) == "" {
			// Auto routing picked llama.cpp for speed; if it cannot
			// even start (llama-cli download failed, no network), the
			// native engine — which needs no download when the GGUF
			// is already local — is the answer, not a dead end.
			// Explicit LIGHTLLAMA_ENGINE=llama stays strict.
			s.errPrintf("run: llama.cpp backend failed (%v); falling back to LightLlama native engine for %s\n", err, s.opts.model.Name)
			engine = "LightLlama native (fallback from llama.cpp auto)"
			text, err = s.deps.native(s.history, maxNew, plan, onText)
			if err != nil {
				err = fmt.Errorf("llama.cpp backend and native engine both failed: %w", err)
			}
		}
	} else {
		text, err = s.deps.native(s.history, maxNew, plan, onText)
		if err != nil && streamed == 0 && strings.TrimSpace(text) == "" && s.deps.fallback != nil {
			s.errPrintf("run: native engine failed (%v); falling back to llama.cpp backend for %s (LIGHTLLAMA_FALLBACK=none disables this)\n", err, s.opts.model.Name)
			s.nativeOK = false
			engine = "llama.cpp (fallback)"
			text, err = s.deps.fallback(s.history, maxNew, plan, onText)
			if err != nil {
				err = fmt.Errorf("native engine and llama.cpp fallback both failed: %w", err)
			}
		}
	}
	stop()
	for _, d := range parser.flush() {
		emitDelta(d)
	}
	if s.live != nil {
		s.live.Stop() // erase before reply/stats print
	}
	printer.close()
	// Split reasoning from content for history/tool parsing,
	// including truncated shapes (bare thinking, second unclosed
	// block after a usable answer, partial close tag at EOS).
	reasoning, text, endedInThink := splitThinkReply(text, startsInThink)
	if thinkChars == 0 && reasoning != "" {
		// Non-streaming backend (llama.cpp/MLX): thinking never
		// passed onText, so show it now instead of dropping it.
		printer.write(reasoning)
		printer.close()
	}
	if s.agentWS != nil {
		text = cleanAgentReply(text)
	}
	if interrupted.Load() {
		s.agentInterrupted = s.agentWS != nil
		s.errPrintf("\nrun: generation interrupted (Ctrl-C)\n")
	}
	if s.agentWS == nil {
		if streamed == 0 && strings.TrimSpace(text) != "" {
			fmt.Fprint(s.out, text) // non-streaming backend (llama.cpp)
		}
		if streamed > 0 && lastStreamed != '\n' {
			fmt.Fprintln(s.out)
		} else if streamed == 0 && text != "" && !strings.HasSuffix(text, "\n") {
			fmt.Fprintln(s.out)
		}
	}
	// EOS / max_new inside think (or an immediate EOS in agent
	// mode) with no content is not an answer: force one. Agent:
	// thinkBudgetHit makes agentTurn re-ask with think off, and
	// the (possibly empty) assistant turn is kept below so that
	// check is reached. Plain chat: one retry below with think
	// off and a fresh max_new, instead of silence. Content that
	// already arrived after </think> is never forced away, even
	// if a later think block was left unclosed.
	noAnswer := err == nil && !interrupted.Load() && strings.TrimSpace(text) == ""
	forceAgent := s.agentWS != nil && noAnswer
	if forceAgent && !s.thinkBudgetHit {
		s.errPrintf("run: generation ended with no answer/tool call (EOS or max_new=%d, ended_in_think=%v); forcing next agent step with think off\n", maxNew, endedInThink)
	}
	if forceAgent {
		s.thinkBudgetHit = true
	}
	if strings.TrimSpace(text) == "" && reasoning == "" && err == nil && !forceAgent {
		s.errPrintf("run: model produced no output (immediate EOS?)\n")
	}
	s.recordTurnStats(engine, plan, promptEst, reasoning+text, err, turnStart, firstChunkAt, firstChunkAt > 0, cacheBefore, tracker, ioTracker, rss, perfBefore)
	if err != nil && strings.TrimSpace(text) == "" {
		s.history = s.history[:len(s.history)-1] // roll back user turn
		return err
	}
	// Native plain chat: retry once on EOS, a closed reasoning-only
	// reply or a forced budget stop. The previous estimate of max_new
	// missed early EOS. Never retry a usable answer or a backend that
	// cannot change its reasoning template; do not promote reasoning
	// to final content and do not duplicate the user turn.
	if s.agentWS == nil && noAnswer && (endedInThink || reasoning != "" || s.thinkBudgetHit) &&
		s.deps.setEffort != nil && strings.HasPrefix(engine, "LightLlama native") && s.thinkEffort() != "off" {
		s.errPrintf("run: generation ended with no final answer (EOS, think budget or max_new=%d); retrying once with think off\n", maxNew)
		s.thinkForceOff = true
		retryErr := s.turn()
		s.thinkForceOff = false
		return retryErr
	}
	if s.agentWS == nil && noAnswer {
		if endedInThink || reasoning != "" {
			s.errPrintf("run: model produced reasoning but no final answer; incomplete turn discarded, try /think off\n")
		}
		s.history = s.history[:len(s.history)-1]
		return nil
	}
	if strings.TrimSpace(text) != "" || reasoning != "" || forceAgent {
		s.history = append(s.history, ChatMessage{Role: "assistant", Content: strings.TrimSpace(text), Reasoning: reasoning})
		remember("user", s.history[len(s.history)-2].Content)
		remember("assistant", strings.TrimSpace(text))
	}
	return err
}

// recordTurnStats builds the measured per-response statistics,
// folds them into the session aggregate and, in debug mode, prints
// the block to errOut (stdout stays the clean reply).
func (s *chatSession) recordTurnStats(engine string, plan ContextPlan, promptEst int, text string, turnErr error, start time.Time, firstChunkAt time.Duration, streamed bool, cacheBefore fetchCacheMetrics, tracker *expertTracker, ioTracker *ioWaitTracker, rss *rssSampler, perfBefore perfSnapshot) {
	total := time.Since(start)
	tracker.stop()
	ioTracker.stop()
	t := &turnStats{
		Engine: engine, Model: s.opts.model.Name,
		ContextTokens: plan.ContextTokens, KVType: plan.KVType,
		PromptTokens: promptEst, PromptEstimated: true,
		GeneratedTokens: estimateTokens(text), GeneratedEstimated: true,
		Total: total, PeakRSSBytes: rss.Peak(), RSSBytes: processRSSBytes(),
	}
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	t.HeapAlloc = ms.HeapAlloc
	native := strings.HasPrefix(engine, "LightLlama native")
	// TTFT only for the token-streamed native engine: a backend
	// chunk is the whole reply arriving, not a first token.
	if native && streamed && firstChunkAt > 0 {
		t.TTFT, t.TTFTKnown = firstChunkAt, true
	}
	if native && s.deps.nativeStats != nil {
		if ns := s.deps.nativeStats(); ns != nil {
			t.PromptTokens, t.PromptEstimated = ns.PromptTokens, false
			t.GeneratedTokens, t.GeneratedEstimated = ns.GeneratedTokens, false
			if ns.ContextTokens > 0 {
				t.ContextTokens = ns.ContextTokens
			}
			if ns.KVType != "" {
				t.KVType = ns.KVType
			}
		}
	}
	if !native && s.deps.backendStats != nil {
		if bs := s.deps.backendStats(); bs != nil {
			if bs.PromptTokens > 0 {
				t.PromptTokens, t.PromptEstimated = bs.PromptTokens, false
			}
			if bs.GeneratedTokens > 0 {
				t.GeneratedTokens, t.GeneratedEstimated = bs.GeneratedTokens, false
			}
			if bs.PromptTokPerS > 0 {
				t.PromptTokPerS, t.PromptTokPerSKnown = bs.PromptTokPerS, true
			}
			if bs.DecodeTokPerS > 0 {
				t.DecodeTokPerS, t.DecodeKnown = bs.DecodeTokPerS, true
			}
			t.BackendPeakBytes = bs.PeakMemoryBytes
		}
	}
	if native && !t.DecodeKnown && t.TTFTKnown && t.GeneratedTokens >= 2 && total > t.TTFT {
		t.DecodeTokPerS = float64(t.GeneratedTokens-1) / (total - t.TTFT).Seconds()
		t.DecodeKnown = true
		t.DecodeEstimated = t.GeneratedEstimated
		if !t.GeneratedEstimated {
			st := telemetryStateCopy()
			if st.generated == t.GeneratedTokens {
				if rate, ok := st.tokPerSLocked(time.Now()); ok {
					t.DecodeTokPerS = rate
				}
			}
		}
	}
	cacheAfter := expertFetchCacheMetrics()
	t.Cache = diffCache(cacheBefore, cacheAfter)
	t.CacheKnown = native || t.Cache.moved()
	// Time split: measured for native turns; a llama.cpp fallback
	// after a failed native attempt keeps the native IO part (the
	// backend's own network/SSD/compute stays n/d, see format).
	ioTracker.mu.Lock()
	t.IOWall = ioTracker.ioWall
	t.NetworkWait = ioTracker.waits[ioNetwork]
	t.SSDWait = ioTracker.waits[ioSSD]
	t.LocalWait = ioTracker.waits[ioLocal]
	ioTracker.mu.Unlock()
	t.GateWait = time.Duration(t.Cache.GateWaitDemandMs) * time.Millisecond
	t.IOKnown = native || t.IOWall > 0 || t.NetworkWait+t.SSDWait+t.LocalWait > 0
	tracker.mu.Lock()
	t.ExpertsRouted = tracker.routed
	t.ExpertsUnique = len(tracker.set)
	t.expertSet = tracker.set
	tracker.mu.Unlock()
	t.ExpertsKnown = t.ExpertsRouted > 0
	if native && s.deps.routeStatus != nil {
		t.RouteStatus = s.deps.routeStatus()
	}
	if turnErr != nil {
		t.Err = turnErr.Error()
	}
	if t.DecodeKnown && t.DecodeTokPerS > 0 {
		s.lastTokPerS = t.DecodeTokPerS
	}
	if native && os.Getenv("LIGHTLLAMA_PERF_REPORT") != "0" { t.PerfReport=formatPerfReport(t,perfBefore,capturePerfSnapshot())
		_,_,footprint:=readDarwinTelemetry()
		if footprint>0 { t.PerfReport+=fmt.Sprintf("[perf] unified_footprint_mib=%.1f fetch_ram_mib=%.1f fetch_budget_mib=%.1f\\n",float64(footprint)/(1<<20),float64(cacheAfter.MemStoredBytes)/(1<<20),float64(cacheAfter.MemBudgetBytes)/(1<<20)) } }
	s.stats.add(t)
	if s.debug {
		fmt.Fprint(s.errOut, formatTurnStats(t))
	} else if t.PerfReport != "" && (statusLineEnabled(s.errOut) || envTruthy(os.Getenv("LIGHTLLAMA_PERF_REPORT"))) {
		fmt.Fprint(s.errOut,t.PerfReport)
	} else if t.DecodeKnown && t.DecodeTokPerS > 0 && !t.DecodeEstimated && statusLineEnabled(s.errOut) {
		fmt.Fprintln(s.errOut, formatChatSpeed(t))
	}
}

const chatHelp = `Available Commands:
  /set system <text>   Set the system message
  /show info           Show model information
  /show system         Show the system message
  /debug [on|off]      Toggle debug: technical logs + stats after each reply
  /think [on|off|auto] Show model thinking live, dimmed (auto: interactive/agent;
                       native auto = effort low, agent auto also caps thinking). /think budget <n|0>
  /stats               Last-response and session statistics (TTFT, tok/s,
                       tokens, RAM, CDN/cache, experts, engine, context/KV)
  /files:<dir> [task]  Grant agent tools over <dir> (+subdirs): list/read/
                       search/write/edit/shell. files:<dir> also works; /files off revokes.
  /permission <mode>   Agent permissions: ask|auto|full
  /agent               Show agent status
  /project [<dir> [task]]  Alias for /files; /project off revokes.
  /projects            Show the active project (if any)
  /model <name>       Switch model and clear conversation (agent off first)\n  /params             Show current generation parameters\n  /set temp|top_p|max_new|context <n>   Adjust next generation\n  /models [--remote]   Show registered models (or all catalog aliases)
  /pull <model>        Register model metadata/chunk map; keep current model
  /top [--json]        One-shot telemetry for this process (no TUI)
  /clear               Clear session context (keeps the system message)
  /bye                 Exit
  /?, /help            Help for a command

Normal mode is clean (reply only). Start with --verbose/--debug or
LIGHTLLAMA_DEBUG=1 for debug from the first reply.
Use """ to begin a multi-line message.
Ctrl-C stops generation; /bye exits.
`

// runChat is the testable core of `lightllama run`. interactive=true
// is the REPL; interactive=false with no prompt reads the whole
// stdin as one prompt (Ollama pipe behaviour).
func runChat(args []string, in io.Reader, out, errOut io.Writer, interactive bool, depsFor func(Model) (chatDeps, error)) error {
	opts, err := parseRunArgs(args)
	if err != nil {
		return err
	}
	deps, err := depsFor(opts.model)
	if err != nil {
		return err
	}
	if deps.mode == "llama" && deps.fallback == nil {
		return fmt.Errorf("run: model %s has no llama.cpp backend (kind=%s); use the native engine: LIGHTLLAMA_ENGINE=native lightllama run %s", opts.model.Name, opts.model.Kind, opts.model.Name)
	}
	if deps.mode == "mlx" && deps.mlx == nil {
		return fmt.Errorf("run: MLX engine unavailable for %s", opts.model.Name)
	}
	if deps.mode != "llama" && deps.mode != "mlx" && deps.native == nil {
		return fmt.Errorf("run: native engine unavailable for %s", opts.model.Name)
	}
	s := &chatSession{opts: opts, deps: deps, depsFor: depsFor, out: out, errOut: errOut, nativeOK: true, in: in, interactive: interactive, agentPerm: permAsk, thinkMode: thinkModeFromEnv()}
	if opts.permission != "" {
		s.agentPerm = opts.permission
	}
	if opts.files != "" {
		if err := s.enableAgent(opts.files, s.agentPerm); err != nil {
			return err
		}
	}
	// Clean normal mode: technical logs only in debug. Restore the
	// legacy always-on logging for serve/native-run on exit.
	s.setDebug(opts.verbose || envTruthy(os.Getenv("LIGHTLLAMA_DEBUG")))
	defer func() {
		s.setDebug(false)
		setTechLogs(true)
	}()
	if opts.prompt != "" || !interactive {
		prompt := opts.prompt
		if prompt == "" {
			data, err := io.ReadAll(in)
			if err != nil {
				return err
			}
			prompt = strings.TrimSpace(string(data))
			if prompt == "" {
				return fmt.Errorf("usage: %s", runUsage)
			}
		}
		prompt = normalizeProjectDirective(prompt)
		if path, task, ok := parseFilesDirective(prompt); ok {
			if path == "" || path == "off" {
				return fmt.Errorf("usage: /files:<dir> <task> (or --files <dir>)")
			}
			if err := s.enableAgent(path, s.agentPerm); err != nil {
				return err
			}
			prompt = task
			if prompt == "" {
				return fmt.Errorf("usage: /files:<dir> <task>")
			}
		}
		s.history = append(s.history, ChatMessage{Role: "user", Content: prompt})
		if s.agentWS != nil {
			return s.agentTurn()
		}
		return s.turn()
	}
	// Name the real engine; never claim native streaming on a
	// backend that does not stream here.
	engineNote := "native engine, streaming"
	switch s.plannedEngine() {
	case "llama.cpp (auto)":
		engineNote = "llama.cpp engine (auto)"
	case "llama.cpp", "llama.cpp (fallback)":
		engineNote = "llama.cpp engine"
	case "MLX (mlx-lm)":
		engineNote = "MLX engine (mlx-lm)"
	}
	fmt.Fprintf(out, "LightLlama running %s (%s). Type /bye to exit, /? for help.\n", opts.model.Name, engineNote)
	scanner := bufio.NewScanner(in)
	s.scanner = scanner
	// Default scanner cap is 64KiB/line: a longer pasted prompt used
	// to end the session silently, as if EOF.
	scanner.Buffer(make([]byte, 0, 64*1024), 10*1024*1024)
	for {
		fmt.Fprint(out, ">>> ")
		if !scanner.Scan() {
			if err := scanner.Err(); err != nil {
				return err
			}
			fmt.Fprintln(out)
			return nil
		}
		line := normalizeProjectDirective(strings.TrimSpace(scanner.Text()))
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, `"""`) {
			rest := strings.TrimSpace(strings.TrimPrefix(line, `"""`))
			if rest != "" && strings.HasSuffix(rest, `"""`) {
				line = strings.TrimSpace(strings.TrimSuffix(rest, `"""`))
			} else {
				var lines []string
				if rest != "" {
					lines = append(lines, rest)
				}
				for {
					fmt.Fprint(out, "... ")
					if !scanner.Scan() {
						break
					}
					l := scanner.Text()
					if strings.TrimSpace(l) == `"""` {
						break
					}
					lines = append(lines, l)
				}
				line = strings.TrimSpace(strings.Join(lines, "\n"))
			}
			if line == "" {
				continue
			}
		} else if path, task, ok := parseFilesDirective(line); ok {
			// Recognise aliases even without a task (or when revoking).
			// Never send explicit file directives to the language model.
			if path == "" || path == "off" || task == "" {
				if err := s.agentCommand(line, strings.Fields(line)); err != nil {
					fmt.Fprintln(errOut, "Error:", err)
				}
				continue
			}
			if err := s.enableAgent(path, s.agentPerm); err != nil {
				fmt.Fprintln(errOut, "Error:", err)
				continue
			}
			line = task
			s.history = append(s.history, ChatMessage{Role: "user", Content: line})
			if err := s.agentTurn(); err != nil {
				fmt.Fprintln(errOut, "Error:", err)
			}
			continue
		} else if strings.HasPrefix(line, "/") || line == "exit" || line == "quit" {
			done, err := s.command(line)
			if err != nil {
				fmt.Fprintln(errOut, "Error:", err)
			}
			if done {
				return nil
			}
			continue
		}
		s.history = append(s.history, ChatMessage{Role: "user", Content: line})
		turnFn := s.turn
		if s.agentWS != nil {
			turnFn = s.agentTurn
		}
		if err := turnFn(); err != nil {
			// Interactive: report and keep chatting (history already
			// rolled back / partial kept by turn).
			fmt.Fprintln(errOut, "Error:", err)
		}
	}
}

// Keep project grants on the existing /files parser and permission path.
// Alias only whole command names; normal prompts and filenames remain intact.
func normalizeProjectDirective(line string) string {
	if line == "/projects" || line == "/project" { return "/files" }
	for _, suffix := range []string{":", " ", "\t", `\:`} {
		if strings.HasPrefix(line, "/project"+suffix) {
			return "/files"+line[len("/project"):]
		}
	}
	return line
}

func (s *chatSession) commandModels(args []string) error {
	if len(args)>1 || (len(args)==1 && args[0]!="--remote") {
		return fmt.Errorf("usage: /models [--remote]")
	}
	entries,err:=storedModelEntriesErr()
	if err!=nil{return err}
	fmt.Fprintf(s.out,"%-28s %10s %-14s %s\n","NAME","SIZE","KIND","STATUS")
	installed:=map[string]bool{}
	for _,e:=range entries{
		installed[e.Name]=true
		fmt.Fprintf(s.out,"%-28s %7.3f GB %-14s %s\n",e.Name,float64(e.Size)/1e9,e.Model.Kind,"registered")
	}
	if len(args)==1{
		names:=make([]string,0,len(aliases))
		for n:=range aliases{if !installed[n]{names=append(names,n)}}
		sort.Strings(names)
		for _,n:=range names{m:=aliases[n];fmt.Fprintf(s.out,"%-28s %7.3f GB %-14s %s\n",n,m.SizeGB,m.Kind,"remote")}
	} else if len(entries)==0 {
		fmt.Fprintln(s.out,"No models registered yet. Use /models --remote or /pull <model>.")
	}
	fmt.Fprintf(s.out,"Current model: %s\n",s.opts.model.Name)
	return nil
}

// command handles one /-command; done=true exits the REPL.
func (s *chatSession) command(line string) (bool, error) {
	line=normalizeProjectDirective(strings.TrimSpace(line))
	fields := strings.Fields(line)
	if len(fields)==0{return false,nil}
	switch fields[0] {
	case "/bye", "/exit", "exit", "quit":
		return true, nil
	case "/?", "/help":
		fmt.Fprint(s.out, chatHelp)
	case "/debug":
		switch {
		case len(fields) == 1:
			s.setDebug(!s.debug)
		case len(fields) == 2 && (fields[1] == "on" || fields[1] == "off"):
			s.setDebug(fields[1] == "on")
		default:
			return false, fmt.Errorf("unknown /debug command (want: /debug [on|off])")
		}
		if s.debug {
			fmt.Fprintln(s.out, "Debug on: technical logs + stats after each reply (/stats anytime, /debug to turn off).")
		} else {
			fmt.Fprintln(s.out, "Debug off: clean replies (/stats still available).")
		}
	case "/think":
		switch {
		case len(fields) == 1:
			fmt.Fprintf(s.out, "think=%s effort=%q agent_budget=%d tokens (0=unlimited)\n", s.thinkMode, s.thinkEffort(), s.agentThinkBudget())
		case len(fields) == 2 && (fields[1] == "on" || fields[1] == "off" || fields[1] == "auto"):
			s.thinkMode = fields[1]
			fmt.Fprintf(s.out, "think=%s (effort=%q, agent_budget=%d)\n", s.thinkMode, s.thinkEffort(), s.agentThinkBudget())
		case len(fields) == 3 && fields[1] == "budget":
			n, err := strconv.Atoi(fields[2])
			if err != nil || n < 0 {
				return false, fmt.Errorf("unknown /think command (want: /think [on|off|auto] | /think budget <n|0>)")
			}
			s.thinkBudget, s.thinkBudgetSet = n, true
			fmt.Fprintf(s.out, "think budget=%d tokens/step (0=unlimited)\n", n)
		default:
			return false, fmt.Errorf("unknown /think command (want: /think [on|off|auto] | /think budget <n|0>)")
		}
	case "/stats":
		if len(fields) != 1 {
			return false, fmt.Errorf("unknown /stats command (want: /stats)")
		}
		if s.stats.Turns == 0 {
			plan := s.plan()
			fmt.Fprintf(s.out, "model=%s engine=%s context=%d kv=%s debug=%v\n",
				s.opts.model.Name, s.plannedEngine(), plan.ContextTokens, plan.KVType, s.debug)
			if s.deps.routeStatus != nil {
				fmt.Fprintf(s.out, "index: %s\n", s.deps.routeStatus())
			}
		}
		fmt.Fprint(s.out, formatSessionStats(&s.stats))
		if s.stats.Turns > 0 && s.nativeOK && s.deps.mode == "native" {
			fmt.Fprintf(s.out, "gpu-dispatch: %s\n", gpuDispatchStatus())
		}
	case "/clear":
		var kept []ChatMessage
		for _, msg := range s.history {
			if msg.Role == "system" {
				kept = append(kept, msg)
			}
		}
		s.history = kept
		fmt.Fprintln(s.out, "Cleared session context.")
	case "/params":
		cfg:=samplerFromEnv();fmt.Fprintf(s.out,"temp=%g top_p=%g max_new=%d context=%d think=%s\n",cfg.Temperature,cfg.TopP,maxNewFromEnv(512),s.plan().ContextTokens,s.thinkMode)
	case "/model":
		if len(fields)==1 {fmt.Fprintln(s.out,s.opts.model.Name);break}
		if len(fields)!=2{return false,fmt.Errorf("usage: /model <name>")}
		if s.agentWS!=nil{return false,fmt.Errorf("disable agent with /files off before switching model")}
		if s.depsFor==nil{return false,fmt.Errorf("model switching unavailable")}
		m,e:=resolve(fields[1]);if e!=nil{return false,e};deps,e:=s.depsFor(m);if e!=nil{return false,e}
		if (deps.mode=="llama" && deps.fallback==nil)||(deps.mode=="mlx" && deps.mlx==nil)||(deps.mode!="llama" && deps.mode!="mlx" && deps.native==nil){return false,fmt.Errorf("model engine unavailable for %s",m.Name)}
		s.opts.model=m;s.deps=deps;s.nativeOK=true;s.history=nil;s.stats=sessionStats{};telemetrySetModel(m,s.plannedEngine());fmt.Fprintf(s.out,"Model switched to %s; conversation cleared.\n",m.Name)
	case "/set":
		if len(fields)==3 && fields[1]!="system" {if err:=setChatParameter(fields[1],fields[2]);err!=nil{return false,err};fmt.Fprintf(s.out,"%s=%s (next generation)\n",fields[1],fields[2]);break}
		if len(fields) >= 3 && fields[1] == "system" {
			// Strip "/set", "system" by fields so extra spaces/tabs
			// do not leak the command itself into the system prompt.
			text := strings.TrimSpace(line)
			text = strings.TrimSpace(strings.TrimPrefix(text, fields[0]))
			text = strings.TrimSpace(strings.TrimPrefix(text, fields[1]))
			s.history = append([]ChatMessage{{Role: "system", Content: text}},
				nonSystem(s.history)...)
			fmt.Fprintln(s.out, "Set system message.")
		} else {
			return false, fmt.Errorf("unknown /set command (want: /set system <text> or /set temp|top_p|max_new|context <n>)")
		}
	case "/show":
		if len(fields) == 2 && fields[1] == "info" {
			plan := s.plan()
			fmt.Fprintf(s.out, "model=%s kind=%s size=%.3fGB runnable_llama=%v engine=%s context=%d kv=%s history=%d debug=%v\n",
				s.opts.model.Name, s.opts.model.Kind, s.opts.model.SizeGB, s.opts.model.Runnable, s.plannedEngine(), plan.ContextTokens, plan.KVType, len(s.history), s.debug)
			if s.deps.routeStatus != nil {
				fmt.Fprintf(s.out, "index: %s\n", s.deps.routeStatus())
			}
		} else if len(fields) == 2 && fields[1] == "system" {
			for _, msg := range s.history {
				if msg.Role == "system" {
					fmt.Fprintln(s.out, msg.Content)
					return false, nil
				}
			}
			fmt.Fprintln(s.out, "No system message set.")
		} else {
			return false, fmt.Errorf("unknown /show command (want: /show info | /show system)")
		}
	case "/models", "/list":
		return false,s.commandModels(fields[1:])
	case "/pull":
		// Use the existing header-only model registration path. Do not
		// switch or tear down the loaded inference session unexpectedly.
		return false,runPullCommand(fields[1:],s.out,inspectShardModel)
	case "/top":
		if len(fields)>2 || (len(fields)==2 && fields[1]!="--json"){
			return false,fmt.Errorf("usage: /top [--json]")
		}
		// REPL owns stdin (including buffered lines), so a full TUI
		// here could consume messages. Render a one-shot PID snapshot.
		args:=[]string{"--once","--pid",strconv.Itoa(os.Getpid())}
		if len(fields)==2 {args=append(args,"--json")}
		return false,runTopCommand(args,s.out,s.in)
	case "/files", "/permission", "/agent":
		return false, s.agentCommand(line, fields)
	default:
		if strings.HasPrefix(fields[0], "/files:") {
			return false, s.agentCommand(line, fields)
		}
		return false, fmt.Errorf("unknown command %q (type /? for help)", fields[0])
	}
	return false, nil
}

func nonSystem(messages []ChatMessage) []ChatMessage {
	var out []ChatMessage
	for _, msg := range messages {
		if msg.Role != "system" {
			out = append(out, msg)
		}
	}
	return out
}

// watchInterrupt sets flag on the first Ctrl-C during generation so
// the engine stops at the next token instead of killing the chat.
// The returned func restores default signal handling.
func watchInterrupt(flag *atomic.Bool) func() {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, os.Interrupt)
	done := make(chan struct{})
	go func() {
		select {
		case <-ch:
			flag.Store(true)
			// A second Ctrl-C (e.g. stuck in a long prefill, where the
			// stop flag is only polled per generated token) exits.
			select {
			case <-ch:
				os.Exit(130)
			case <-done:
			}
		case <-done:
		}
	}()
	return func() {
		signal.Stop(ch)
		close(done)
	}
}

// runRunCommand is `lightllama run` with real stdin/stdout: a TTY
// gets the interactive REPL, a pipe is read as a single prompt.
func runRunCommand(args []string) error {
	interactive := false
	if st, err := os.Stdin.Stat(); err == nil && st.Mode()&os.ModeCharDevice != 0 {
		interactive = true
	}
	return runChat(args, os.Stdin, os.Stdout, os.Stderr, interactive, productionChatDeps)
}

func formatChatSpeed(t *turnStats) string {
	line := fmt.Sprintf("[speed] %.2f tok/s avg | %.2f s/tok | %d tokens", t.DecodeTokPerS, 1/t.DecodeTokPerS, t.GeneratedTokens)
	if t.TTFTKnown {
		line += fmt.Sprintf(" | TTFT %s", t.TTFT.Round(time.Millisecond))
	}
	return line
}

func setChatParameter(name,value string)error{
 var key string
 switch name {
 case "temp","top_p":
  v,e:=strconv.ParseFloat(value,64);max:=2.0
  if name=="top_p"{max=1;key="LIGHTLLAMA_TOP_P"}else{key="LIGHTLLAMA_TEMP"}
  if e!=nil||!(v>=0&&v<=max){return fmt.Errorf("invalid %s (0..%g)",name,max)}
 case "max_new","context":
  v,e:=strconv.Atoi(value);lo,hi:=1,16384
  if name=="context"{lo,hi=512,131072;key="LIGHTLLAMA_CONTEXT"}else{key="LIGHTLLAMA_MAX_NEW"}
  if e!=nil||v<lo||v>hi{return fmt.Errorf("invalid %s (%d..%d)",name,lo,hi)}
 default:return fmt.Errorf("unknown parameter %q",name)
 }
 return os.Setenv(key,value)
}
