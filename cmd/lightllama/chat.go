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

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"sync/atomic"
)

const runUsage = "lightllama run [--verbose] <model> [prompt...]"

// chatTurnFunc generates one assistant reply for the full history,
// streaming decoded chunks to onText (return false to stop early).
// It returns the full reply text; on error it may still return the
// partial text generated before the failure.
type chatTurnFunc func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error)

// chatDeps are the injectable engines for runChat (tests use fakes).
type chatDeps struct {
	native    chatTurnFunc // nil = native unavailable
	fallback  chatTurnFunc // llama.cpp; nil = no fallback for this model
	mode      string       // "native" (native-first) or "llama"
	autoLlama bool         // mode=llama chosen by auto routing, not explicit LIGHTLLAMA_ENGINE=llama
}

type runOptions struct {
	model   Model
	prompt  string // "" = interactive / piped stdin
	verbose bool
}

// parseRunArgs parses `run [--verbose] [--nowordwrap] <model>
// [prompt...]`. Flags Ollama accepts but LightLlama cannot honour
// (--keepalive, --format) are clear errors, not silently ignored.
func parseRunArgs(args []string) (runOptions, error) {
	var opts runOptions
	i := 0
	for i < len(args) {
		switch a := args[i]; {
		case a == "--verbose":
			opts.verbose = true
			i++
		case a == "--nowordwrap":
			i++ // output is never word-wrapped, so this is honoured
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

// engineMode resolves LIGHTLLAMA_ENGINE to "native" or "llama".
func engineMode(getenv func(string) string) (string, error) {
	switch v := strings.ToLower(strings.TrimSpace(getenv("LIGHTLLAMA_ENGINE"))); v {
	case "", "auto", "native":
		return "native", nil
	case "llama", "llama.cpp", "llamacpp":
		return "llama", nil
	default:
		return "", fmt.Errorf("run: LIGHTLLAMA_ENGINE=%q, want native or llama", v)
	}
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
			fmt.Fprintf(os.Stderr, "run: auto engine: llama.cpp for small dense %s (LIGHTLLAMA_ENGINE=native forces LightLlama native)\n", m.Name)
		}
	}
	if mode == "llama" && !fallbackEligible(m) {
		return deps, fallbackUnavailableError(m)
	}
	var session *nativeSession
	var openErr error
	opened := false
	deps.native = func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
		if !opened {
			opened = true
			session, openErr = openNativeSession(m)
		}
		if openErr != nil {
			return "", openErr
		}
		return session.generateText(messages, maxNew, plan, onText)
	}
	if fallbackEligible(m) && !strings.EqualFold(os.Getenv("LIGHTLLAMA_FALLBACK"), "none") {
		deps.fallback = func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
			// llama.cpp backend is not token-streamed here: the whole
			// reply arrives at once and runChat prints it.
			return runModel(m, transcriptPrompt(messages))
		}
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
	out      io.Writer
	errOut   io.Writer
	history  []ChatMessage
	nativeOK bool // false once native failed and fallback took over
}

func (s *chatSession) plan() ContextPlan {
	return autoContextPlan(s.opts.model, transcriptPrompt(s.history), 0)
}

// turn sends the current history (last message = new user turn),
// streams the reply to out, and appends the assistant reply to
// history. On error with no partial text the user turn is rolled
// back so the next turn does not send two user messages in a row.
func (s *chatSession) turn() error {
	maxNew := maxNewFromEnv(512)
	plan := s.plan()
	if budget := plan.ContextTokens - maxNew - 64; budget > 0 {
		var dropped int
		s.history, dropped = trimHistory(s.history, budget)
		if dropped > 0 {
			fmt.Fprintf(s.errOut, "run: dropped %d oldest message(s) to fit context=%d\n", dropped, plan.ContextTokens)
			plan = s.plan()
		}
	}
	if s.opts.verbose {
		fmt.Fprintf(s.errOut, "run model=%s kind=%s engine=%s context=%d kv=%s max_new=%d history=%d\n",
			s.opts.model.Name, s.opts.model.Kind, s.deps.mode, plan.ContextTokens, plan.KVType, maxNew, len(s.history))
	}
	streamed := 0
	lastStreamed := byte(0)
	var interrupted atomic.Bool
	stop := watchInterrupt(&interrupted)
	onText := func(chunk string) bool {
		if chunk != "" {
			fmt.Fprint(s.out, chunk)
			streamed += len(chunk)
			lastStreamed = chunk[len(chunk)-1]
		}
		return !interrupted.Load()
	}
	var text string
	var err error
	if s.deps.mode == "llama" || !s.nativeOK {
		if s.deps.fallback == nil {
			s.history = s.history[:len(s.history)-1]
			return fmt.Errorf("run: model %s has no llama.cpp backend (kind=%s); use the native engine: LIGHTLLAMA_ENGINE=native lightllama run %s", s.opts.model.Name, s.opts.model.Kind, s.opts.model.Name)
		}
		text, err = s.deps.fallback(s.history, maxNew, plan, onText)
		if err != nil && s.deps.autoLlama && s.deps.native != nil && streamed == 0 && strings.TrimSpace(text) == "" {
			// Auto routing picked llama.cpp for speed; if it cannot
			// even start (llama-cli download failed, no network), the
			// native engine — which needs no download when the GGUF
			// is already local — is the answer, not a dead end.
			// Explicit LIGHTLLAMA_ENGINE=llama stays strict.
			fmt.Fprintf(s.errOut, "run: llama.cpp backend failed (%v); falling back to LightLlama native engine for %s\n", err, s.opts.model.Name)
			text, err = s.deps.native(s.history, maxNew, plan, onText)
			if err != nil {
				err = fmt.Errorf("llama.cpp backend and native engine both failed: %w", err)
			}
		}
	} else {
		text, err = s.deps.native(s.history, maxNew, plan, onText)
		if err != nil && streamed == 0 && strings.TrimSpace(text) == "" && s.deps.fallback != nil {
			fmt.Fprintf(s.errOut, "run: native engine failed (%v); falling back to llama.cpp backend for %s (LIGHTLLAMA_FALLBACK=none disables this)\n", err, s.opts.model.Name)
			s.nativeOK = false
			text, err = s.deps.fallback(s.history, maxNew, plan, onText)
			if err != nil {
				err = fmt.Errorf("native engine and llama.cpp fallback both failed: %w", err)
			}
		}
	}
	stop()
	if interrupted.Load() {
		fmt.Fprintln(s.errOut, "\nrun: generation interrupted (Ctrl-C); partial reply kept")
	}
	if streamed == 0 && strings.TrimSpace(text) != "" {
		fmt.Fprint(s.out, text) // non-streaming backend (llama.cpp)
	}
	if streamed > 0 && lastStreamed != '\n' {
		fmt.Fprintln(s.out)
	} else if streamed == 0 && text != "" && !strings.HasSuffix(text, "\n") {
		fmt.Fprintln(s.out)
	}
	if strings.TrimSpace(text) == "" && err == nil {
		fmt.Fprintln(s.errOut, "run: model produced no output (immediate EOS?)")
	}
	if err != nil && strings.TrimSpace(text) == "" {
		s.history = s.history[:len(s.history)-1] // roll back user turn
		return err
	}
	if strings.TrimSpace(text) != "" {
		s.history = append(s.history, ChatMessage{Role: "assistant", Content: strings.TrimSpace(text)})
		remember("user", s.history[len(s.history)-2].Content)
		remember("assistant", strings.TrimSpace(text))
	}
	return err
}

const chatHelp = `Available Commands:
  /set system <text>   Set the system message
  /show info           Show model information
  /show system         Show the system message
  /clear               Clear session context (keeps the system message)
  /bye                 Exit
  /?, /help            Help for a command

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
	if deps.mode != "llama" && deps.native == nil {
		return fmt.Errorf("run: native engine unavailable for %s", opts.model.Name)
	}
	s := &chatSession{opts: opts, deps: deps, out: out, errOut: errOut, nativeOK: true}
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
		s.history = []ChatMessage{{Role: "user", Content: prompt}}
		return s.turn()
	}
	engineNote := "native engine, streaming"
	if deps.mode == "llama" {
		// Auto mode routes small dense models to llama.cpp; say so
		// instead of claiming native token streaming.
		engineNote = "llama.cpp engine"
	}
	fmt.Fprintf(out, "LightLlama running %s (%s). Type /bye to exit, /? for help.\n", opts.model.Name, engineNote)
	scanner := bufio.NewScanner(in)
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
		line := strings.TrimSpace(scanner.Text())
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
		if err := s.turn(); err != nil {
			// Interactive: report and keep chatting (history already
			// rolled back / partial kept by turn).
			fmt.Fprintln(errOut, "Error:", err)
		}
	}
}

// command handles one /-command; done=true exits the REPL.
func (s *chatSession) command(line string) (bool, error) {
	fields := strings.Fields(line)
	switch fields[0] {
	case "/bye", "/exit", "exit", "quit":
		return true, nil
	case "/?", "/help":
		fmt.Fprint(s.out, chatHelp)
	case "/clear":
		var kept []ChatMessage
		for _, msg := range s.history {
			if msg.Role == "system" {
				kept = append(kept, msg)
			}
		}
		s.history = kept
		fmt.Fprintln(s.out, "Cleared session context.")
	case "/set":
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
			return false, fmt.Errorf("unknown /set command (want: /set system <text>)")
		}
	case "/show":
		if len(fields) == 2 && fields[1] == "info" {
			plan := s.plan()
			fmt.Fprintf(s.out, "model=%s kind=%s size=%.3fGB runnable_llama=%v engine=%s context=%d kv=%s history=%d\n",
				s.opts.model.Name, s.opts.model.Kind, s.opts.model.SizeGB, s.opts.model.Runnable, s.deps.mode, plan.ContextTokens, plan.KVType, len(s.history))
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
	default:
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
