package main

// Shared "current activity" telemetry: ONE in-process record of what
// this process is doing right now, read by both the live status
// line (run/agent, progress_ux.go) and the telemetry snapshot
// `lightllama top` publishes (top.go), so the two can never tell
// different stories.
//
// Two halves, because they run at different times:
//   - current: the agent tool in flight (leyendo / escribiendo /
//     buscando / listando a file+path, ejecutando a shell command
//     with its exact text safely truncated, tool, cwd, elapsed,
//     child PID and, once finished, exit code). A finished record
//     stays visible (state done/failed/denied, elapsed frozen)
//     until the next tool replaces it, so exit/PID remain readable
//     in `top` after the command ends.
//   - chunk/experts: the weight chunk being fetched/read right now
//     (tensor, expert, offset, bytes, source, demand vs prefetch,
//     how many chunks are in flight, elapsed) plus the last routed
//     expert ids. When nothing is in flight the last completed
//     chunk stays, labelled with its real source (cdn/local/ssd).
//
// Safety: command/path/cwd/detail are control-escaped (a newline or
// ESC in a command can never inject terminal escapes into `top` or
// the status line) and truncated on a rune boundary with an
// explicit marker + original length. The command text itself is
// otherwise exact — it is the operator's own command, shown to the
// operator, in a 0600 snapshot; prompt/generated text is still
// never recorded anywhere here.

import (
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"
)

const (
	activityCommandMaxRunes = 240
	activityPathMaxRunes    = 512
	activityDetailMaxRunes  = 160
	activityChunkMaxRunes   = 160
)

// telemetryCurrentActivity is the JSON form (activity.current).
type telemetryCurrentActivity struct {
	Kind             string  `json:"kind"` // leyendo|escribiendo|buscando|listando|ejecutando|esperando
	Tool             string  `json:"tool,omitempty"`
	Path             string  `json:"path,omitempty"`
	Command          string  `json:"command,omitempty"` // exact, control-escaped, safely truncated
	CommandTruncated bool    `json:"command_truncated,omitempty"`
	CommandRunes     int     `json:"command_runes,omitempty"` // original length in runes
	CWD              string  `json:"cwd,omitempty"`
	Detail           string  `json:"detail,omitempty"` // e.g. search query
	State            string  `json:"state"`            // waiting|running|done|failed|denied
	ChildPID         int     `json:"child_pid,omitempty"`
	ExitCode         *int    `json:"exit_code,omitempty"`
	ElapsedS         float64 `json:"elapsed_s"`
}

// telemetryChunkActivity is the JSON form (activity.chunk): the
// chunk in flight now, or the last one completed (state says which).
type telemetryChunkActivity struct {
	Label    string  `json:"label"` // tensor[:expertN]:offset:bytes, cache-key tail
	Tensor   string  `json:"tensor,omitempty"`
	Expert   *int    `json:"expert,omitempty"`
	Offset   int64   `json:"offset,omitempty"`
	Bytes    int64   `json:"bytes,omitempty"`
	Source   string  `json:"source"` // fetch|cdn|local|ssd|ssd-write
	Mode     string  `json:"mode"`   // demand|prefetch
	State    string  `json:"state"`  // running|done|failed
	InFlight int     `json:"inflight"`
	ElapsedS float64 `json:"elapsed_s"`
}

type activityRecord struct {
	id               uint64
	kind, tool, path string
	command          string
	commandTruncated bool
	commandRunes     int
	cwd, detail      string
	state            string
	childPID         int
	exitCode         *int
	started          time.Time
	finished         time.Time
}

type chunkRecord struct {
	id       uint64
	label    string
	tensor   string
	expert   int // -1 = not an expert slice
	offset   int64
	bytes    int64
	source   string
	prefetch bool
	state    string
	started  time.Time
	finished time.Time
}

var sharedActivity = struct {
	mu          sync.Mutex
	nextID      uint64
	current     *activityRecord
	chunks      map[uint64]*chunkRecord
	lastChunk   *chunkRecord
	expertLayer int
	experts     []int
}{chunks: map[uint64]*chunkRecord{}, expertLayer: -1}

// safeActivityText escapes control/format runes visibly (\n, \x1b,
// \u202e) and truncates to maxRunes runes of the escaped text on a
// rune boundary, appending an explicit marker with the original
// rune count. Returns (text, truncated, originalRunes).
func safeActivityText(s string, maxRunes int) (string, bool, int) {
	orig := utf8.RuneCountInString(s)
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		switch {
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case r == utf8.RuneError:
			b.WriteRune('�')
		case unicode.IsControl(r) || unicode.Is(unicode.Cf, r):
			if r < 0x100 {
				fmt.Fprintf(&b, `\x%02x`, r)
			} else {
				fmt.Fprintf(&b, `\u%04x`, r)
			}
		default:
			b.WriteRune(r)
		}
	}
	esc := b.String()
	if maxRunes <= 0 {
		return esc, false, orig
	}
	if r := []rune(esc); len(r) > maxRunes {
		return string(r[:maxRunes]) + fmt.Sprintf("…[truncado: %d runas]", orig), true, orig
	}
	return esc, false, orig
}

func safeActivityField(s string, maxRunes int) string {
	out, _, _ := safeActivityText(s, maxRunes)
	return out
}

// beginCurrentActivity installs rec as the current tool activity
// (state running unless rec.state presets e.g. "waiting") and
// returns its id. A newer begin replaces the older record; updates
// and finishes carrying a stale id are ignored, so a slow finisher
// can never erase a newer activity.
func beginCurrentActivity(rec activityRecord) uint64 {
	cmd, truncated, runes := safeActivityText(rec.command, activityCommandMaxRunes)
	sharedActivity.mu.Lock()
	defer sharedActivity.mu.Unlock()
	sharedActivity.nextID++
	rec.id = sharedActivity.nextID
	rec.command, rec.commandTruncated, rec.commandRunes = cmd, truncated, runes
	rec.path = safeActivityField(rec.path, activityPathMaxRunes)
	rec.cwd = safeActivityField(rec.cwd, activityPathMaxRunes)
	rec.detail = safeActivityField(rec.detail, activityDetailMaxRunes)
	if rec.state == "" {
		rec.state = "running"
	}
	if rec.started.IsZero() {
		rec.started = time.Now()
	}
	cp := rec
	sharedActivity.current = &cp
	return rec.id
}

// updateCurrentActivity mutates the record with id (path being
// scanned, child PID, exit code, state waiting->running, ...).
func updateCurrentActivity(id uint64, mutate func(*activityRecord)) {
	if id == 0 || mutate == nil {
		return
	}
	sharedActivity.mu.Lock()
	defer sharedActivity.mu.Unlock()
	if cur := sharedActivity.current; cur != nil && cur.id == id {
		mutate(cur)
		cur.path = safeActivityField(cur.path, activityPathMaxRunes)
		cur.detail = safeActivityField(cur.detail, activityDetailMaxRunes)
	}
}

// finishCurrentActivity freezes elapsed and sets the final state.
// The record stays visible until the next tool begins.
func finishCurrentActivity(id uint64, state string) {
	sharedActivity.mu.Lock()
	defer sharedActivity.mu.Unlock()
	if cur := sharedActivity.current; cur != nil && cur.id == id {
		if state != "" {
			cur.state = state
		}
		if cur.finished.IsZero() {
			cur.finished = time.Now()
		}
	}
}

// ---- chunk / expert activity -------------------------------------------

// parseChunkKey reduces a fetch-cache key
// ("<cacheID>/<file>:<tensor>[:expertN]:<offset>:<bytes>", rows and
// header variants included) to the display label + geometry. The
// cacheID/file prefix (repo, hashed URL) is dropped: tensor, expert
// and range are what identify the chunk being waited on.
func parseChunkKey(key string) (label, tensor string, expert int, offset, bytes int64) {
	expert = -1
	tail := key
	if i := strings.Index(key, ":"); i >= 0 {
		tail = key[i+1:]
	}
	// Never carry a query string (signed URL) into telemetry.
	if i := strings.Index(tail, "?"); i >= 0 {
		tail = tail[:i]
	}
	label = safeActivityField(tail, activityChunkMaxRunes)
	parts := strings.Split(tail, ":")
	if len(parts) > 0 {
		tensor = safeActivityField(parts[0], activityChunkMaxRunes)
	}
	for _, p := range parts[1:] {
		if strings.HasPrefix(p, "expert") {
			if n, err := strconv.Atoi(strings.TrimPrefix(p, "expert")); err == nil {
				expert = n
			}
		}
	}
	// Last two numeric segments are offset:bytes in every key shape
	// (expert, plain tensor, header; rows carries start:count before
	// byteStart:length, and byteStart:length is the real range).
	var nums []int64
	for _, p := range parts[1:] {
		if n, err := strconv.ParseInt(p, 10, 64); err == nil {
			nums = append(nums, n)
		}
	}
	if len(nums) >= 2 {
		offset, bytes = nums[len(nums)-2], nums[len(nums)-1]
	}
	return label, tensor, expert, offset, bytes
}

// beginChunkActivity registers one chunk IO (fetch leader, SSD read
// or async SSD write). RAM hits deliberately do not register: they
// are instant and would churn the mutex on the hot path; the chunk
// shown is the IO actually being waited on, or the last completed.
func beginChunkActivity(key string, want int64, prefetch bool, source string) uint64 {
	label, tensor, expert, offset, bytes := parseChunkKey(key)
	if want > 0 {
		bytes = want
	}
	sharedActivity.mu.Lock()
	defer sharedActivity.mu.Unlock()
	sharedActivity.nextID++
	rec := &chunkRecord{
		id: sharedActivity.nextID, label: label, tensor: tensor,
		expert: expert, offset: offset, bytes: bytes,
		source: source, prefetch: prefetch, state: "running",
		started: time.Now(),
	}
	sharedActivity.chunks[rec.id] = rec
	return rec.id
}

// finishChunkActivity removes the in-flight record and keeps it as
// the last completed chunk with its real source (cdn/local/ssd/...).
func finishChunkActivity(id uint64, source string, err error) {
	if id == 0 {
		return
	}
	sharedActivity.mu.Lock()
	defer sharedActivity.mu.Unlock()
	rec, ok := sharedActivity.chunks[id]
	if !ok {
		return
	}
	delete(sharedActivity.chunks, id)
	if source != "" {
		rec.source = source
	}
	rec.state = "done"
	if err != nil {
		rec.state = "failed"
	}
	rec.finished = time.Now()
	sharedActivity.lastChunk = rec
}

// setSharedExperts records the router's latest choice (called from
// noteRoutedExperts, the single routing point, so top/status see
// experts even outside a chat turn, e.g. serve/native-run).
func setSharedExperts(layer int, experts []int) {
	if len(experts) == 0 {
		return
	}
	sharedActivity.mu.Lock()
	sharedActivity.expertLayer = layer
	sharedActivity.experts = append(sharedActivity.experts[:0], experts...)
	sharedActivity.mu.Unlock()
}

// clearSharedTurnActivity drops stale per-turn detail (last chunk,
// last experts) at a new turn; in-flight chunks and the last tool
// record (with its exit code) survive.
func clearSharedTurnActivity() {
	sharedActivity.mu.Lock()
	sharedActivity.lastChunk = nil
	sharedActivity.expertLayer = -1
	sharedActivity.experts = nil
	sharedActivity.mu.Unlock()
}

// sharedActivitySnapshot is the one read both consumers use: the
// top publisher embeds it in the JSON snapshot, the status line
// formats it. Elapsed is computed against now; finished records
// report their frozen duration.
func sharedActivitySnapshot(now time.Time) (cur *telemetryCurrentActivity, chunk *telemetryChunkActivity, expertLayer *int, experts []int) {
	sharedActivity.mu.Lock()
	defer sharedActivity.mu.Unlock()
	if c := sharedActivity.current; c != nil {
		end := now
		if !c.finished.IsZero() {
			end = c.finished
		}
		cur = &telemetryCurrentActivity{
			Kind: c.kind, Tool: c.tool, Path: c.path,
			Command: c.command, CommandTruncated: c.commandTruncated,
			CommandRunes: c.commandRunes, CWD: c.cwd, Detail: c.detail,
			State: c.state, ChildPID: c.childPID, ExitCode: c.exitCode,
			ElapsedS: end.Sub(c.started).Seconds(),
		}
		if cur.ElapsedS < 0 {
			cur.ElapsedS = 0
		}
	}
	// Chunk in flight: demand before prefetch, oldest first (the
	// longest-waited chunk is the stall worth naming); the count
	// says how many others are moving in parallel.
	var pick *chunkRecord
	for _, rec := range sharedActivity.chunks {
		if pick == nil ||
			(pick.prefetch && !rec.prefetch) ||
			(pick.prefetch == rec.prefetch && rec.started.Before(pick.started)) {
			pick = rec
		}
	}
	inflight := len(sharedActivity.chunks)
	if pick == nil {
		pick = sharedActivity.lastChunk
	}
	if pick != nil {
		end := now
		if !pick.finished.IsZero() {
			end = pick.finished
		}
		chunk = &telemetryChunkActivity{
			Label: pick.label, Tensor: pick.tensor,
			Offset: pick.offset, Bytes: pick.bytes,
			Source: pick.source, State: pick.state,
			InFlight: inflight, ElapsedS: end.Sub(pick.started).Seconds(),
		}
		if chunk.ElapsedS < 0 {
			chunk.ElapsedS = 0
		}
		if pick.prefetch {
			chunk.Mode = "prefetch"
		} else {
			chunk.Mode = "demand"
		}
		if pick.expert >= 0 {
			e := pick.expert
			chunk.Expert = &e
		}
	}
	if sharedActivity.expertLayer >= 0 && len(sharedActivity.experts) > 0 {
		layer := sharedActivity.expertLayer
		expertLayer = &layer
		experts = append([]int(nil), sharedActivity.experts...)
	}
	return cur, chunk, expertLayer, experts
}

// ---- shared formatting (status line + top detail) -----------------------

// formatCurrentActivity is the compact one-line form, e.g.:
//
//	ejecutando shell pid=1234 elapsed=3s cwd=/home/x/proyecto $ go test ./...
//	leyendo read_file /home/x/proyecto/main.go elapsed=1s cwd=/home/x/proyecto
//	buscando search_files "TODO" en /home/x/proyecto/a.go elapsed=2s cwd=...
func formatCurrentActivity(c *telemetryCurrentActivity) string {
	if c == nil {
		return ""
	}
	var b strings.Builder
	b.WriteString(c.Kind)
	if c.Tool != "" {
		b.WriteByte(' ')
		b.WriteString(c.Tool)
	}
	if c.State != "" && c.State != "running" {
		fmt.Fprintf(&b, " estado=%s", c.State)
	}
	if c.Detail != "" {
		fmt.Fprintf(&b, " %q", c.Detail)
	}
	if c.Path != "" {
		if c.Kind == "buscando" {
			b.WriteString(" en ")
		} else {
			b.WriteByte(' ')
		}
		b.WriteString(c.Path)
	}
	if c.ChildPID > 0 {
		fmt.Fprintf(&b, " pid=%d", c.ChildPID)
	}
	if c.ExitCode != nil {
		fmt.Fprintf(&b, " exit=%d", *c.ExitCode)
	}
	fmt.Fprintf(&b, " elapsed=%s", formatElapsed(time.Duration(c.ElapsedS*float64(time.Second))))
	if c.CWD != "" {
		fmt.Fprintf(&b, " cwd=%s", c.CWD)
	}
	if c.Command != "" {
		fmt.Fprintf(&b, " $ %s", c.Command)
	}
	return b.String()
}

// formatChunkActivity is the compact chunk form, e.g.:
//
//	chunk blk.12.ffn_gate_exps.weight:expert7:… expert=7 8.0 MiB fetch/demand inflight=9 elapsed=4s
func formatChunkActivity(c *telemetryChunkActivity) string {
	if c == nil {
		return ""
	}
	var b strings.Builder
	b.WriteString("chunk ")
	b.WriteString(c.Label)
	if c.Expert != nil {
		fmt.Fprintf(&b, " expert=%d", *c.Expert)
	}
	if c.Bytes > 0 {
		fmt.Fprintf(&b, " %s", formatBytes(c.Bytes))
	}
	fmt.Fprintf(&b, " %s/%s", c.Source, c.Mode)
	if c.State != "" && c.State != "running" {
		fmt.Fprintf(&b, " estado=%s", c.State)
	}
	if c.InFlight > 0 {
		fmt.Fprintf(&b, " inflight=%d", c.InFlight)
	}
	fmt.Fprintf(&b, " elapsed=%s", formatElapsed(time.Duration(c.ElapsedS*float64(time.Second))))
	return b.String()
}

func formatExperts(layer *int, experts []int) string {
	if layer == nil || len(experts) == 0 {
		return ""
	}
	ids := experts
	suffix := ""
	if len(ids) > 8 {
		ids, suffix = ids[:8], "+"
	}
	parts := make([]string, len(ids))
	for i, id := range ids {
		parts[i] = strconv.Itoa(id)
	}
	return fmt.Sprintf("expertos capa %d [%s]%s", *layer+1, strings.Join(parts, ","), suffix)
}
