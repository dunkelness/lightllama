package main

// `lightllama index <model>` — CLI over the persistent model index
// (modelindex.go). The index maps every tensor / expert slice of a
// model to its exact byte range inside its shard file, with a tensor
// class (embed, attention, expert_routed, ...) and a heat class:
// critical (needed before/with the first token), hot (deterministic
// trunk, touched every token) and cold (routed experts that stay on
// the CDN until picked, plus MTP/nextn tail). Building it maps shard
// headers only; loading it is a local file read. Either way no weight
// bytes are downloaded.
//
// This file is only the command surface: argument parsing, filtering,
// the fetch-plan coalescing and rendering (human + JSON). All of that
// is pure functions over a *modelIndex so it is testable with a fake
// fixture and no network; runIndexCommand is the thin glue that
// resolves the model exactly like analyze/inspect (resolve), calls
// loadOrBuildModelIndex and stats the index file.
//
// Byte accounting: Entries holds tensor-level entries (File set) plus
// one sub-entry per expert slice of a stacked expert tensor (File
// empty, Expert >= 0), so summing every entry would double-count the
// expert tensors. Summary bytes therefore come from tensor-level
// entries only; entry counts include sub-entries and are labelled as
// such. The fetch plan's useful bytes are a union over ranges, so
// overlaps never double-count there either.

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
)

const indexUsage = `Usage: lightllama index <model|owner/repo:file.gguf|URL> [flags]
Show (building if needed) the persistent model index: every tensor /
expert slice mapped to its byte range in its shard, by tensor class
and heat class (critical|hot|cold). Headers only; no weight bytes
are downloaded.

Flags:
  --refresh            rebuild the index instead of loading the saved one
  --json               JSON output (full index, or the filtered subset)
  --layer N            only entries in layer N
  --expert L:E         only slices of expert E in layer L
  --class CLASS        only entries of heat class critical|hot|cold
  --plan               coalesced fetch ranges for the critical+hot
                       ("useful") part only, with bytes/requests saved
  --coalesce-gap SIZE  merge plan ranges separated by at most SIZE
                       (default 64KiB; implies --plan)
  --help               this help

Examples:
  lightllama index qwen4:35b-a3b
  lightllama index qwen4:35b-a3b --plan
  lightllama index qwen4:35b-a3b --expert 3:17 --json
  lightllama index qwen4:35b-a3b --class cold --refresh`

var indexHeats = []string{indexHeatCritical, indexHeatHot, indexHeatCold}

// defaultIndexCoalesceGap matches prewarm's coalescing default: GGUF
// tensors sit back-to-back with small alignment padding, so 64KiB
// merges a layer's trunk into a handful of Range requests while the
// gap waste stays trivial next to the request count saved.
const defaultIndexCoalesceGap = 64 << 10

type indexOptions struct {
	refresh     bool
	jsonOut     bool
	plan        bool
	layer       int // valid only if hasLayer
	hasLayer    bool
	expertLayer int // valid only if hasExpert
	expert      int // valid only if hasExpert
	hasExpert   bool
	heat        string // --class value: critical|hot|cold, "" = all
	coalesceGap int64
}

func (o indexOptions) hasFilter() bool {
	return o.hasLayer || o.hasExpert || o.heat != ""
}

func indexUsageLine() string {
	return "lightllama index <model> [--refresh] [--json] [--layer N] [--expert L:E] [--class critical|hot|cold] [--plan] [--coalesce-gap SIZE]"
}

// parseIndexArgs parses `index <model> [flags]`; flags may come before
// or after the model and take `--flag value` or `--flag=value`.
// Unknown flags, missing values and extra positionals are errors,
// never silently ignored.
func parseIndexArgs(args []string) (string, indexOptions, error) {
	opts := indexOptions{coalesceGap: defaultIndexCoalesceGap}
	var model string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if !strings.HasPrefix(a, "--") {
			if model != "" {
				return "", opts, fmt.Errorf("index: unexpected extra argument %q (usage: %s)", a, indexUsageLine())
			}
			model = a
			continue
		}
		flag, inline, hasInline := a, "", false
		if name, val, ok := strings.Cut(a, "="); ok {
			flag, inline, hasInline = name, val, true
		}
		next := func() (string, error) {
			if hasInline {
				if inline == "" {
					return "", fmt.Errorf("index: %s needs a value (usage: %s)", flag, indexUsageLine())
				}
				return inline, nil
			}
			if i+1 >= len(args) {
				return "", fmt.Errorf("index: %s needs a value (usage: %s)", flag, indexUsageLine())
			}
			i++
			return args[i], nil
		}
		noValue := func() error {
			if hasInline {
				return fmt.Errorf("index: %s takes no value (usage: %s)", flag, indexUsageLine())
			}
			return nil
		}
		switch flag {
		case "--refresh":
			if err := noValue(); err != nil {
				return "", opts, err
			}
			opts.refresh = true
		case "--json":
			if err := noValue(); err != nil {
				return "", opts, err
			}
			opts.jsonOut = true
		case "--plan":
			if err := noValue(); err != nil {
				return "", opts, err
			}
			opts.plan = true
		case "--layer":
			v, err := next()
			if err != nil {
				return "", opts, err
			}
			n, err := strconv.Atoi(v)
			if err != nil || n < 0 {
				return "", opts, fmt.Errorf("index: --layer %q, want a layer number >= 0", v)
			}
			opts.layer, opts.hasLayer = n, true
		case "--expert":
			v, err := next()
			if err != nil {
				return "", opts, err
			}
			l, e, ok := strings.Cut(v, ":")
			ln, lerr := strconv.Atoi(l)
			en, eerr := strconv.Atoi(e)
			if !ok || lerr != nil || eerr != nil || ln < 0 || en < 0 {
				return "", opts, fmt.Errorf("index: --expert %q, want L:E with layer and expert >= 0 (e.g. --expert 3:17)", v)
			}
			opts.expertLayer, opts.expert, opts.hasExpert = ln, en, true
		case "--class":
			v, err := next()
			if err != nil {
				return "", opts, err
			}
			v = strings.ToLower(v)
			if v != indexHeatCritical && v != indexHeatHot && v != indexHeatCold {
				return "", opts, fmt.Errorf("index: --class %q, want critical|hot|cold", v)
			}
			opts.heat = v
		case "--coalesce-gap":
			v, err := next()
			if err != nil {
				return "", opts, err
			}
			n, err := parseByteSize(v)
			if err != nil {
				return "", opts, fmt.Errorf("index: --coalesce-gap %q, want a size like 0, 4096, 64KiB or 1MiB", v)
			}
			opts.coalesceGap = n
			opts.plan = true // a gap only means anything for a plan
		default:
			return "", opts, fmt.Errorf("index: unknown flag %q (usage: %s)", flag, indexUsageLine())
		}
	}
	if model == "" {
		return "", opts, fmt.Errorf("usage: %s", indexUsageLine())
	}
	if opts.hasLayer && opts.hasExpert && opts.layer != opts.expertLayer {
		return "", opts, fmt.Errorf("index: --layer %d conflicts with --expert %d:%d", opts.layer, opts.expertLayer, opts.expert)
	}
	if opts.plan && opts.heat == indexHeatCold {
		return "", opts, fmt.Errorf("index: --plan covers the critical+hot useful part only; drop --class cold (or use --class critical|hot to narrow the plan)")
	}
	return model, opts, nil
}

// runIndexCommand implements `lightllama index ...`. Model resolution
// is resolve(), exactly like analyze/inspect: registry name, built-in
// alias or any generic GGUF spec.
func runIndexCommand(args []string, out io.Writer) error {
	if len(args) > 0 && (args[0] == "--help" || args[0] == "-h" || args[0] == "help") {
		fmt.Fprintln(out, indexUsage)
		return nil
	}
	name, opts, err := parseIndexArgs(args)
	if err != nil {
		return err
	}
	m, err := resolve(name)
	if err != nil {
		return err
	}
	idx, built, err := loadOrBuildModelIndex(m, opts.refresh)
	if err != nil {
		return fmt.Errorf("index %s: %w", name, err)
	}
	if idx == nil {
		return fmt.Errorf("index %s: no index returned", name)
	}
	meta := indexMeta{Model: m.Name, Spec: canonicalSpec(m), Path: modelIndexPath(m), Built: built}
	if st, err := os.Stat(meta.Path); err == nil {
		meta.Bytes = st.Size()
	}
	rep := buildIndexReport(idx, meta, opts)
	if opts.jsonOut {
		b, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			return err
		}
		fmt.Fprintln(out, string(b))
		return nil
	}
	renderIndexHuman(out, rep, opts)
	return nil
}

// --- report (shared by human and JSON rendering) ----------------------------

type indexMeta struct {
	Model string
	Spec  string
	Path  string
	Bytes int64 // index file size on disk; 0 = unknown/not statted
	Built bool  // true = (re)built now, false = loaded from disk
}

// indexGroupStat aggregates one heat or tensor class. Bytes counts
// tensor-level entries only (expert sub-entries would double-count
// their stacked tensor); Entries counts every entry, sub-entries
// included, and Tensors the tensor-level ones.
type indexGroupStat struct {
	Name    string `json:"name"`
	Entries int    `json:"entries"`
	Tensors int    `json:"tensors"`
	Bytes   int64  `json:"bytes"`
}

type indexLayerStat struct {
	Layer       int   `json:"layer"`
	Entries     int   `json:"entries"`
	Tensors     int   `json:"tensors"`
	Bytes       int64 `json:"bytes"`        // tensor-level only
	UsefulBytes int64 `json:"useful_bytes"` // critical+hot part of Bytes
}

type indexShardReport struct {
	Shard         int    `json:"shard"`
	File          string `json:"file"`
	ContentLength int64  `json:"content_length,omitempty"` // 0 = CDN did not say
	HeaderBytes   int64  `json:"header_bytes"`
	DataStart     int64  `json:"data_start"`
	Tensors       int    `json:"tensors"`
	Entries       int    `json:"entries"` // tensor + expert sub-entries in this shard
}

type indexEntryReport struct {
	Name           string   `json:"name"`
	Shard          int      `json:"shard"`
	File           string   `json:"file,omitempty"`
	Start          int64    `json:"start"`  // absolute in the shard file
	Length         int64    `json:"length"` // 0 = unknown ggml type, never fetch
	Layer          int      `json:"layer"`  // -1 = not in a layer
	Expert         int      `json:"expert"` // -1 = whole tensor / not an expert slice
	Class          string   `json:"class"`
	Heat           string   `json:"heat"`
	Part           string   `json:"part,omitempty"`
	Type           uint32   `json:"type"`
	Dims           []uint64 `json:"dims,omitempty"`
	RowAddressable bool     `json:"row_addressable,omitempty"`
}

type indexSummary struct {
	Shards         int              `json:"shards"`
	Tensors        int              `json:"tensors"`        // tensor-level entries
	Entries        int              `json:"entries"`        // tensors + expert sub-entries
	ExpertEntries  int              `json:"expert_entries"` // expert sub-entries alone
	HeaderBytes    int64            `json:"header_bytes"`
	TotalBytes     int64            `json:"total_bytes,omitempty"` // all shards whole; only if every shard size is known
	TensorBytes    int64            `json:"tensor_bytes"`          // sum of tensor-level lengths
	UnknownLengths int              `json:"unknown_length_tensors,omitempty"`
	ByHeat         []indexGroupStat `json:"by_heat"`
	ByClass        []indexGroupStat `json:"by_class"`
	TopLayers      []indexLayerStat `json:"top_layers"`
}

type indexFilterReport struct {
	Layer   *int   `json:"layer,omitempty"`
	Expert  string `json:"expert,omitempty"` // "L:E"
	Class   string `json:"class,omitempty"`  // heat class, as --class spelled it
	Entries int    `json:"entries"`
	Bytes   int64  `json:"bytes"` // union of the filtered ranges (no double count)
}

// indexFetchRange is one coalesced Range request: [Start, End) inside
// one shard file, covering Entries useful slices.
type indexFetchRange struct {
	Shard       int      `json:"shard"`
	File        string   `json:"file,omitempty"`
	Start       int64    `json:"start"`
	End         int64    `json:"end"` // exclusive
	SpanBytes   int64    `json:"span_bytes"`
	UsefulBytes int64    `json:"useful_bytes"`
	WasteBytes  int64    `json:"waste_bytes"` // gap bytes fetched to save requests
	Entries     int      `json:"entries"`
	Heats       []string `json:"heats"`
	Classes     []string `json:"classes"`
}

type indexFetchPlan struct {
	Heats            []string `json:"heats"` // included heats (critical+hot, narrowed by --class)
	CoalesceGapBytes int64    `json:"coalesce_gap_bytes"`
	UsefulEntries    int      `json:"useful_entries"`
	UsefulBytes      int64    `json:"useful_bytes"`
	FetchBytes       int64    `json:"fetch_bytes"` // sum of range spans
	WasteBytes       int64    `json:"waste_bytes"`
	RequestsBefore   int      `json:"requests_before"` // one Range per entry
	RequestsAfter    int      `json:"requests_after"`  // one Range per coalesced range
	RequestsSaved    int      `json:"requests_saved"`
	FullShardBytes   int64    `json:"full_shard_bytes,omitempty"` // downloading every shard whole; 0 = a shard size is unknown
	BytesSavedVsFull int64    `json:"bytes_saved_vs_full_shards,omitempty"`
	// Row-addressable tables (embed/PLE/LM head) are NOT planned
	// whole: only the rows a token touches are fetched, on demand.
	// Their full size is reported here, excluded from FetchBytes.
	RowAddressedEntries int               `json:"row_addressed_entries,omitempty"`
	RowAddressedBytes   int64             `json:"row_addressed_bytes,omitempty"`
	Ranges              []indexFetchRange `json:"ranges"`
}

type indexReport struct {
	Model        string             `json:"model"`
	Spec         string             `json:"spec,omitempty"`
	Architecture string             `json:"architecture,omitempty"`
	IndexPath    string             `json:"index_path"`
	IndexBytes   int64              `json:"index_bytes,omitempty"`
	IndexVersion int                `json:"index_version"`
	BuiltUnix    int64              `json:"built_unix,omitempty"`
	Source       string             `json:"source"` // built|loaded
	Summary      indexSummary       `json:"summary"`
	Shards       []indexShardReport `json:"shards"`
	Filter       *indexFilterReport `json:"filter,omitempty"`
	Entries      []indexEntryReport `json:"entries"` // all, or the filtered subset
	Plan         *indexFetchPlan    `json:"plan,omitempty"`
}

// isTensorEntry reports whether e is a tensor-level entry (as opposed
// to an expert sub-entry): the core sets File/URL on tensor entries
// only, which is also how tensorEntry() tells them apart.
func isTensorEntry(e indexEntry) bool { return e.File != "" }

// filterIndexEntries applies the --layer/--expert/--class(heat)
// filters (AND). Order is preserved from the index. --expert matches
// the core's entriesByExpert set: that expert's routed slices.
func filterIndexEntries(entries []indexEntry, opts indexOptions) []indexEntry {
	out := make([]indexEntry, 0, len(entries))
	for _, e := range entries {
		if opts.hasLayer && e.Layer != opts.layer {
			continue
		}
		if opts.hasExpert && (e.Layer != opts.expertLayer || e.Expert != opts.expert || e.Class != tensorClassExpertRoute) {
			continue
		}
		if opts.heat != "" && e.Heat != opts.heat {
			continue
		}
		out = append(out, e)
	}
	return out
}

// unionEntryBytes is the total bytes covered by entries, overlaps
// (whole expert tensor + its slices) counted once.
func unionEntryBytes(entries []indexEntry) int64 {
	type span struct {
		shard      int
		start, end int64
	}
	var spans []span
	for _, e := range entries {
		if e.Length > 0 {
			spans = append(spans, span{e.Shard, e.Start, e.Start + e.Length})
		}
	}
	sort.Slice(spans, func(i, j int) bool {
		if spans[i].shard != spans[j].shard {
			return spans[i].shard < spans[j].shard
		}
		return spans[i].start < spans[j].start
	})
	var total int64
	var cur span
	open := false
	for _, s := range spans {
		if !open || s.shard != cur.shard || s.start > cur.end {
			if open {
				total += cur.end - cur.start
			}
			cur, open = s, true
			continue
		}
		if s.end > cur.end {
			cur.end = s.end
		}
	}
	if open {
		total += cur.end - cur.start
	}
	return total
}

func summarizeIndex(idx *modelIndex) indexSummary {
	sum := indexSummary{
		Shards:      len(idx.Shards),
		Entries:     len(idx.Entries),
		HeaderBytes: idx.HeaderBytes,
		ByHeat:      []indexGroupStat{},
		ByClass:     []indexGroupStat{},
		TopLayers:   []indexLayerStat{},
	}
	totalKnown := len(idx.Shards) > 0
	for _, s := range idx.Shards {
		if s.ContentLength <= 0 {
			totalKnown = false
		}
		sum.TotalBytes += s.ContentLength
	}
	if !totalKnown {
		sum.TotalBytes = 0 // a shard size is unknown; don't print a partial sum as the total
	}
	byHeat := map[string]*indexGroupStat{}
	byClass := map[string]*indexGroupStat{}
	byLayer := map[int]*indexLayerStat{}
	group := func(m map[string]*indexGroupStat, name string) *indexGroupStat {
		g := m[name]
		if g == nil {
			g = &indexGroupStat{Name: name}
			m[name] = g
		}
		return g
	}
	for _, e := range idx.Entries {
		heat := group(byHeat, e.Heat)
		class := group(byClass, e.Class)
		heat.Entries++
		class.Entries++
		var layer *indexLayerStat
		if e.Layer >= 0 {
			layer = byLayer[e.Layer]
			if layer == nil {
				layer = &indexLayerStat{Layer: e.Layer}
				byLayer[e.Layer] = layer
			}
			layer.Entries++
		}
		if !isTensorEntry(e) {
			sum.ExpertEntries++
			continue // bytes live on the tensor-level entry; slices would double-count
		}
		sum.Tensors++
		sum.TensorBytes += e.Length
		if e.Length <= 0 {
			sum.UnknownLengths++
		}
		heat.Tensors++
		heat.Bytes += e.Length
		class.Tensors++
		class.Bytes += e.Length
		if layer != nil {
			layer.Tensors++
			layer.Bytes += e.Length
			if e.Heat == indexHeatCritical || e.Heat == indexHeatHot {
				layer.UsefulBytes += e.Length
			}
		}
	}
	// Heats hottest-first, always all three (stable table shape), then
	// any unexpected heat the core may add, sorted.
	seen := map[string]bool{}
	for _, h := range indexHeats {
		seen[h] = true
		if g := byHeat[h]; g != nil {
			sum.ByHeat = append(sum.ByHeat, *g)
		} else {
			sum.ByHeat = append(sum.ByHeat, indexGroupStat{Name: h})
		}
	}
	var extraHeats []string
	for h := range byHeat {
		if !seen[h] {
			extraHeats = append(extraHeats, h)
		}
	}
	sort.Strings(extraHeats)
	for _, h := range extraHeats {
		sum.ByHeat = append(sum.ByHeat, *byHeat[h])
	}
	// Tensor classes by bytes descending, name as tiebreak.
	for _, g := range byClass {
		sum.ByClass = append(sum.ByClass, *g)
	}
	sort.Slice(sum.ByClass, func(i, j int) bool {
		if sum.ByClass[i].Bytes != sum.ByClass[j].Bytes {
			return sum.ByClass[i].Bytes > sum.ByClass[j].Bytes
		}
		return sum.ByClass[i].Name < sum.ByClass[j].Name
	})
	layers := make([]indexLayerStat, 0, len(byLayer))
	for _, ls := range byLayer {
		layers = append(layers, *ls)
	}
	sort.Slice(layers, func(i, j int) bool {
		if layers[i].Bytes != layers[j].Bytes {
			return layers[i].Bytes > layers[j].Bytes
		}
		return layers[i].Layer < layers[j].Layer
	})
	if len(layers) > 5 {
		layers = layers[:5]
	}
	sum.TopLayers = layers
	return sum
}

// planIndexFetch coalesces the useful (critical+hot) entries — after
// the layer/expert/class filters, where --class may only narrow to
// critical or hot — into per-shard Range requests, merging entries
// separated by at most gap bytes. UsefulBytes is the union of entry
// ranges (overlaps never double-counted); WasteBytes is the gap bytes
// a merged range fetches anyway, the price of the requests saved.
// Entries of unknown length (Length 0) are never planned: the core
// marks them never-fetch.
func planIndexFetch(idx *modelIndex, opts indexOptions) *indexFetchPlan {
	heats := []string{indexHeatCritical, indexHeatHot}
	if opts.heat != "" {
		heats = []string{opts.heat}
	}
	plan := &indexFetchPlan{
		Heats:            heats,
		CoalesceGapBytes: opts.coalesceGap,
		Ranges:           []indexFetchRange{},
	}
	fullKnown := len(idx.Shards) > 0
	for _, s := range idx.Shards {
		if s.ContentLength <= 0 {
			fullKnown = false
		}
		plan.FullShardBytes += s.ContentLength
	}
	if !fullKnown {
		plan.FullShardBytes = 0
	}
	var useful []indexEntry
	for _, e := range filterIndexEntries(idx.Entries, opts) {
		if e.Length <= 0 {
			continue
		}
		if e.Heat != indexHeatCritical && e.Heat != indexHeatHot {
			continue // cold stays on the CDN until routed
		}
		if e.RowAddressable {
			// Embed/PLE/head tables: fetch only touched rows.
			plan.RowAddressedEntries++
			plan.RowAddressedBytes += e.Length
			continue
		}
		useful = append(useful, e)
	}
	plan.UsefulEntries = len(useful)
	plan.RequestsBefore = len(useful)

	byShard := map[int][]indexEntry{}
	var shardIDs []int
	for _, e := range useful {
		if _, ok := byShard[e.Shard]; !ok {
			shardIDs = append(shardIDs, e.Shard)
		}
		byShard[e.Shard] = append(byShard[e.Shard], e)
	}
	sort.Ints(shardIDs)
	for _, shard := range shardIDs {
		its := byShard[shard]
		sort.SliceStable(its, func(i, j int) bool {
			if its[i].Start != its[j].Start {
				return its[i].Start < its[j].Start
			}
			return its[i].Length > its[j].Length
		})
		var cur *indexFetchRange
		heatSet := map[string]bool{}
		classSet := map[string]bool{}
		flush := func() {
			if cur == nil {
				return
			}
			cur.SpanBytes = cur.End - cur.Start
			cur.WasteBytes = cur.SpanBytes - cur.UsefulBytes
			if cur.WasteBytes < 0 {
				cur.WasteBytes = 0
			}
			for _, h := range indexHeats {
				if heatSet[h] {
					cur.Heats = append(cur.Heats, h)
				}
			}
			for c := range classSet {
				cur.Classes = append(cur.Classes, c)
			}
			sort.Strings(cur.Classes)
			plan.Ranges = append(plan.Ranges, *cur)
			cur = nil
			heatSet = map[string]bool{}
			classSet = map[string]bool{}
		}
		for _, e := range its {
			end := e.Start + e.Length
			if cur != nil && e.Start-cur.End > opts.coalesceGap {
				flush()
			}
			if cur == nil {
				file, _ := idx.entryFileURL(e)
				// End starts at Start so the union accounting below
				// credits this first entry's bytes like any other.
				cur = &indexFetchRange{Shard: shard, File: file, Start: e.Start, End: e.Start, Heats: []string{}, Classes: []string{}}
			}
			// Union accounting: only the part past the current end
			// adds useful bytes, so overlapping entries count once.
			if end > cur.End {
				from := e.Start
				if from < cur.End {
					from = cur.End
				}
				cur.UsefulBytes += end - from
				cur.End = end
			}
			cur.Entries++
			heatSet[e.Heat] = true
			classSet[e.Class] = true
		}
		flush()
	}
	for _, r := range plan.Ranges {
		plan.UsefulBytes += r.UsefulBytes
		plan.FetchBytes += r.SpanBytes
		plan.WasteBytes += r.WasteBytes
	}
	plan.RequestsAfter = len(plan.Ranges)
	plan.RequestsSaved = plan.RequestsBefore - plan.RequestsAfter
	if plan.FullShardBytes > 0 {
		plan.BytesSavedVsFull = plan.FullShardBytes - plan.FetchBytes
	}
	return plan
}

func buildIndexReport(idx *modelIndex, meta indexMeta, opts indexOptions) indexReport {
	source := "loaded"
	if meta.Built {
		source = "built"
	}
	rep := indexReport{
		Model:        meta.Model,
		Spec:         meta.Spec,
		Architecture: idx.Architecture,
		IndexPath:    meta.Path,
		IndexBytes:   meta.Bytes,
		IndexVersion: idx.Version,
		BuiltUnix:    idx.BuiltUnix,
		Source:       source,
		Summary:      summarizeIndex(idx),
		Shards:       []indexShardReport{},
		Entries:      []indexEntryReport{},
	}
	perShard := make([]int, len(idx.Shards))
	for _, e := range idx.Entries {
		if e.Shard >= 0 && e.Shard < len(perShard) {
			perShard[e.Shard]++
		}
	}
	for i, s := range idx.Shards {
		rep.Shards = append(rep.Shards, indexShardReport{
			Shard: i, File: s.File, ContentLength: s.ContentLength,
			HeaderBytes: s.HeaderBytes, DataStart: s.DataStart,
			Tensors: s.TensorCount, Entries: perShard[i],
		})
	}
	filtered := filterIndexEntries(idx.Entries, opts)
	if opts.hasFilter() {
		fr := &indexFilterReport{Class: opts.heat, Entries: len(filtered), Bytes: unionEntryBytes(filtered)}
		if opts.hasLayer {
			layer := opts.layer
			fr.Layer = &layer
		}
		if opts.hasExpert {
			fr.Expert = fmt.Sprintf("%d:%d", opts.expertLayer, opts.expert)
		}
		rep.Filter = fr
	}
	for _, e := range filtered {
		file, _ := idx.entryFileURL(e)
		rep.Entries = append(rep.Entries, indexEntryReport{
			Name: e.Name, Shard: e.Shard, File: file, Start: e.Start, Length: e.Length,
			Layer: e.Layer, Expert: e.Expert, Class: e.Class, Heat: e.Heat,
			Part: e.Part, Type: e.Type, Dims: e.Dims, RowAddressable: e.RowAddressable,
		})
	}
	if opts.plan {
		rep.Plan = planIndexFetch(idx, opts)
	}
	return rep
}

// --- human rendering ---------------------------------------------------------

const (
	indexHumanEntryCap = 50
	indexHumanRangeCap = 100
)

// formatSignedBytes is formatBytes for values that can go negative
// (bytes saved vs full shards, if gap waste ever outweighs the saving).
func formatSignedBytes(n int64) string {
	if n < 0 {
		return "-" + formatBytes(-n)
	}
	return formatBytes(n)
}

func renderIndexHuman(out io.Writer, rep indexReport, opts indexOptions) {
	s := rep.Summary
	total := "unknown"
	if s.TotalBytes > 0 {
		total = formatBytes(s.TotalBytes)
	}
	fmt.Fprintf(out, "model=%s architecture=%s shards=%d tensors=%d entries=%d (expert slices=%d) header_bytes=%d (%s) total=%s tensor_bytes=%s\n",
		rep.Model, rep.Architecture, s.Shards, s.Tensors, s.Entries, s.ExpertEntries,
		s.HeaderBytes, formatBytes(s.HeaderBytes), total, formatBytes(s.TensorBytes))
	if rep.IndexBytes > 0 {
		fmt.Fprintf(out, "index=%s size=%d (%s) version=%d source=%s\n", rep.IndexPath, rep.IndexBytes, formatBytes(rep.IndexBytes), rep.IndexVersion, rep.Source)
	} else {
		fmt.Fprintf(out, "index=%s version=%d source=%s\n", rep.IndexPath, rep.IndexVersion, rep.Source)
	}
	for _, sh := range rep.Shards {
		size := "unknown"
		if sh.ContentLength > 0 {
			size = formatBytes(sh.ContentLength)
		}
		fmt.Fprintf(out, "shard %d file=%s size=%s header_bytes=%d data_start=%d tensors=%d entries=%d\n",
			sh.Shard, sh.File, size, sh.HeaderBytes, sh.DataStart, sh.Tensors, sh.Entries)
	}
	// Bytes are tensor-level only in both tables: expert slices are
	// sub-ranges of their stacked tensor and would double-count.
	fmt.Fprintln(out, "by heat class (bytes = tensor-level, slices not double-counted):")
	for _, g := range s.ByHeat {
		pct := 0.0
		if s.TensorBytes > 0 {
			pct = 100 * float64(g.Bytes) / float64(s.TensorBytes)
		}
		fmt.Fprintf(out, "  %-8s entries=%-6d tensors=%-6d bytes=%-12s %5.1f%%\n", g.Name, g.Entries, g.Tensors, formatBytes(g.Bytes), pct)
	}
	fmt.Fprintln(out, "by tensor class:")
	for _, g := range s.ByClass {
		fmt.Fprintf(out, "  %-18s entries=%-6d tensors=%-6d bytes=%s\n", g.Name, g.Entries, g.Tensors, formatBytes(g.Bytes))
	}
	if len(s.TopLayers) > 0 {
		fmt.Fprintln(out, "top layers by bytes:")
		for _, ls := range s.TopLayers {
			fmt.Fprintf(out, "  layer %-4d entries=%-6d tensors=%-6d bytes=%-12s useful(critical+hot)=%s\n",
				ls.Layer, ls.Entries, ls.Tensors, formatBytes(ls.Bytes), formatBytes(ls.UsefulBytes))
		}
	}
	if s.UnknownLengths > 0 {
		fmt.Fprintf(out, "warning: %d tensors have unknown length (unknown ggml type) and are excluded from byte totals and plans\n", s.UnknownLengths)
	}
	if rep.Filter != nil {
		var parts []string
		if rep.Filter.Layer != nil {
			parts = append(parts, fmt.Sprintf("layer=%d", *rep.Filter.Layer))
		}
		if rep.Filter.Expert != "" {
			parts = append(parts, "expert="+rep.Filter.Expert)
		}
		if rep.Filter.Class != "" {
			parts = append(parts, "class="+rep.Filter.Class)
		}
		fmt.Fprintf(out, "filter %s entries=%d bytes=%s\n", strings.Join(parts, " "), rep.Filter.Entries, formatBytes(rep.Filter.Bytes))
		for i, e := range rep.Entries {
			if i >= indexHumanEntryCap {
				fmt.Fprintf(out, "  … and %d more entries (use --json for all)\n", len(rep.Entries)-indexHumanEntryCap)
				break
			}
			fmt.Fprintf(out, "  %s shard=%d start=%d length=%d (%s) layer=%d expert=%d class=%s heat=%s\n",
				e.Name, e.Shard, e.Start, e.Length, formatBytes(e.Length), e.Layer, e.Expert, e.Class, e.Heat)
		}
	}
	if rep.Plan != nil {
		p := rep.Plan
		fmt.Fprintf(out, "plan heats=%s coalesce_gap=%s useful_entries=%d useful=%s fetch=%s waste=%s\n",
			strings.Join(p.Heats, "+"), formatBytes(p.CoalesceGapBytes), p.UsefulEntries,
			formatBytes(p.UsefulBytes), formatBytes(p.FetchBytes), formatBytes(p.WasteBytes))
		if p.RowAddressedEntries > 0 {
			fmt.Fprintf(out, "plan row_addressed entries=%d table_bytes=%s (excluded: only touched rows fetched on demand)\n",
				p.RowAddressedEntries, formatBytes(p.RowAddressedBytes))
		}
		if p.FullShardBytes > 0 {
			fmt.Fprintf(out, "plan requests %d -> %d (saved %d) bytes_saved_vs_full_shards=%s (full=%s)\n",
				p.RequestsBefore, p.RequestsAfter, p.RequestsSaved,
				formatSignedBytes(p.BytesSavedVsFull), formatBytes(p.FullShardBytes))
		} else {
			fmt.Fprintf(out, "plan requests %d -> %d (saved %d) bytes_saved_vs_full_shards=unknown (a shard size was not probed)\n",
				p.RequestsBefore, p.RequestsAfter, p.RequestsSaved)
		}
		for i, r := range p.Ranges {
			if i >= indexHumanRangeCap {
				fmt.Fprintf(out, "  … and %d more ranges (use --json for all)\n", len(p.Ranges)-indexHumanRangeCap)
				break
			}
			fmt.Fprintf(out, "  range shard=%d file=%s [%d,%d) span=%s useful=%s waste=%s entries=%d heats=%s classes=%s\n",
				r.Shard, r.File, r.Start, r.End, formatBytes(r.SpanBytes), formatBytes(r.UsefulBytes),
				formatBytes(r.WasteBytes), r.Entries, strings.Join(r.Heats, "+"), strings.Join(r.Classes, ","))
		}
	}
	if !opts.plan && !opts.hasFilter() {
		fmt.Fprintf(out, "next: lightllama index %s --plan\n", rep.Model)
	}
}
