package main

// Persistence for the deep index's learned state: counts, matrices,
// mixing weights and metrics survive restarts in one compact binary
// file next to the shallow index. Deliberately NOT persisted:
// conversation EMA (session state, describes the current chat) and
// block presence bits (advisory cache state that must be re-earned
// from the chunk cache, never trusted from disk).
//
// Privacy: topic/token/coactivation counts describe what the user
// asks about, indirectly but really. Local only, never uploaded,
// deleting the file deletes them — same rule as the shallow index.
//
// Format: magic "LLDI", version, model fingerprint (sha256 over entry
// identity), shape dims, then length-prefixed sections in fixed
// order, CRC32 over everything before it. Load validates fingerprint,
// dims and every section length against the built index and changes
// nothing on any mismatch: a stale deep file is rebuilt by learning,
// never trusted into wrong shapes.

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// v2 adds the previous-token persistence matrices (and the route
// profile changed shape: no token/coact/rows/blocks by default).
// A v1 file is rejected on load and the seeded counts are kept;
// the next flush overwrites it in v2. Learned counts are a cache,
// never the only copy of anything.
const deepIndexStoreVersion = 2

// deepIndexPathFor is the deep-state file for a model identity:
// sibling of the shallow index, same identity hash.
func deepIndexPathFor(m Model) string {
	return strings.TrimSuffix(modelIndexPath(m), ".json") + ".deep"
}

func deepFingerprint(idx *modelIndex) [32]byte {
	h := sha256.New()
	for _, e := range idx.Entries {
		fmt.Fprintf(h, "%s\x00%d\x00%d\x00%d\x00%d\x00%d\n", e.Name, e.Shard, e.Start, e.Length, e.Layer, e.Expert)
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

type deepStoreWriter struct{ buf bytes.Buffer }

func (w *deepStoreWriter) uvarint(v uint64) {
	var tmp [binary.MaxVarintLen64]byte
	n := binary.PutUvarint(tmp[:], v)
	w.buf.Write(tmp[:n])
}
func (w *deepStoreWriter) section(data []byte) {
	w.uvarint(uint64(len(data)))
	w.buf.Write(data)
}
func u16Bytes(xs []uint16) []byte {
	b := make([]byte, len(xs)*2)
	for i, x := range xs {
		binary.LittleEndian.PutUint16(b[i*2:], x)
	}
	return b
}
func u32Bytes(xs []uint32) []byte {
	b := make([]byte, len(xs)*4)
	for i, x := range xs {
		binary.LittleEndian.PutUint32(b[i*4:], x)
	}
	return b
}
func f64Bytes(xs []float64) []byte {
	b := make([]byte, len(xs)*8)
	for i, x := range xs {
		binary.LittleEndian.PutUint64(b[i*8:], math.Float64bits(x))
	}
	return b
}

// saveDeepIndex writes learned state atomically (tmp+rename). No-op
// (nil error) when disabled: the kill switch must not leave files
// that a later enable would silently resurrect; the file is only
// read when the deep index is enabled (default or explicit) and is
// fingerprint- and shape-checked before anything is trusted.
func (d *deepIndex) saveDeepIndex(path string) error {
	if d == nil {
		return nil
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.disabled || d.idx == nil {
		return nil
	}
	// Never persist a poisoned ledger/weights: load would (rightly)
	// reject the file, silently losing all learned state.
	if err := validateDeepMetrics(d.metrics); err != nil {
		return err
	}
	// Counts persist as float64 (v1): refuse to write a file load
	// would reject as not exactly representable.
	for _, n := range []uint64{d.metrics.Tokens, d.metrics.LayerObservations,
		d.metrics.TopKHits, d.metrics.TopKPredicted, d.metrics.TopKActual,
		d.metrics.PrefetchDecisions, d.metrics.PrefetchIssuedB,
		d.metrics.PrefetchHitB, d.metrics.PrefetchWastedB, d.metrics.ConvEvictions} {
		if n > 1<<53 {
			return fmt.Errorf("deep index store: metric count too large to persist exactly")
		}
	}
	for p := range d.layers {
		if p < len(d.layerMetrics) {
			if err := validateDeepLayerMetrics(d.layerMetrics[p]); err != nil {
				return err
			}
		}
		var mix, loss [deepFeatures]float64
		if p < len(d.mixW) {
			mix, loss = d.mixW[p], d.featLoss[p]
		} else {
			mix = deepDefaultMix
		}
		if err := validateDeepMixLoss(mix[:], loss[:], 1); err != nil {
			return err
		}
	}
	w := &deepStoreWriter{}
	w.buf.WriteString("LLDI")
	w.uvarint(deepIndexStoreVersion)
	fp := deepFingerprint(d.idx)
	w.buf.Write(fp[:])
	w.uvarint(uint64(d.epoch))
	w.uvarint(uint64(len(d.layers)))
	for _, l := range d.layers {
		w.uvarint(uint64(l.Layer + 1)) // layer may be -1 in theory; routed layers are >=0
		w.uvarint(uint64(l.Experts))
	}
	w.uvarint(uint64(d.topics))
	w.uvarint(uint64(d.tokenBuckets))
	// Per-layer state.
	for _, l := range d.layers {
		w.uvarint(l.Routings)
		w.section(u32Bytes(l.Fire))
		w.section(u32Bytes(l.LastEpoch))
		if l.Coact != nil {
			w.uvarint(1)
			w.section(u16Bytes(l.Coact))
			w.section(u32Bytes(l.CoactTotals))
		} else {
			w.uvarint(0)
		}
		if l.Trans != nil {
			w.uvarint(1)
			w.section(u16Bytes(l.Trans))
			w.section(u32Bytes(l.TransTotals))
		} else {
			w.uvarint(0)
		}
		if l.Persist != nil {
			w.uvarint(1)
			w.section(u16Bytes(l.Persist))
			w.section(u32Bytes(l.PersistTot))
		} else {
			w.uvarint(0)
		}
	}
	w.section(u16Bytes(d.topicFire))
	{
		tot := make([]uint64, len(d.topicTot))
		copy(tot, d.topicTot)
		b := make([]byte, len(tot)*8)
		for i, x := range tot {
			binary.LittleEndian.PutUint64(b[i*8:], x)
		}
		w.section(b)
	}
	w.section(append([]byte(nil), d.tokenFire...))
	// Mixing weights, feature loss, learn steps, metrics.
	{
		var mix, loss []float64
		for p := range d.layers {
			if p < len(d.mixW) {
				mix = append(mix, d.mixW[p][:]...)
				loss = append(loss, d.featLoss[p][:]...)
			} else {
				mix = append(mix, deepDefaultMix[:]...)
				loss = append(loss, make([]float64, deepFeatures)...)
			}
		}
		w.section(f64Bytes(mix))
		w.section(f64Bytes(loss))
		steps := make([]byte, len(d.layers)*8)
		for p := range d.layers {
			if p < len(d.learnSteps) {
				binary.LittleEndian.PutUint64(steps[p*8:], d.learnSteps[p])
			}
		}
		w.section(steps)
		m := d.metrics
		w.section(f64Bytes([]float64{
			float64(m.Tokens), float64(m.LayerObservations), float64(m.TopKHits),
			float64(m.TopKPredicted), float64(m.TopKActual), m.LogLossSum, m.BrierSum,
			float64(m.PrefetchDecisions), float64(m.PrefetchIssuedB), float64(m.PrefetchHitB),
			float64(m.PrefetchWastedB), m.EVPredictedMs, m.EVRealizedMs, float64(m.ConvEvictions),
		}))
		lm := make([]float64, 0, len(d.layers)*4)
		for p := range d.layers {
			if p < len(d.layerMetrics) {
				x := d.layerMetrics[p]
				lm = append(lm, float64(x.Observations), float64(x.TopKHits), float64(x.TopKPredict), x.LogLossSum)
			} else {
				lm = append(lm, 0, 0, 0, 0)
			}
		}
		w.section(f64Bytes(lm))
	}
	// Row tables (entry index + uses/last/heat).
	w.uvarint(uint64(len(d.rowTables)))
	for _, t := range d.rowTables {
		w.uvarint(uint64(t.Entry))
		w.section(u32Bytes(t.Uses))
		if t.LastEpoch != nil {
			w.uvarint(1)
			w.section(u32Bytes(t.LastEpoch))
			w.section(append([]byte(nil), t.Heat...))
		} else {
			w.uvarint(0)
		}
	}
	// Block heat only (presence re-earned, see header).
	w.uvarint(uint64(len(d.blockTables)))
	for _, t := range d.blockTables {
		w.uvarint(uint64(t.Entry))
		w.uvarint(uint64(t.UnitBlocks))
		b := make([]byte, len(t.Heat)*8)
		for i, x := range t.Heat {
			binary.LittleEndian.PutUint64(b[i*8:], x)
		}
		w.section(b)
	}
	crc := crc32.ChecksumIEEE(w.buf.Bytes())
	var tail [4]byte
	binary.LittleEndian.PutUint32(tail[:], crc)
	w.buf.Write(tail[:])
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, w.buf.Bytes(), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

type deepStoreReader struct {
	data []byte
	pos  int
	err  error
}

func (r *deepStoreReader) take(n int) []byte {
	if r.err != nil {
		return nil
	}
	if n < 0 || r.pos+n > len(r.data) {
		r.err = fmt.Errorf("deep index store: truncated")
		return nil
	}
	b := r.data[r.pos : r.pos+n]
	r.pos += n
	return b
}
func (r *deepStoreReader) uvarint() uint64 {
	if r.err != nil {
		return 0
	}
	v, n := binary.Uvarint(r.data[r.pos:])
	if n <= 0 {
		r.err = fmt.Errorf("deep index store: bad varint")
		return 0
	}
	r.pos += n
	return v
}
func (r *deepStoreReader) section(want int) []byte {
	n := r.uvarint()
	if r.err != nil {
		return nil
	}
	if want >= 0 && int64(n) != int64(want) {
		r.err = fmt.Errorf("deep index store: section size %d, want %d (shape mismatch)", n, want)
		return nil
	}
	return r.take(int(n))
}

// read* tolerate a nil/short section (reader already recorded the
// error): a truncated or shape-mismatched store must return that
// error, never panic indexing past the section.
func readU16(dst []uint16, b []byte) {
	if len(b) < len(dst)*2 {
		return
	}
	for i := range dst {
		dst[i] = binary.LittleEndian.Uint16(b[i*2:])
	}
}
func readU32(dst []uint32, b []byte) {
	if len(b) < len(dst)*4 {
		return
	}
	for i := range dst {
		dst[i] = binary.LittleEndian.Uint32(b[i*4:])
	}
}
func readF64(dst []float64, b []byte) {
	if len(b) < len(dst)*8 {
		return
	}
	for i := range dst {
		dst[i] = math.Float64frombits(binary.LittleEndian.Uint64(b[i*8:]))
	}
}

// validateDeepMixLoss checks persisted mixing weights / feature
// loss: weights are a normalised distribution per layer (Hedge +
// floor + renormalise), loss is a bounded EMA of log-loss. NaN/Inf/
// negative weights would otherwise resurrect as NaN probabilities.
func validateDeepMixLoss(mix, loss []float64, layers int) error {
	if len(mix) != layers*deepFeatures || len(loss) != layers*deepFeatures {
		return fmt.Errorf("deep index store: mix/loss shape mismatch")
	}
	for p := 0; p < layers; p++ {
		var sum float64
		for f := 0; f < deepFeatures; f++ {
			w := mix[p*deepFeatures+f]
			if !finiteDeepFloat(w) || w < 0 || w > 1 {
				return fmt.Errorf("deep index store: mixing weight invalid (layer %d)", p)
			}
			sum += w
			l := loss[p*deepFeatures+f]
			// Feature loss is -ln(avgK*dist): avgK<=64 lets it go
			// negative (down to -ln64 ~= -4.16) when a feature is
			// confident; the floor at 1e-9 caps it above.
			if !finiteDeepFloat(l) || l < -5 || l > deepMaxLogLossPerObs {
				return fmt.Errorf("deep index store: feature loss invalid (layer %d)", p)
			}
		}
		if sum < 0.999 || sum > 1.001 {
			return fmt.Errorf("deep index store: mixing weights not normalised (layer %d sum %g)", p, sum)
		}
	}
	return nil
}

// deepCountFromF64 converts a persisted count (stored as float64 in
// v1): it must be finite, non-negative, integer-valued and exactly
// representable, so a crafted NaN/-1/1e30 cannot wrap into a uint64.
func deepCountFromF64(v float64) (uint64, bool) {
	if !finiteDeepFloat(v) || v < 0 || v > 1<<53 || v != math.Trunc(v) {
		return 0, false
	}
	return uint64(v), true
}

// loadDeepIndex restores learned state saved by saveDeepIndex into a
// freshly built deep index of the same model/shape. Any mismatch
// (fingerprint, dims, section sizes, CRC) is an error and leaves the
// index untouched: partial learned state is worse than none.
func (d *deepIndex) loadDeepIndex(path string) error {
	if d == nil {
		return fmt.Errorf("deep index disabled")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if len(raw) < 8 {
		return fmt.Errorf("deep index store: too small")
	}
	body, tail := raw[:len(raw)-4], raw[len(raw)-4:]
	if crc32.ChecksumIEEE(body) != binary.LittleEndian.Uint32(tail) {
		return fmt.Errorf("deep index store: CRC mismatch")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled || d.idx == nil {
		return fmt.Errorf("deep index disabled")
	}
	r := &deepStoreReader{data: body}
	if string(r.take(4)) != "LLDI" {
		return fmt.Errorf("deep index store: bad magic")
	}
	if v := r.uvarint(); v != deepIndexStoreVersion {
		return fmt.Errorf("deep index store: version %d, want %d", v, deepIndexStoreVersion)
	}
	fp := deepFingerprint(d.idx)
	if !bytes.Equal(r.take(32), fp[:]) {
		return fmt.Errorf("deep index store: model fingerprint mismatch")
	}
	epoch := r.uvarint()
	if epoch > 1<<32-1 {
		return fmt.Errorf("deep index store: epoch out of range")
	}
	// Compare as uint64: int() truncation of a crafted huge varint
	// could otherwise alias the expected shape.
	if r.uvarint() != uint64(len(d.layers)) {
		return fmt.Errorf("deep index store: layer count mismatch")
	}
	for _, l := range d.layers {
		if r.uvarint() != uint64(l.Layer+1) || r.uvarint() != uint64(l.Experts) {
			return fmt.Errorf("deep index store: layer shape mismatch")
		}
	}
	if r.uvarint() != uint64(d.topics) || r.uvarint() != uint64(d.tokenBuckets) {
		return fmt.Errorf("deep index store: topics/token shape mismatch (rebuild with same config)")
	}
	// Decode into temporaries first; commit only on full success.
	type layerState struct {
		routings uint64
		fire     []uint32
		last     []uint32
		coact    []uint16
		coactTot []uint32
		trans    []uint16
		transTot []uint32
		persist  []uint16
		persTot  []uint32
	}
	states := make([]layerState, len(d.layers))
	for p, l := range d.layers {
		st := &states[p]
		st.routings = r.uvarint()
		st.fire = make([]uint32, l.Experts)
		readU32(st.fire, r.section(l.Experts*4))
		st.last = make([]uint32, l.Experts)
		readU32(st.last, r.section(l.Experts*4))
		coactFlag := r.uvarint()
		if coactFlag > 1 {
			return fmt.Errorf("deep index store: coactivation flag invalid")
		}
		hasCoact := coactFlag == 1
		if hasCoact != (l.Coact != nil) {
			return fmt.Errorf("deep index store: coactivation shape mismatch")
		}
		if hasCoact {
			st.coact = make([]uint16, len(l.Coact))
			readU16(st.coact, r.section(len(l.Coact)*2))
			st.coactTot = make([]uint32, l.Experts)
			readU32(st.coactTot, r.section(l.Experts*4))
		}
		transFlag := r.uvarint()
		if transFlag > 1 {
			return fmt.Errorf("deep index store: transition flag invalid")
		}
		hasTrans := transFlag == 1
		if hasTrans != (l.Trans != nil) {
			return fmt.Errorf("deep index store: transition shape mismatch")
		}
		if hasTrans {
			st.trans = make([]uint16, len(l.Trans))
			readU16(st.trans, r.section(len(l.Trans)*2))
			st.transTot = make([]uint32, len(l.TransTotals))
			readU32(st.transTot, r.section(len(l.TransTotals)*4))
		}
		persistFlag := r.uvarint()
		if persistFlag > 1 {
			return fmt.Errorf("deep index store: persistence flag invalid")
		}
		hasPersist := persistFlag == 1
		if hasPersist != (l.Persist != nil) {
			return fmt.Errorf("deep index store: persistence shape mismatch")
		}
		if hasPersist {
			st.persist = make([]uint16, len(l.Persist))
			readU16(st.persist, r.section(len(l.Persist)*2))
			st.persTot = make([]uint32, len(l.PersistTot))
			readU32(st.persTot, r.section(len(l.PersistTot)*4))
		}
		if r.err != nil {
			return r.err
		}
	}
	topicFire := make([]uint16, len(d.topicFire))
	readU16(topicFire, r.section(len(d.topicFire)*2))
	topicTotRaw := r.section(len(d.topicTot) * 8)
	topicTot := make([]uint64, len(d.topicTot))
	for i := range topicTot {
		if topicTotRaw != nil {
			topicTot[i] = binary.LittleEndian.Uint64(topicTotRaw[i*8:])
		}
	}
	tokenFire := append([]byte(nil), r.section(len(d.tokenFire))...)
	mix := make([]float64, len(d.layers)*deepFeatures)
	readF64(mix, r.section(len(mix)*8))
	loss := make([]float64, len(d.layers)*deepFeatures)
	readF64(loss, r.section(len(loss)*8))
	stepsRaw := r.section(len(d.layers) * 8)
	metricsRaw := make([]float64, 14)
	readF64(metricsRaw, r.section(14*8))
	lmRaw := make([]float64, len(d.layers)*4)
	readF64(lmRaw, r.section(len(lmRaw)*8))
	if r.err != nil {
		return r.err
	}
	type rowState struct {
		entry int
		uses  []uint32
		last  []uint32
		heat  []uint8
	}
	if r.uvarint() != uint64(len(d.rowTables)) {
		return fmt.Errorf("deep index store: row table count mismatch")
	}
	rows := make([]rowState, len(d.rowTables))
	for i, t := range d.rowTables {
		rs := &rows[i]
		if r.uvarint() != uint64(t.Entry) {
			return fmt.Errorf("deep index store: row table entry mismatch")
		}
		rs.uses = make([]uint32, t.Rows)
		readU32(rs.uses, r.section(int(t.Rows)*4))
		fullFlag := r.uvarint()
		if fullFlag > 1 {
			return fmt.Errorf("deep index store: row table mode flag invalid")
		}
		full := fullFlag == 1
		if full != (t.LastEpoch != nil) {
			return fmt.Errorf("deep index store: row table mode mismatch")
		}
		if full {
			rs.last = make([]uint32, t.Rows)
			readU32(rs.last, r.section(int(t.Rows)*4))
			rs.heat = append([]byte(nil), r.section(int(t.Rows))...)
		}
		if r.err != nil {
			return r.err
		}
	}
	type blockState struct {
		entry int
		heat  []uint64
	}
	if r.uvarint() != uint64(len(d.blockTables)) {
		return fmt.Errorf("deep index store: block table count mismatch")
	}
	blocks := make([]blockState, len(d.blockTables))
	for i, t := range d.blockTables {
		bs := &blocks[i]
		if r.uvarint() != uint64(t.Entry) || r.uvarint() != uint64(t.UnitBlocks) {
			return fmt.Errorf("deep index store: block table shape mismatch")
		}
		rawHeat := r.section(len(t.Heat) * 8)
		bs.heat = make([]uint64, len(t.Heat))
		for j := range bs.heat {
			if rawHeat != nil {
				bs.heat[j] = binary.LittleEndian.Uint64(rawHeat[j*8:])
			}
		}
		if r.err != nil {
			return r.err
		}
	}
	if r.pos != len(r.data) {
		return fmt.Errorf("deep index store: trailing bytes")
	}
	// Semantic validation: CRC proves the bytes are as written, not
	// that they are sane. A crafted/poisoned store must not resurrect
	// NaN weights, impossible metrics or future epochs. Everything
	// below is checked before any state is mutated.
	if err := validateDeepMixLoss(mix, loss, len(d.layers)); err != nil {
		return err
	}
	for _, st := range states {
		for _, last := range st.last {
			if uint64(last) > epoch {
				return fmt.Errorf("deep index store: last-epoch in the future")
			}
		}
	}
	count := func(v float64) (uint64, error) {
		n, ok := deepCountFromF64(v)
		if !ok {
			return 0, fmt.Errorf("deep index store: metric count invalid (%g)", v)
		}
		return n, nil
	}
	var metrics deepMetrics
	if metrics.Tokens, err = count(metricsRaw[0]); err != nil {
		return err
	}
	if metrics.LayerObservations, err = count(metricsRaw[1]); err != nil {
		return err
	}
	if metrics.TopKHits, err = count(metricsRaw[2]); err != nil {
		return err
	}
	if metrics.TopKPredicted, err = count(metricsRaw[3]); err != nil {
		return err
	}
	if metrics.TopKActual, err = count(metricsRaw[4]); err != nil {
		return err
	}
	metrics.LogLossSum, metrics.BrierSum = metricsRaw[5], metricsRaw[6]
	if metrics.PrefetchDecisions, err = count(metricsRaw[7]); err != nil {
		return err
	}
	if metrics.PrefetchIssuedB, err = count(metricsRaw[8]); err != nil {
		return err
	}
	if metrics.PrefetchHitB, err = count(metricsRaw[9]); err != nil {
		return err
	}
	if metrics.PrefetchWastedB, err = count(metricsRaw[10]); err != nil {
		return err
	}
	metrics.EVPredictedMs, metrics.EVRealizedMs = metricsRaw[11], metricsRaw[12]
	if metrics.ConvEvictions, err = count(metricsRaw[13]); err != nil {
		return err
	}
	if err := validateDeepMetrics(metrics); err != nil {
		return err
	}
	// Each observed token scores at most one observation per layer.
	if metrics.LayerObservations > 0 &&
		(len(d.layers) == 0 || metrics.Tokens == 0 ||
			metrics.LayerObservations/metrics.Tokens > uint64(len(d.layers))) {
		return fmt.Errorf("deep index store: layer observations impossible for token count")
	}
	layerMetrics := make([]deepLayerMetrics, len(d.layers))
	steps := make([]uint64, len(d.layers))
	var layerObsSum uint64
	for p := range d.layers {
		lm := &layerMetrics[p]
		if lm.Observations, err = count(lmRaw[p*4]); err != nil {
			return err
		}
		if lm.TopKHits, err = count(lmRaw[p*4+1]); err != nil {
			return err
		}
		if lm.TopKPredict, err = count(lmRaw[p*4+2]); err != nil {
			return err
		}
		lm.LogLossSum = lmRaw[p*4+3]
		if err := validateDeepLayerMetrics(*lm); err != nil {
			return err
		}
		if lm.Observations > metrics.LayerObservations {
			return fmt.Errorf("deep index store: layer observations exceed total")
		}
		layerObsSum += lm.Observations
		steps[p] = binary.LittleEndian.Uint64(stepsRaw[p*8:])
		if p < len(d.mixW) && steps[p] > lm.Observations {
			return fmt.Errorf("deep index store: learn steps exceed observations")
		}
	}
	// Per-layer metrics are only maintained when the learn component
	// was allocated; then their observations sum to the total.
	if len(d.layerMetrics) == len(d.layers) && len(d.layers) > 0 &&
		layerObsSum != metrics.LayerObservations {
		return fmt.Errorf("deep index store: layer observations do not sum to total")
	}
	// Commit.
	d.epoch = uint32(epoch)
	for p, l := range d.layers {
		st := states[p]
		l.Routings = st.routings
		copy(l.Fire, st.fire)
		copy(l.LastEpoch, st.last)
		if st.coact != nil {
			copy(l.Coact, st.coact)
			copy(l.CoactTotals, st.coactTot)
		}
		if st.trans != nil {
			copy(l.Trans, st.trans)
			copy(l.TransTotals, st.transTot)
		}
		if st.persist != nil {
			copy(l.Persist, st.persist)
			copy(l.PersistTot, st.persTot)
		}
		if p < len(d.mixW) {
			copy(d.mixW[p][:], mix[p*deepFeatures:(p+1)*deepFeatures])
			copy(d.featLoss[p][:], loss[p*deepFeatures:(p+1)*deepFeatures])
			d.learnSteps[p] = steps[p]
			d.layerMetrics[p] = layerMetrics[p]
		}
	}
	copy(d.topicFire, topicFire)
	copy(d.topicTot, topicTot)
	copy(d.tokenFire, tokenFire)
	d.metrics = metrics
	for i, t := range d.rowTables {
		copy(t.Uses, rows[i].uses)
		if t.LastEpoch != nil {
			copy(t.LastEpoch, rows[i].last)
			copy(t.Heat, rows[i].heat)
		}
	}
	for i, t := range d.blockTables {
		copy(t.Heat, blocks[i].heat)
		// Presence stays zero: re-earned from the chunk cache.
	}
	d.gen++
	return nil
}
