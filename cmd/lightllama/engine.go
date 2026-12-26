package main

// Native LightLlama engine core.
//
// Objective: LightLlama itself owns model mapping, expert indexing, chunk
// cache, memory policy and scheduling. llama.cpp/Colibri are execution
// backends until native kernels cover each architecture.
//
// Native tokenizer, dequant, attention/FFN/MoE execution and router-trace
// expert fetch live in tokenizer.go/dequant.go/architecture.go/moe_forward.go.
// Remaining: native Metal/CUDA/Vulkan kernels (detection + honest CPU
// fallback in backend.go; CPU SIMD kernels in dot_simd.go).

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// errTruncatedGGUF marks a header buffer that ends before the metadata or
// tensor table is complete, so callers fetching by HTTP Range know to ask
// for more header bytes instead of treating the model as corrupt.
var errTruncatedGGUF = errors.New("truncated GGUF header")

type TensorInfo struct {
	Name   string   `json:"name"`
	Dims   []uint64 `json:"dims"`
	Type   uint32   `json:"type"`
	Offset uint64   `json:"offset"`
}

// ggufArray is one typed GGUF metadata array (type 9). Exactly one of
// the value slices is populated, by element type: unsigned integers and
// bools in Uints (bools as 0/1), signed integers in Ints, floats in
// Floats, strings in Strings. Keeping the values typed is load-bearing
// for qwen4exp: recurrent_layers / compress_ratios are per-layer arrays
// and the PLE hash multipliers are uint64 constants that a float64 (or
// the old "array[n] first=..." summary) would silently corrupt.
type ggufArray struct {
	ElemType uint32    `json:"elem_type"`
	Uints    []uint64  `json:"uints,omitempty"`
	Ints     []int64   `json:"ints,omitempty"`
	Floats   []float64 `json:"floats,omitempty"`
	Strings  []string  `json:"strings,omitempty"`
}

// len is the element count, whichever slice carries the values.
func (a ggufArray) len() int {
	switch {
	case a.Uints != nil:
		return len(a.Uints)
	case a.Ints != nil:
		return len(a.Ints)
	case a.Floats != nil:
		return len(a.Floats)
	default:
		return len(a.Strings)
	}
}

// equal reports exact equality (element type and values). Floats compare
// bitwise through their float64 values; NaN payloads in metadata would
// compare unequal and surface as a shard conflict, which is the safe side.
func (a ggufArray) equal(b ggufArray) bool {
	if a.ElemType != b.ElemType || a.len() != b.len() {
		return false
	}
	for i := range a.Uints {
		if a.Uints[i] != b.Uints[i] {
			return false
		}
	}
	for i := range a.Ints {
		if a.Ints[i] != b.Ints[i] {
			return false
		}
	}
	for i := range a.Floats {
		if a.Floats[i] != b.Floats[i] {
			return false
		}
	}
	for i := range a.Strings {
		if a.Strings[i] != b.Strings[i] {
			return false
		}
	}
	return true
}

// summary is the legacy Metadata string form, kept so existing readers
// (archMetaIsArray, inspect output) keep working unchanged.
func (a ggufArray) summary() string {
	first := ""
	switch {
	case len(a.Uints) > 0:
		first = fmt.Sprint(a.Uints[0])
	case len(a.Ints) > 0:
		first = fmt.Sprint(a.Ints[0])
	case len(a.Floats) > 0:
		first = fmt.Sprint(a.Floats[0])
	case len(a.Strings) > 0:
		first = a.Strings[0]
	}
	return fmt.Sprintf("array[%d] first=%s", a.len(), first)
}

type GGUFInfo struct {
	Version       uint32            `json:"version"`
	TensorCount   uint64            `json:"tensor_count"`
	MetadataCount uint64            `json:"metadata_count"`
	Metadata      map[string]string `json:"metadata"`
	// MetadataArrays holds every non-tokenizer metadata array typed.
	// Tokenizer arrays keep their dedicated fields below.
	MetadataArrays map[string]ggufArray `json:"metadata_arrays,omitempty"`
	Tensors        []TensorInfo         `json:"tensors"`
	ExpertTensors  int                  `json:"expert_tensors"`
	HeaderBytes    int                  `json:"header_bytes"`
	DataStart      int64                `json:"data_start"`
	// Tokenizer arrays are kept typed (and out of JSON: inspect output
	// would otherwise dump the whole vocabulary). Everything else the
	// tokenizer needs (model, pre, bos/eos ids, chat template) is a
	// scalar already present in Metadata.
	TokenizerTokens []string  `json:"-"`
	TokenizerMerges []string  `json:"-"`
	TokenizerTypes  []int32   `json:"-"`
	TokenizerScores []float32 `json:"-"`
}

var expertRe = regexp.MustCompile(`^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$`)

func parseGGUF(data []byte) (*GGUFInfo, error) {
	r := bytes.NewReader(data)
	read := func(v any) error { return binary.Read(r, binary.LittleEndian, v) }
	magic := make([]byte, 4)
	if _, err := io.ReadFull(r, magic); err != nil || string(magic) != "GGUF" {
		return nil, fmt.Errorf("not GGUF")
	}
	info := &GGUFInfo{Metadata: map[string]string{}, MetadataArrays: map[string]ggufArray{}, HeaderBytes: len(data)}
	if err := read(&info.Version); err != nil {
		return nil, err
	}
	if err := read(&info.TensorCount); err != nil {
		return nil, err
	}
	if err := read(&info.MetadataCount); err != nil {
		return nil, err
	}
	for i := uint64(0); i < info.MetadataCount; i++ {
		key, err := readGGUFString(r)
		if err != nil {
			return info, fmt.Errorf("%w: metadata key %d/%d: %v", errTruncatedGGUF, i, info.MetadataCount, err)
		}
		var typ uint32
		if err := read(&typ); err != nil {
			return info, fmt.Errorf("%w: metadata type %s", errTruncatedGGUF, key)
		}
		// Tokenizer arrays are the one place where discarding array
		// contents (the old behaviour) makes native tokenization
		// impossible, so capture them typed.
		switch key {
		case "tokenizer.ggml.tokens", "tokenizer.ggml.merges":
			vals, err := readGGUFStringArray(r, typ)
			if err != nil {
				return info, fmt.Errorf("%w: %s: %v", errTruncatedGGUF, key, err)
			}
			if key == "tokenizer.ggml.tokens" {
				info.TokenizerTokens = vals
			} else {
				info.TokenizerMerges = vals
			}
			info.Metadata[key] = fmt.Sprintf("array[%d]", len(vals))
			continue
		case "tokenizer.ggml.token_type":
			vals, err := readGGUFInt32Array(r, typ)
			if err != nil {
				return info, fmt.Errorf("%w: %s: %v", errTruncatedGGUF, key, err)
			}
			info.TokenizerTypes = vals
			info.Metadata[key] = fmt.Sprintf("array[%d]", len(vals))
			continue
		case "tokenizer.ggml.scores":
			vals, err := readGGUFFloat32Array(r, typ)
			if err != nil {
				return info, fmt.Errorf("%w: %s: %v", errTruncatedGGUF, key, err)
			}
			info.TokenizerScores = vals
			info.Metadata[key] = fmt.Sprintf("array[%d]", len(vals))
			continue
		}
		if typ == 9 {
			// Every other array is kept typed: per-layer patterns
			// (qwen4exp recurrent_layers/compress_ratios), rope
			// sections and PLE hash constants are unrecoverable
			// from a summary string.
			arr, err := readGGUFArrayTyped(r)
			if err != nil {
				if errors.Is(err, errTruncatedGGUF) {
					return info, err
				}
				return info, fmt.Errorf("metadata %s: %w", key, err)
			}
			info.MetadataArrays[key] = arr
			info.Metadata[key] = arr.summary()
			continue
		}
		val, err := readGGUFValue(r, typ)
		if err != nil {
			if errors.Is(err, errTruncatedGGUF) {
				return info, err
			}
			return info, fmt.Errorf("metadata %s: %w", key, err)
		}
		// Cap bulk metadata for display, but never drop keys the
		// native engine needs: tokenizer.*, general.* (architecture,
		// alignment), split.* (shard validation in shard.go) and
		// architecture scalars can all sit past entry 80. Array
		// values arrive here already summarized as "array[n] ...",
		// so only long free-text values are bulk.
		if len(info.Metadata) < 80 || len(val) <= 512 ||
			strings.HasPrefix(key, "tokenizer.") ||
			strings.HasPrefix(key, "general.") ||
			strings.HasPrefix(key, "split.") {
			info.Metadata[key] = val
		}
	}
	for i := uint64(0); i < info.TensorCount; i++ {
		name, err := readGGUFString(r)
		if err != nil {
			return info, fmt.Errorf("%w: tensor %d/%d", errTruncatedGGUF, i, info.TensorCount)
		}
		var ndims uint32
		if err := read(&ndims); err != nil || ndims > 8 {
			return info, fmt.Errorf("%w: tensor %s dims", errTruncatedGGUF, name)
		}
		dims := make([]uint64, ndims)
		for j := range dims {
			if err := read(&dims[j]); err != nil {
				return info, fmt.Errorf("%w: tensor %s dims", errTruncatedGGUF, name)
			}
		}
		var typ uint32
		var offset uint64
		if err := read(&typ); err != nil {
			return info, fmt.Errorf("%w: tensor %s type", errTruncatedGGUF, name)
		}
		if err := read(&offset); err != nil {
			return info, fmt.Errorf("%w: tensor %s offset", errTruncatedGGUF, name)
		}
		if expertRe.MatchString(name) {
			info.ExpertTensors++
		}
		info.Tensors = append(info.Tensors, TensorInfo{name, dims, typ, offset})
	}
	pos, _ := r.Seek(0, io.SeekCurrent)
	// general.alignment decides DataStart, hence every tensor offset
	// in the file. A present-but-invalid value (non-integer, <= 0,
	// not a power of two, absurdly large) must fail the parse, not
	// silently fall back to 32 and shift all weights; the cap also
	// keeps the round-up below from overflowing int64. Absent means
	// the GGUF default of 32.
	align := int64(32)
	if raw, present := info.Metadata["general.alignment"]; present {
		v, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
		if err != nil || v <= 0 || v > 1<<20 || v&(v-1) != 0 {
			return info, fmt.Errorf("general.alignment %q: want a power of two in [1, %d]", raw, 1<<20)
		}
		align = v
	}
	info.DataStart = (pos + align - 1) / align * align
	return info, nil
}

func readGGUFArrayHeader(r *bytes.Reader, typ uint32) (elem uint32, n uint64, err error) {
	if typ != 9 {
		return 0, 0, fmt.Errorf("expected array type 9, got %d", typ)
	}
	if err := binary.Read(r, binary.LittleEndian, &elem); err != nil {
		return 0, 0, err
	}
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return 0, 0, err
	}
	if n > 4_000_000 {
		return 0, 0, fmt.Errorf("array too large: %d", n)
	}
	return elem, n, nil
}

// readGGUFArrayTyped reads one metadata array (the type-9 tag is already
// consumed) preserving exact element values. A buffer that ends inside
// the array is errTruncatedGGUF, so header Range fetching grows instead
// of reporting a corrupt model.
func readGGUFArrayTyped(r *bytes.Reader) (ggufArray, error) {
	var elem uint32
	var n uint64
	rd := func(v any) error {
		if err := binary.Read(r, binary.LittleEndian, v); err != nil {
			return fmt.Errorf("%w: array element: %v", errTruncatedGGUF, err)
		}
		return nil
	}
	if err := rd(&elem); err != nil {
		return ggufArray{}, err
	}
	if err := rd(&n); err != nil {
		return ggufArray{}, err
	}
	if n > 4_000_000 {
		return ggufArray{}, fmt.Errorf("array too large: %d", n)
	}
	// Fixed-size elements: a count that cannot fit in the remaining
	// buffer is a truncated header, not an allocation request.
	elemBytes := map[uint32]uint64{0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8, 8: 8}
	size, ok := elemBytes[elem]
	if !ok {
		return ggufArray{}, fmt.Errorf("unsupported array element type %d", elem)
	}
	if n*size > uint64(r.Len()) {
		return ggufArray{}, fmt.Errorf("%w: array of %d x %d bytes, %d available", errTruncatedGGUF, n, size, r.Len())
	}
	arr := ggufArray{ElemType: elem}
	switch elem {
	case 0, 7: // uint8, bool
		arr.Uints = make([]uint64, 0, n)
		for i := uint64(0); i < n; i++ {
			var v uint8
			if err := rd(&v); err != nil {
				return arr, err
			}
			if elem == 7 && v > 1 {
				return arr, fmt.Errorf("bool array element %d is %d, want 0/1", i, v)
			}
			arr.Uints = append(arr.Uints, uint64(v))
		}
	case 1: // int8
		arr.Ints = make([]int64, 0, n)
		for i := uint64(0); i < n; i++ {
			var v int8
			if err := rd(&v); err != nil {
				return arr, err
			}
			arr.Ints = append(arr.Ints, int64(v))
		}
	case 2: // uint16
		arr.Uints = make([]uint64, 0, n)
		for i := uint64(0); i < n; i++ {
			var v uint16
			if err := rd(&v); err != nil {
				return arr, err
			}
			arr.Uints = append(arr.Uints, uint64(v))
		}
	case 3: // int16
		arr.Ints = make([]int64, 0, n)
		for i := uint64(0); i < n; i++ {
			var v int16
			if err := rd(&v); err != nil {
				return arr, err
			}
			arr.Ints = append(arr.Ints, int64(v))
		}
	case 4: // uint32
		arr.Uints = make([]uint64, 0, n)
		for i := uint64(0); i < n; i++ {
			var v uint32
			if err := rd(&v); err != nil {
				return arr, err
			}
			arr.Uints = append(arr.Uints, uint64(v))
		}
	case 5: // int32
		arr.Ints = make([]int64, 0, n)
		for i := uint64(0); i < n; i++ {
			var v int32
			if err := rd(&v); err != nil {
				return arr, err
			}
			arr.Ints = append(arr.Ints, int64(v))
		}
	case 6: // float32
		arr.Floats = make([]float64, 0, n)
		for i := uint64(0); i < n; i++ {
			var v uint32
			if err := rd(&v); err != nil {
				return arr, err
			}
			arr.Floats = append(arr.Floats, float64(math.Float32frombits(v)))
		}
	case 8: // string
		arr.Strings = make([]string, 0, n)
		for i := uint64(0); i < n; i++ {
			s, err := readGGUFString(r)
			if err != nil {
				return arr, err
			}
			arr.Strings = append(arr.Strings, s)
		}
	case 10: // uint64 (PLE hash multipliers live here)
		arr.Uints = make([]uint64, 0, n)
		for i := uint64(0); i < n; i++ {
			var v uint64
			if err := rd(&v); err != nil {
				return arr, err
			}
			arr.Uints = append(arr.Uints, v)
		}
	case 11: // int64
		arr.Ints = make([]int64, 0, n)
		for i := uint64(0); i < n; i++ {
			var v int64
			if err := rd(&v); err != nil {
				return arr, err
			}
			arr.Ints = append(arr.Ints, v)
		}
	case 12: // float64
		arr.Floats = make([]float64, 0, n)
		for i := uint64(0); i < n; i++ {
			var v uint64
			if err := rd(&v); err != nil {
				return arr, err
			}
			arr.Floats = append(arr.Floats, math.Float64frombits(v))
		}
	}
	return arr, nil
}

// metadataArray finds a typed array by exact key, else by deterministic
// suffix scan (same convention as archMeta in architecture.go).
func metadataArray(info *GGUFInfo, arch, suffix string) (ggufArray, bool) {
	if info == nil || len(info.MetadataArrays) == 0 {
		return ggufArray{}, false
	}
	if arch != "" {
		if a, ok := info.MetadataArrays[arch+suffix]; ok {
			return a, true
		}
	}
	keys := make([]string, 0, len(info.MetadataArrays))
	for k := range info.MetadataArrays {
		if strings.HasSuffix(k, suffix) &&
			!strings.HasPrefix(k, "tokenizer.") && !strings.HasPrefix(k, "general.") {
			keys = append(keys, k)
		}
	}
	if len(keys) == 0 {
		return ggufArray{}, false
	}
	sort.Strings(keys)
	return info.MetadataArrays[keys[0]], true
}

// metadataArrayUints returns the array as uint64s. Signed elements must
// be non-negative; anything else is an error, never a wrap.
func metadataArrayUints(info *GGUFInfo, arch, suffix string) ([]uint64, bool, error) {
	a, ok := metadataArray(info, arch, suffix)
	if !ok {
		return nil, false, nil
	}
	if a.Uints != nil {
		return append([]uint64(nil), a.Uints...), true, nil
	}
	if a.Ints != nil {
		out := make([]uint64, len(a.Ints))
		for i, v := range a.Ints {
			if v < 0 {
				return nil, true, fmt.Errorf("metadata %s%s[%d]=%d is negative, want unsigned", arch, suffix, i, v)
			}
			out[i] = uint64(v)
		}
		return out, true, nil
	}
	return nil, true, fmt.Errorf("metadata %s%s is element type %d, want integer array", arch, suffix, a.ElemType)
}

// metadataArrayInts returns the array as int64s. Unsigned elements must
// fit; the PLE multipliers deliberately do NOT go through here.
func metadataArrayInts(info *GGUFInfo, arch, suffix string) ([]int64, bool, error) {
	a, ok := metadataArray(info, arch, suffix)
	if !ok {
		return nil, false, nil
	}
	if a.Ints != nil {
		return append([]int64(nil), a.Ints...), true, nil
	}
	if a.Uints != nil {
		out := make([]int64, len(a.Uints))
		for i, v := range a.Uints {
			if v > math.MaxInt64 {
				return nil, true, fmt.Errorf("metadata %s%s[%d]=%d overflows int64", arch, suffix, i, v)
			}
			out[i] = int64(v)
		}
		return out, true, nil
	}
	return nil, true, fmt.Errorf("metadata %s%s is element type %d, want integer array", arch, suffix, a.ElemType)
}

func readGGUFStringArray(r *bytes.Reader, typ uint32) ([]string, error) {
	elem, n, err := readGGUFArrayHeader(r, typ)
	if err != nil {
		return nil, err
	}
	if elem != 8 {
		return nil, fmt.Errorf("expected string array, element type %d", elem)
	}
	out := make([]string, 0, n)
	for i := uint64(0); i < n; i++ {
		s, err := readGGUFString(r)
		if err != nil {
			return nil, err
		}
		out = append(out, s)
	}
	return out, nil
}

func readGGUFInt32Array(r *bytes.Reader, typ uint32) ([]int32, error) {
	elem, n, err := readGGUFArrayHeader(r, typ)
	if err != nil {
		return nil, err
	}
	out := make([]int32, 0, n)
	for i := uint64(0); i < n; i++ {
		switch elem {
		case 5: // int32, the usual token_type encoding
			var v int32
			if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
				return nil, err
			}
			out = append(out, v)
		case 4:
			var v uint32
			if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
				return nil, err
			}
			out = append(out, int32(v))
		default:
			return nil, fmt.Errorf("expected int array, element type %d", elem)
		}
	}
	return out, nil
}

func readGGUFFloat32Array(r *bytes.Reader, typ uint32) ([]float32, error) {
	elem, n, err := readGGUFArrayHeader(r, typ)
	if err != nil {
		return nil, err
	}
	if elem != 6 {
		return nil, fmt.Errorf("expected float32 array, element type %d", elem)
	}
	out := make([]float32, 0, n)
	for i := uint64(0); i < n; i++ {
		var v uint32
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		out = append(out, math.Float32frombits(v))
	}
	return out, nil
}

func readGGUFString(r *bytes.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	// Chat templates and vocab strings can be long; the real bound is
	// the buffer we actually fetched. A length past it means the
	// header range was too small, not a corrupt model.
	if n > uint64(r.Len()) {
		return "", fmt.Errorf("%w: string of %d bytes, %d available", errTruncatedGGUF, n, r.Len())
	}
	buf := make([]byte, n)
	_, err := io.ReadFull(r, buf)
	return string(buf), err
}

func readGGUFValue(r *bytes.Reader, typ uint32) (string, error) {
	switch typ {
	case 0, 1, 7: // uint8 int8 bool
		var v uint8
		err := binary.Read(r, binary.LittleEndian, &v)
		return fmt.Sprint(v), err
	case 2, 3:
		var v uint16
		err := binary.Read(r, binary.LittleEndian, &v)
		return fmt.Sprint(v), err
	case 4, 5:
		var v uint32
		err := binary.Read(r, binary.LittleEndian, &v)
		return fmt.Sprint(v), err
	case 6:
		var v uint32
		err := binary.Read(r, binary.LittleEndian, &v)
		return fmt.Sprint(math.Float32frombits(v)), err
	case 8:
		return readGGUFString(r)
	case 9:
		var elem uint32
		var n uint64
		if err := binary.Read(r, binary.LittleEndian, &elem); err != nil {
			return "", err
		}
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return "", err
		}
		first := ""
		for i := uint64(0); i < n; i++ {
			v, err := readGGUFValue(r, elem)
			if err != nil {
				return "", err
			}
			if i == 0 {
				first = v
			}
		}
		return fmt.Sprintf("array[%d] first=%s", n, first), nil
	case 10, 11:
		var v uint64
		err := binary.Read(r, binary.LittleEndian, &v)
		return fmt.Sprint(v), err
	case 12:
		var v uint64
		err := binary.Read(r, binary.LittleEndian, &v)
		return fmt.Sprint(math.Float64frombits(v)), err
	default:
		return "", fmt.Errorf("unknown GGUF metadata type %d", typ)
	}
}

// inspectModel maps only the GGUF header from the CDN (HormigaAI: never
// the whole model). Vocabularies make headers big — measured metadata
// ends: Qwen4-35B-A3B ~10.9MB, DeepSeek-V4.1-Flash ~5.8MB (its whole
// shard 1/5 is a 5,782,365-byte header-only file),
// Muse-Glimmer-30B ~13.1MB — so fetch in 4MiB steps and stop as soon as
// the header parses complete, instead of always pulling a fixed 16MB
// or silently returning a partial tensor table. For split models this
// maps ONE shard; inspectShardModel (shard.go) merges all of them.
func inspectModel(m Model) (*GGUFInfo, error) {
	if path, ok := localModelPath(m); ok {
		// Local GGUF: parse the header in place, zero CDN traffic.
		return parseGGUFHeaderFile(path)
	}
	return inspectHeader(func(start, length int64) ([]byte, error) {
		return fetchModelRange(m, start, length)
	}, 4*1024*1024)
}

// inspectHeader grows a header buffer by Range steps until parseGGUF
// succeeds. A short chunk (< step) is EOF — fetchRange only returns one
// when Content-Range proves the span ended at the file's last byte —
// so a still-truncated parse after it is a genuinely truncated file.
// A fetch error is never swallowed as EOF: doing so masked the real
// CDN error and surfaced as "tokenizer.ggml.merges truncated" at the
// 4MiB boundary for DeepSeek-V4.1-Flash shard 1/5.
func inspectHeader(fetch func(start, length int64) ([]byte, error), step int64) (*GGUFInfo, error) {
	const maxHeader = 64 * 1024 * 1024
	var chunks []byte
	for int64(len(chunks)) < maxHeader {
		chunk, err := fetch(int64(len(chunks)), step)
		if err != nil {
			return nil, fmt.Errorf("GGUF header fetch at byte %d (%d bytes already mapped): %w", len(chunks), len(chunks), err)
		}
		if len(chunk) == 0 {
			break
		}
		chunks = append(chunks, chunk...)
		info, err := parseGGUF(chunks)
		if err == nil {
			return info, nil
		}
		if !errors.Is(err, errTruncatedGGUF) {
			return info, err
		}
		if int64(len(chunk)) < step {
			break // EOF: the file really ends inside the header
		}
	}
	return parseGGUF(chunks)
}

func cacheStats() string {
	root := filepath.Join(home(), "cache")
	var files int
	var bytesTotal int64
	_ = filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() {
			files++
			bytesTotal += info.Size()
		}
		return nil
	})
	return fmt.Sprintf("cache files=%d bytes=%d dir=%s", files, bytesTotal, root)
}

func enginePlan(m Model) string {
	lines := []string{
		"LightLlama native engine plan for " + m.Name,
		"- map GGUF remotely by HTTP Range",
		"- parse metadata/tensor table and expert index",
		"- reserve RAM for context/KV/operations",
		"- cache hot expert chunks on SSD, cold chunks stay CDN",
		"- schedule by router trace, frequency, recency and prediction",
		"- execute via llama.cpp today, Colibri for huge MoE if installed, native kernels as they land",
	}
	sort.Strings(lines[1:])
	return strings.Join(lines, "\n")
}
