package main

// Native LightLlama engine core.
//
// Objective: LightLlama itself owns model mapping, expert indexing, chunk
// cache, memory policy and scheduling. llama.cpp/Colibri are execution
// backends until native kernels cover each architecture.
//
// TODO: native tokenizer, dequant kernels, attention/FFN/MoE execution,
// router trace replay and Metal/CUDA/Vulkan kernels.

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

type GGUFInfo struct {
	Version       uint32            `json:"version"`
	TensorCount   uint64            `json:"tensor_count"`
	MetadataCount uint64            `json:"metadata_count"`
	Metadata      map[string]string `json:"metadata"`
	Tensors       []TensorInfo      `json:"tensors"`
	ExpertTensors int               `json:"expert_tensors"`
	HeaderBytes   int               `json:"header_bytes"`
	DataStart     int64             `json:"data_start"`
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
	info := &GGUFInfo{Metadata: map[string]string{}, HeaderBytes: len(data)}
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
	align := int64(32)
	if v, err := strconv.ParseInt(info.Metadata["general.alignment"], 10, 64); err == nil && v > 0 {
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
	return inspectHeader(func(start, length int64) ([]byte, error) {
		return fetchRange(hfURL(m), start, length)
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
