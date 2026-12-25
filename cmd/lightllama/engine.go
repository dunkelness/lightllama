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
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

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
			break
		}
		var typ uint32
		if err := read(&typ); err != nil {
			break
		}
		val, err := readGGUFValue(r, typ)
		if err != nil {
			break
		}
		if len(info.Metadata) < 80 {
			info.Metadata[key] = val
		}
	}
	for i := uint64(0); i < info.TensorCount; i++ {
		name, err := readGGUFString(r)
		if err != nil {
			break
		}
		var ndims uint32
		if err := read(&ndims); err != nil {
			break
		}
		dims := make([]uint64, ndims)
		for j := range dims {
			_ = read(&dims[j])
		}
		var typ uint32
		var offset uint64
		_ = read(&typ)
		_ = read(&offset)
		if expertRe.MatchString(name) {
			info.ExpertTensors++
		}
		if true {
			info.Tensors = append(info.Tensors, TensorInfo{name, dims, typ, offset})
		}
	}
	pos, _ := r.Seek(0, io.SeekCurrent)
	align := int64(32)
	info.DataStart = (pos + align - 1) / align * align
	return info, nil
}

func readGGUFString(r *bytes.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 10_000_000 {
		return "", fmt.Errorf("string too large")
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

func inspectModel(m Model) (*GGUFInfo, error) {
	var chunks []byte
	for i := 0; i < 16; i++ {
		chunk, err := fetchRange(hfURL(m), int64(i*1024*1024), 1024*1024)
		if err != nil {
			if i == 0 {
				return nil, err
			}
			break
		}
		chunks = append(chunks, chunk...)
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
