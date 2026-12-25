package main

// Weight loading and expert fetch: local file or CDN HTTP Range, SSD cache,
// dequant dispatch, and decode-time expert admission.

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
)

func tensorElements(t TensorInfo) uint64 {
	n := uint64(1)
	for _, d := range t.Dims {
		n *= d
	}
	return n
}

func tensorBytes(t TensorInfo) uint64 {
	n := tensorElements(t)
	switch t.Type {
	case 0: // F32
		return n * 4
	case 1: // F16
		return n * 2
	case 2: // Q4_0, 32 values / 18 bytes
		return n / 32 * 18
	case 3: // Q4_1, 32 / 20
		return n / 32 * 20
	case 8: // Q8_0, 32 / 34
		return n / 32 * 34
	case 12: // Q4_K, 256 / 144
		return n / 256 * 144
	case 13: // Q5_K, 256 / 176
		return n / 256 * 176
	case 14: // Q6_K, 256 / 210
		return n / 256 * 210
	default:
		return n
	}
}

func dequantTensor(t TensorInfo, data []byte) ([]float32, error) {
	switch t.Type {
	case 0:
		return dequantF32(data), nil
	case 1:
		return dequantF16(data), nil
	case 2:
		var out []float32
		for i := 0; i+18 <= len(data); i += 18 {
			out = append(out, dequantQ4_0(data[i:i+18])...)
		}
		return out, nil
	case 3:
		var out []float32
		for i := 0; i+20 <= len(data); i += 20 {
			out = append(out, dequantQ4_1(data[i:i+20])...)
		}
		return out, nil
	case 8:
		var out []float32
		for i := 0; i+34 <= len(data); i += 34 {
			out = append(out, dequantQ8_0(data[i:i+34])...)
		}
		return out, nil
	case 12:
		var out []float32
		for i := 0; i+144 <= len(data); i += 144 {
			out = append(out, dequantQ4_K(data[i:i+144])...)
		}
		return out, nil
	case 13:
		var out []float32
		for i := 0; i+176 <= len(data); i += 176 {
			out = append(out, dequantQ5_K(data[i:i+176])...)
		}
		return out, nil
	case 14:
		var out []float32
		for i := 0; i+210 <= len(data); i += 210 {
			out = append(out, dequantQ6_K(data[i:i+210])...)
		}
		return out, nil
	default:
		out := make([]float32, len(data))
		for i, b := range data {
			out[i] = float32(int(b)-128) / 128
		}
		return out, nil
	}
}

func cacheChunk(key string, fetch func() ([]byte, error)) ([]byte, bool, error) {
	sum := sha256.Sum256([]byte(key))
	path := filepath.Join(home(), "cache", "chunks", hex.EncodeToString(sum[:])+".bin")
	if data, err := os.ReadFile(path); err == nil {
		return data, true, nil
	}
	data, err := fetch()
	if err != nil {
		return nil, false, err
	}
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	_ = os.WriteFile(path, data, 0o644)
	return data, false, nil
}

func loadTensorRemote(m Model, info *GGUFInfo, t TensorInfo) ([]float32, bool, error) {
	start := info.DataStart + int64(t.Offset)
	length := int64(tensorBytes(t))
	key := fmt.Sprintf("%s:%s:%d:%d", m.Name, t.Name, start, length)
	data, hit, err := cacheChunk(key, func() ([]byte, error) {
		return fetchRange(hfURL(m), start, length)
	})
	if err != nil {
		return nil, hit, err
	}
	vals, err := dequantTensor(t, data)
	return vals, hit, err
}

func fetchExpertSlice(m Model, info *GGUFInfo, t TensorInfo, expert int) ([]byte, bool, error) {
	if len(t.Dims) < 3 {
		return nil, false, fmt.Errorf("not expert tensor %s", t.Name)
	}
	experts := int64(t.Dims[2])
	total := int64(tensorBytes(t))
	slice := total / experts
	start := info.DataStart + int64(t.Offset) + int64(expert)*slice
	key := fmt.Sprintf("%s:%s:expert%d:%d:%d", m.Name, t.Name, expert, start, slice)
	return cacheChunk(key, func() ([]byte, error) {
		return fetchRange(hfURL(m), start, slice)
	})
}

func decodeFetchExperts(m Model, info *GGUFInfo, layer int, choices []ExpertChoice) (int64, int, error) {
	var bytesFetched int64
	hits := 0
	for _, t := range info.Tensors {
		match := expertRe.FindStringSubmatch(t.Name)
		if match == nil || fmt.Sprint(layer) != match[1] {
			continue
		}
		for _, c := range choices {
			data, hit, err := fetchExpertSlice(m, info, t, c.Expert)
			if err != nil {
				return bytesFetched, hits, err
			}
			bytesFetched += int64(len(data))
			if hit {
				hits++
			}
		}
	}
	return bytesFetched, hits, nil
}
