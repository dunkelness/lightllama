package main

import (
	"context"
	"encoding/binary"
	"github.com/dunkelness/lightllama/internal/gpu"
	"math"
	"testing"
)

type headGroupBackend struct {
	*fakeMultiBackend
	groups int
}

func (f *headGroupBackend) MatVecProjectionMultiQ(ctx context.Context, mats []gpu.ResidentMatrix, x, out []float32, positions int) error {
	f.groups++
	cols, width := len(x)/positions, len(out)/positions
	for j := 0; j < positions; j++ {
		for i, m := range mats {
			if err := m.MatVecQ(ctx, x[j*cols:(j+1)*cols], out[j*width+i*64:j*width+(i+1)*64]); err != nil {
				return err
			}
		}
	}
	return nil
}
func TestGPUResidentSpecHeadGroupedWait(t *testing.T) {
	t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS", "1")
	f := &headGroupBackend{fakeMultiBackend: &fakeMultiBackend{fakeResidentBackend: &fakeResidentBackend{Reference: gpu.NewReference()}}}
	d, _ := newGPUDispatcher(f, "group head", 1, 16<<20)
	q, x := testQ4KMatrix(t, 64, 512, 811)
	q2, _ := testQ4KMatrix(t, 64, 512, 812)
	q.gpuIdentity = gpuWeightIdentity{123, -1, 0, 0}
	q2.gpuIdentity = gpuWeightIdentity{123, -1, 64, 0}
	serial := make([]float32, 128)
	if !d.tryMatVec(q, x, serial[:64]) || !d.tryMatVec(q2, x, serial[64:]) {
		t.Fatal("warm head")
	}
	xs := [][]float32{x, append([]float32(nil), x...)}
	xs[1][1] += 1
	serial2 := make([]float32, 128)
	if !d.tryMatVec(q, xs[1], serial2[:64]) || !d.tryMatVec(q2, xs[1], serial2[64:]) {
		t.Fatal("warm second position")
	}
	ranges := []rowRange{{0, 64}, {64, 64}}
	for i := 0; i < 2; i++ {
		before := d.commands.Load()
		out, ok := d.tryResidentHeadMulti(123, q.typ, 512, 128, ranges, xs)
		if !ok || !sameFloatBits(out[0], serial) || !sameFloatBits(out[1], serial2) || cap(out[0]) != len(out[0]) {
			t.Fatal("group logits")
		}
		if i == 1 && d.commands.Load()-before != 1 {
			t.Fatalf("expected one command, got %d", d.commands.Load()-before)
		}
	}
	if f.groups != 2 || f.uploads != 2 {
		t.Fatal("group or upload count", f.groups, f.uploads)
	}
}
func TestQwen4ImmutableVectorCache(t *testing.T) {
	t.Setenv("LIGHTLLAMA_QWEN4_VECTOR_CACHE", "1")
	var reads int
	m := &qwen4Model{}
	m.src.getRaw = func(name string) (TensorInfo, []byte, error) {
		reads++
		buf := make([]byte, 16)
		for i := 0; i < 4; i++ {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(float32(i+1)))
		}
		return TensorInfo{Name: name, Dims: []uint64{4}, Type: 0}, buf, nil
	}
	m.src.get = func(string) ([]float32, error) { t.Fatal("unexpected fallback"); return nil, nil }
	for i := 0; i < 2; i++ {
		v, err := m.getChecked("blk.0.attn_q_norm.weight", 4)
		if err != nil || len(v) != 4 || v[3] != 4 {
			t.Fatal(v, err)
		}
	}
	if reads != 1 {
		t.Fatal("raw reads", reads)
	}
	t.Setenv("LIGHTLLAMA_QWEN4_VECTOR_CACHE", "0")
	if _, err := m.getChecked("blk.0.attn_q_norm.weight", 4); err != nil || reads != 2 {
		t.Fatal("opt out", reads, err)
	}
}
