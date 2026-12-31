package main

import (
 "math"
 "math/rand"
 "reflect"
 "testing"
)

func TestSamplerHeapExact(t *testing.T){
 r:=rand.New(rand.NewSource(42))
 for _,n:=range []int{20,256,4096}{
  probs:=make([]float32,n)
  for i:=range probs{probs[i]=float32(r.Intn(32))/32}
  for _,k:=range []int{0,1,3,40,n/2,n}{
   t.Setenv("LIGHTLLAMA_SAMPLER_HEAP","0");want:=rankSamplerProbs(probs,k)
   t.Setenv("LIGHTLLAMA_SAMPLER_HEAP","1");got:=rankSamplerProbs(probs,k)
   if !reflect.DeepEqual(got,want){t.Fatalf("n=%d k=%d changed token order",n,k)}
  }
  probs[n/2]=float32(math.NaN())
  t.Setenv("LIGHTLLAMA_SAMPLER_HEAP","0");want:=rankSamplerProbs(probs,3)
  t.Setenv("LIGHTLLAMA_SAMPLER_HEAP","1");got:=rankSamplerProbs(probs,3)
  if !reflect.DeepEqual(got,want){t.Fatal("NaN fallback changed")}
 }
 logits:=make([]float32,4096)
 for i:=range logits{logits[i]=float32(r.Intn(100))/10}
 cfg:=defaultSampler()
 for seed:=int64(0);seed<20;seed++{
  t.Setenv("LIGHTLLAMA_SAMPLER_HEAP","0");want:=sampleLogits(logits,cfg,[]int{1,2,2},rand.New(rand.NewSource(seed)))
  t.Setenv("LIGHTLLAMA_SAMPLER_HEAP","1");got:=sampleLogits(logits,cfg,[]int{1,2,2},rand.New(rand.NewSource(seed)))
  if got!=want{t.Fatal("seeded sample changed")}
 }
}

func BenchmarkSamplerRank150k(b *testing.B){
 r:=rand.New(rand.NewSource(42));probs:=make([]float32,150000)
 for i:=range probs{probs[i]=r.Float32()}
 for _,mode:=range []string{"0","1"}{
  b.Run(mode,func(b *testing.B){b.Setenv("LIGHTLLAMA_SAMPLER_HEAP",mode);b.ReportAllocs();b.ResetTimer();for i:=0;i<b.N;i++{rankSamplerProbs(probs,40)}})
 }
}
