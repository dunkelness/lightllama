package main

import (
 "math"
 "sync"
 "testing"
)

func referenceSSMDeltaBeforeFusion(cfg ssmConfig, state *ssmState, q, k, v, beta, gate []float32) []float32 {
	S, Hk, Hv := cfg.StateSize, cfg.KeyHeads, cfg.ValueHeads
	out := make([]float32, Hv*S)
	scale := float32(1 / math.Sqrt(float64(S)))

	head := func(h int) {
		kh := h % Hk // modulo pairing, not h/(Hv/Hk): converter tiled heads this way
		qq := q[kh*S : (kh+1)*S]
		kk := k[kh*S : (kh+1)*S]
		vv := v[h*S : (h+1)*S]
		st := state.Delta[h*S*S : (h+1)*S*S]
		decay := float32(math.Exp(float64(gate[h])))
		if decay != 1 {
			for i := range st {
				st[i] *= decay
			}
		}
		// delta = beta * (v - S @ k), formed for all rows before the
		// rank-1 update so the update cannot feed back into itself.
		delta := make([]float32, S)
		for j := 0; j < S; j++ {
			row := st[j*S : (j+1)*S]
			var sk float32
			for i := 0; i < S; i++ {
				sk += row[i] * kk[i]
			}
			delta[j] = beta[h] * (vv[j] - sk)
		}
		for j := 0; j < S; j++ {
			row := st[j*S : (j+1)*S]
			d := delta[j]
			for i := 0; i < S; i++ {
				row[i] += d * kk[i]
			}
		}
		oo := out[h*S : (h+1)*S]
		for j := 0; j < S; j++ {
			row := st[j*S : (j+1)*S]
			var sum float32
			for i := 0; i < S; i++ {
				sum += row[i] * qq[i]
			}
			oo[j] = sum * scale
		}
	}

	workers := computeWorkers() // LIGHTLLAMA_WORKERS budget, not raw NumCPU
	if workers > Hv {
		workers = Hv
	}
	if workers <= 1 || Hv*S*S < 1<<15 {
		for h := 0; h < Hv; h++ {
			head(h)
		}
		return out
	}
	var wg sync.WaitGroup
	jobs := make(chan int, Hv)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for h := range jobs {
				head(h)
			}
		}()
	}
	for h := 0; h < Hv; h++ {
		jobs <- h
	}
	close(jobs)
	wg.Wait()
	return out
}


func TestQwen4SSMRowFusionExact(t *testing.T) {
 for _,size:=range []int{8,128} {
  cfg:=ssmConfig{StateSize:size,KeyHeads:2,ValueHeads:4}
  state:=&ssmState{Delta:make([]float32,4*size*size)}
  for i:=range state.Delta {state.Delta[i]=float32((i*37)%109-54)/99}
  ref:=&ssmState{Delta:append([]float32(nil),state.Delta...)}
  q,k,v:=make([]float32,2*size),make([]float32,2*size),make([]float32,4*size)
  for i:=range q {q[i]=float32((i*3)%19-9)/20;k[i]=float32((i*7)%29-14)/30}
  for i:=range v {v[i]=float32((i*11)%23-11)/30}
  beta:=[]float32{0.25,0.5,0.9,0.1}
  gate:=[]float32{0,-0.5,-1,-0.03}
  for step:=0;step<4;step++ {
   got:=ssmDeltaStep(cfg,state,q,k,v,beta,gate)
   want:=referenceSSMDeltaBeforeFusion(cfg,ref,q,k,v,beta,gate)
   for i,x:=range got {if math.Float32bits(x)!=math.Float32bits(want[i]){t.Fatalf("size=%d step=%d output[%d]=%g want %g",size,step,i,x,want[i])}}
   for i,x:=range state.Delta {if math.Float32bits(x)!=math.Float32bits(ref.Delta[i]){t.Fatalf("size=%d step=%d state[%d]=%g want %g",size,step,i,x,ref.Delta[i])}}
  }
 }
}
