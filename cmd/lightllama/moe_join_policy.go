package main
import ("sync";"time")

// Limit the speculative coalescing wait to routes where it saves commands.
// Sample again periodically because the SSD/CDN working set changes.
type moeJoinPolicy struct {
 mu sync.Mutex
 trials,wins,skip int
 wait time.Duration
}
func (p *moeJoinPolicy) allow()bool{
 p.mu.Lock();defer p.mu.Unlock()
 if p.skip>0{p.skip--;return false}
 return true
}
func (p *moeJoinPolicy) observe(wait time.Duration,win bool){
 p.mu.Lock();defer p.mu.Unlock()
 p.trials++;p.wait+=wait
 if win{p.wins++}
 if p.trials<32{return}
 // A saved command must plausibly pay for the coalescing delay. Do
 // not credit its compute time (both variants do the same arithmetic).
 if p.wins<8 || p.wait>time.Duration(p.wins)*250*time.Microsecond {p.skip=128}
 p.trials=0;p.wins=0;p.wait=0
}
