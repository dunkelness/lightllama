package main

import (
 "container/list"
 "sync"
 "sync/atomic"
)
var modelEmbeddingHits,modelPLEHits atomic.Int64
type exactModelRow[K comparable] struct { key K; row []float32 }
type modelExactRows[K comparable] struct {
 mu sync.Mutex
 entries map[K]*list.Element
 lru list.List
 budget,width,cost,bytes int
}
func newModelExactRows[K comparable](budget,width int)*modelExactRows[K]{
 return &modelExactRows[K]{entries:make(map[K]*list.Element),budget:budget,width:width,cost:width*4+128}
}
func(c *modelExactRows[K]) get(key K,load func(K)([]float32,error),hits *atomic.Int64)([]float32,error){
 c.mu.Lock()
 if nativeResources.level.Load()!=0 {
  clear(c.entries);c.lru.Init();c.bytes=0
  c.mu.Unlock();return load(key)
 }
 if e:=c.entries[key];e!=nil {
  c.lru.MoveToFront(e);row:=e.Value.(exactModelRow[K]).row;c.mu.Unlock()
  if hits!=nil{hits.Add(1)};return row,nil
 }
 c.mu.Unlock()
 row,err:=load(key)
 if err!=nil || c.width<=0 || len(row)!=c.width || c.cost>c.budget{return row,err}
 c.mu.Lock();defer c.mu.Unlock()
 if nativeResources.level.Load()!=0{return row,nil}
 if e:=c.entries[key];e!=nil {c.lru.MoveToFront(e);return e.Value.(exactModelRow[K]).row,nil}
 // Bounded clone avoids holding the entire raw/shard allocation.
 for c.bytes+c.cost>c.budget {
  e:=c.lru.Back();if e==nil{break}
  delete(c.entries,e.Value.(exactModelRow[K]).key);c.lru.Remove(e);c.bytes-=c.cost
 }
 if c.bytes+c.cost<=c.budget{
  row=append([]float32(nil),row...)
  c.entries[key]=c.lru.PushFront(exactModelRow[K]{key,row});c.bytes+=c.cost
 }
 return row,nil
}
