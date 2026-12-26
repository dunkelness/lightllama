package main

// Shared LM-head row chunking: the ONE geometry prewarm and every
// decode path (generic arch, shard arch, qwen4exp, deepseek41) use,
// so a warmed chunk is always a chunk decode requests, for any GGUF.
//
// Why this file exists (Glimmer finding, 2026-12-25): Muse-Glimmer's
// GGUF pads tensor dims to 4 entries — output.weight is stored as
// [6656 202048 1 1] (IQ3_S, 577857280 bytes). Decode derived
// hidden/vocab through tensorIndex, which trims trailing 1 dims, and
// streamed the head as 198 row chunks of 1024 rows. Prewarm read the
// raw shard tensor, saw len(dims) != 2, fell back to one whole-tensor
// item and stored 577857280 bytes under a key decode never requests;
// the first token then re-downloaded the head chunk by chunk. The
// chunk size, the row ranges, the cache key and the padded-dims
// geometry now live here and nowhere else.

import "fmt"

// lmHeadChunkRows is the LM-head row-chunk size decode requests and
// prewarm warms. Cache keys embed start+count, so the two sides must
// never disagree; every call site passes this constant (or a
// chunkRows parameter defaulted to it), never a literal.
const lmHeadChunkRows = 1024

// matrixDims trims GGUF trailing-1 padding from a matrix shape,
// keeping at least 2 dims: [6656 202048 1 1] -> [6656 202048], and a
// vocab-1 head [hidden 1 1] -> [hidden 1] (still a matrix decode
// streams as one row chunk, not a whole-tensor fallback).
func matrixDims(dims []uint64) []uint64 {
	for len(dims) > 2 && dims[len(dims)-1] == 1 {
		dims = dims[:len(dims)-1]
	}
	return dims
}

// lmHeadGeometry derives (hidden, vocab, rowBytes) from a head
// tensor's own (possibly 1-padded) dims. ok=false when rows cannot be
// fetched independently — not a [hidden vocab] matrix after trimming,
// hidden not a whole number of quant blocks, or the row geometry
// does not tile the tensor exactly — in which case both sides fall
// back to the whole-tensor cache key (tensorRowFetcher's fallback),
// never to mismatched chunks.
func lmHeadGeometry(t TensorInfo) (hidden, vocab int, rowBytes int64, ok bool) {
	dims := matrixDims(t.Dims)
	if len(dims) != 2 {
		return 0, 0, 0, false
	}
	// Vocab/hidden beyond int32 cannot be a real head (logits alone
	// would exceed RAM); refusing keeps int conversions exact on
	// 32-bit builds too.
	const maxDim = 1<<31 - 1
	if dims[0] == 0 || dims[1] == 0 || dims[0] > maxDim || dims[1] > maxDim {
		return 0, 0, 0, false
	}
	hidden, vocab = int(dims[0]), int(dims[1])
	rowBytes, aligned := tensorRowBytes(t, hidden)
	if !aligned || rowBytes <= 0 {
		return 0, 0, 0, false
	}
	size := int64(tensorBytes(t))
	if size <= 0 || rowBytes > size/int64(vocab) || rowBytes*int64(vocab) != size {
		return 0, 0, 0, false
	}
	return hidden, vocab, rowBytes, true
}

// rowRange is one [start, start+count) slice of head rows.
type rowRange struct{ start, count int }

// lmHeadChunkRanges splits vocab rows into chunkRows-sized ranges
// (chunkRows <= 0 means lmHeadChunkRows). This is the exact sequence
// chunkedLMHead / chunkedLMHeadQuantized / ds41LMHead fetch, the
// warm loops prefetch and prewarm plans.
func lmHeadChunkRanges(vocab, chunkRows int) []rowRange {
	if chunkRows <= 0 {
		chunkRows = lmHeadChunkRows
	}
	if vocab <= 0 {
		return nil
	}
	ranges := make([]rowRange, 0, (vocab+chunkRows-1)/chunkRows)
	for start := 0; start < vocab; start += chunkRows {
		count := chunkRows
		if start+count > vocab {
			count = vocab - start
		}
		ranges = append(ranges, rowRange{start, count})
	}
	return ranges
}

// rowChunkCacheKey is the SSD cache key for a row range of a tensor,
// shared by the raw and dequantizing row fetchers and by prewarm
// items: identical inputs, identical key, whichever side stores it.
func rowChunkCacheKey(m Model, name string, start, count int, byteStart, length int64) string {
	return fmt.Sprintf("%s/%s:%s:rows:%d:%d:%d:%d",
		m.cacheID(), m.File, name, start, count, byteStart, length)
}

// lmHeadChunk is one planned head row chunk: where its rows live in
// the owning file and the cache key decode will request them under.
type lmHeadChunk struct {
	RowStart  int
	RowCount  int
	ByteStart int64 // byte offset inside the owning shard file
	Bytes     int64
	Key       string
}

// lmHeadChunks plans the row chunks of a head tensor at absOffset in
// model m's file. ok=false means lmHeadGeometry refused (see there):
// the caller keeps the whole-tensor item/key decode falls back to.
func lmHeadChunks(m Model, t TensorInfo, absOffset int64, chunkRows int) ([]lmHeadChunk, bool) {
	_, vocab, rowBytes, ok := lmHeadGeometry(t)
	if !ok {
		return nil, false
	}
	ranges := lmHeadChunkRanges(vocab, chunkRows)
	chunks := make([]lmHeadChunk, 0, len(ranges))
	for _, r := range ranges {
		byteStart := absOffset + int64(r.start)*rowBytes
		length := int64(r.count) * rowBytes
		chunks = append(chunks, lmHeadChunk{
			RowStart:  r.start,
			RowCount:  r.count,
			ByteStart: byteStart,
			Bytes:     length,
			Key:       rowChunkCacheKey(m, t.Name, r.start, r.count, byteStart, length),
		})
	}
	return chunks, true
}
