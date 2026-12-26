// LightLlama Metal compute kernels (MSL). Compiled at runtime from
// this embedded source by the darwin+cgo binding (gpu_metal_darwin.go);
// no metallib build step. One threadgroup (256 threads) per matvec
// row / RMSNorm / Softmax; SiLU-mul is elementwise over groups.
//
// Buffer ABI (all stacks): 0 = A (weights/gate, raw bytes),
// 1 = B (x/up, float), 2 = out (float), 3 = params.
// layout: rows@0 cols@4 blocks_per_row@8 op@12 eps@16 scale@20 row_stride_bytes@24 x_stride@28 out_stride@32 flags@36 reserved0@40 reserved1@44
#include <metal_stdlib>
using namespace metal;

struct LLParams {
    uint rows; uint cols; uint blocks_per_row; uint op;
    float eps; float scale;
    uint row_stride_bytes; uint x_stride; uint out_stride; uint flags;
    uint reserved0; uint reserved1;
};

static float ll_f16(device const uchar *p) {
    uint h = uint(p[0]) | (uint(p[1]) << 8);
    float sign = (h & 0x8000u) ? -1.0f : 1.0f;
    uint exp = (h >> 10) & 0x1fu;
    float frac = float(h & 0x3ffu);
    if (exp == 0u) return sign * frac * (1.0f / 16777216.0f);
    if (exp == 31u) return frac == 0.0f ? sign * INFINITY : NAN;
    return sign * (1.0f + frac / 1024.0f) * exp2(float(int(exp) - 15));
}

static void ll_scale_min_k4(uint j, device const uchar *scales,
                            thread uint &sc, thread uint &mn) {
    if (j < 4u) {
        sc = uint(scales[j]) & 63u;
        mn = uint(scales[j + 4u]) & 63u;
    } else {
        sc = (uint(scales[j + 4u]) & 0x0fu) | ((uint(scales[j - 4u]) >> 6) << 4);
        mn = (uint(scales[j + 4u]) >> 4) | ((uint(scales[j]) >> 6) << 4);
    }
}

// Value i (0..255) of a Q4_K block (144 bytes).
static float ll_value_q4_k(device const uchar *blk, uint i) {
    float d = ll_f16(blk);
    float dmin = ll_f16(blk + 2);
    device const uchar *scales = blk + 4;
    device const uchar *qs = blk + 16;
    uint g = i / 64u, w = i % 64u, sub, nib;
    if (w < 32u) { sub = 2u * g;      nib = uint(qs[g * 32u + w]) & 0x0fu; }
    else         { sub = 2u * g + 1u; nib = uint(qs[g * 32u + w - 32u]) >> 4; }
    uint sc, mn;
    ll_scale_min_k4(sub, scales, sc, mn);
    return d * float(sc) * float(nib) - dmin * float(mn);
}

// Value i (0..255) of a Q6_K block (210 bytes).
static float ll_value_q6_k(device const uchar *blk, uint i) {
    device const uchar *ql = blk;
    device const uchar *qh = blk + 128;
    device const uchar *scales = blk + 192;
    float d = ll_f16(blk + 208);
    uint half = i / 128u, rem = i % 128u, quad = rem / 32u, l = rem % 32u;
    uint ql_idx = half * 64u + (quad % 2u) * 32u + l;
    uint qh_byte = uint(qh[half * 32u + l]);
    uint q;
    if (quad == 0u)      q = (uint(ql[ql_idx]) & 0x0fu) | ((qh_byte & 0x03u) << 4);
    else if (quad == 1u) q = (uint(ql[ql_idx]) & 0x0fu) | (((qh_byte >> 2) & 0x03u) << 4);
    else if (quad == 2u) q = (uint(ql[ql_idx]) >> 4)    | (((qh_byte >> 4) & 0x03u) << 4);
    else                 q = (uint(ql[ql_idx]) >> 4)    | (((qh_byte >> 6) & 0x03u) << 4);
    int scale = int(char(scales[half * 8u + l / 16u + quad * 2u]));
    return d * float(scale) * float(int(q) - 32);
}

static float ll_reduce_sum(threadgroup float *red, uint tid, float v) {
    // Barrier before the write: softmax reuses `red` after reading
    // red[0] (the max); without it a fast thread could overwrite
    // red[0] while a slow thread has not read the max yet.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    red[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return red[0];
}

#define LL_MATVEC_ARGS                                                        \
    device const uchar *a [[buffer(0)]], device const float *b [[buffer(1)]], \
    device float *out [[buffer(2)]], constant LLParams &p [[buffer(3)]],     \
    uint tid [[thread_index_in_threadgroup]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]],                              \
    uint2 tpg [[threadgroups_per_grid]]

kernel void ll_matvec_f32(LL_MATVEC_ARGS) {
    uint row = tgid.y * tpg.x + tgid.x;
    if (row >= p.rows) return;
    device const float *w = reinterpret_cast<device const float *>(a) + ulong(row) * p.cols;
    float acc = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) acc += w[c] * b[c];
    threadgroup float red[256];
    float total = ll_reduce_sum(red, tid, acc);
    if (tid == 0u) out[row] = total;
}

kernel void ll_matvec_q8_0(LL_MATVEC_ARGS) {
    uint row = tgid.y * tpg.x + tgid.x;
    if (row >= p.rows) return;
    device const uchar *rowp = a + ulong(row) * p.row_stride_bytes;
    float acc = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        device const uchar *blk = rowp + (c / 32u) * 34u;
        float v = ll_f16(blk) * float(int(char(blk[2u + (c % 32u)])));
        acc += v * b[c];
    }
    threadgroup float red[256];
    float total = ll_reduce_sum(red, tid, acc);
    if (tid == 0u) out[row] = total;
}

kernel void ll_matvec_q4_k(LL_MATVEC_ARGS) {
    uint row = tgid.y * tpg.x + tgid.x;
    if (row >= p.rows) return;
    device const uchar *rowp = a + ulong(row) * p.row_stride_bytes;
    float acc = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        acc += ll_value_q4_k(rowp + (c / 256u) * 144u, c % 256u) * b[c];
    }
    threadgroup float red[256];
    float total = ll_reduce_sum(red, tid, acc);
    if (tid == 0u) out[row] = total;
}

kernel void ll_matvec_q6_k(LL_MATVEC_ARGS) {
    uint row = tgid.y * tpg.x + tgid.x;
    if (row >= p.rows) return;
    device const uchar *rowp = a + ulong(row) * p.row_stride_bytes;
    float acc = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        acc += ll_value_q6_k(rowp + (c / 256u) * 210u, c % 256u) * b[c];
    }
    threadgroup float red[256];
    float total = ll_reduce_sum(red, tid, acc);
    if (tid == 0u) out[row] = total;
}

kernel void ll_rmsnorm(device const uchar *a [[buffer(0)]],
                       device const float *b [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant LLParams &p [[buffer(3)]],
                       uint tid [[thread_index_in_threadgroup]]) {
    device const float *w = reinterpret_cast<device const float *>(a);
    uint n = p.rows;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) ss += b[i] * b[i];
    threadgroup float red[256];
    float total = ll_reduce_sum(red, tid, ss);
    float inv = rsqrt(total / float(n) + p.eps);
    for (uint i = tid; i < n; i += 256u) out[i] = b[i] * inv * w[i];
}

kernel void ll_softmax(device const uchar *a [[buffer(0)]],
                       device const float *b [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant LLParams &p [[buffer(3)]],
                       uint tid [[thread_index_in_threadgroup]]) {
    uint n = p.rows;
    float mx = -INFINITY;
    for (uint i = tid; i < n; i += 256u) mx = max(mx, b[i] * p.scale);
    threadgroup float red[256];
    red[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) red[tid] = max(red[tid], red[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mx = red[0];
    float sum = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float e = exp(b[i] * p.scale - mx);
        out[i] = e;
        sum += e;
    }
    float total = ll_reduce_sum(red, tid, sum);
    float inv = 1.0f / total;
    for (uint i = tid; i < n; i += 256u) out[i] *= inv;
}

kernel void ll_silu_mul(device const uchar *a [[buffer(0)]],
                        device const float *b [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant LLParams &p [[buffer(3)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 tgid [[threadgroup_position_in_grid]],
                        uint2 tpg [[threadgroups_per_grid]]) {
    device const float *gate = reinterpret_cast<device const float *>(a);
    uint group = tgid.y * tpg.x + tgid.x;
    uint i = group * 256u + tid;
    if (i >= p.rows) return;
    float g = gate[i];
    out[i] = g / (1.0f + exp(-g)) * b[i];
}
