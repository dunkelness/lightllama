// LightLlama CUDA kernels. Compiled at runtime from this embedded
// source via NVRTC by the linux+cgo binding (gpu_cuda_linux.go); the
// end user needs the NVIDIA driver + libnvrtc, no toolkit build step.
// One block (256 threads) per matvec row / RMSNorm / Softmax;
// SiLU-mul is elementwise over blocks.
//
// ABI: (const unsigned char* A, const float* B, float* out, LLParams)
// A = weights/gate raw bytes, B = x/up.
// layout: rows@0 cols@4 blocks_per_row@8 op@12 eps@16 scale@20 row_stride_bytes@24 x_stride@28 out_stride@32 flags@36 reserved0@40 reserved1@44

struct LLParams {
    unsigned int rows, cols, blocks_per_row, op;
    float eps, scale;
    unsigned int row_stride_bytes, x_stride, out_stride, flags;
    unsigned int reserved0, reserved1;
};

__device__ static float ll_f16(const unsigned char *p) {
    unsigned int h = (unsigned int)p[0] | ((unsigned int)p[1] << 8);
    float sign = (h & 0x8000u) ? -1.0f : 1.0f;
    unsigned int exp = (h >> 10) & 0x1fu;
    float frac = (float)(h & 0x3ffu);
    if (exp == 0u) return sign * frac * (1.0f / 16777216.0f);
    if (exp == 31u) return frac == 0.0f ? sign * __int_as_float(0x7f800000)
                                        : __int_as_float(0x7fc00000);
    return sign * (1.0f + frac / 1024.0f) * exp2f((float)((int)exp - 15));
}

__device__ static void ll_scale_min_k4(unsigned int j,
                                       const unsigned char *scales,
                                       unsigned int &sc, unsigned int &mn) {
    if (j < 4u) {
        sc = (unsigned int)scales[j] & 63u;
        mn = (unsigned int)scales[j + 4u] & 63u;
    } else {
        sc = ((unsigned int)scales[j + 4u] & 0x0fu) |
             (((unsigned int)scales[j - 4u] >> 6) << 4);
        mn = ((unsigned int)scales[j + 4u] >> 4) |
             (((unsigned int)scales[j] >> 6) << 4);
    }
}

__device__ static float ll_value_q4_k(const unsigned char *blk, unsigned int i) {
    float d = ll_f16(blk);
    float dmin = ll_f16(blk + 2);
    const unsigned char *scales = blk + 4;
    const unsigned char *qs = blk + 16;
    unsigned int g = i / 64u, w = i % 64u, sub, nib;
    if (w < 32u) { sub = 2u * g;      nib = (unsigned int)qs[g * 32u + w] & 0x0fu; }
    else         { sub = 2u * g + 1u; nib = (unsigned int)qs[g * 32u + w - 32u] >> 4; }
    unsigned int sc, mn;
    ll_scale_min_k4(sub, scales, sc, mn);
    return d * (float)sc * (float)nib - dmin * (float)mn;
}

__device__ static float ll_value_q6_k(const unsigned char *blk, unsigned int i) {
    const unsigned char *ql = blk;
    const unsigned char *qh = blk + 128;
    const unsigned char *scales = blk + 192;
    float d = ll_f16(blk + 208);
    unsigned int half = i / 128u, rem = i % 128u, quad = rem / 32u, l = rem % 32u;
    unsigned int ql_idx = half * 64u + (quad % 2u) * 32u + l;
    unsigned int qh_byte = (unsigned int)qh[half * 32u + l];
    unsigned int q;
    if (quad == 0u)      q = ((unsigned int)ql[ql_idx] & 0x0fu) | ((qh_byte & 0x03u) << 4);
    else if (quad == 1u) q = ((unsigned int)ql[ql_idx] & 0x0fu) | (((qh_byte >> 2) & 0x03u) << 4);
    else if (quad == 2u) q = ((unsigned int)ql[ql_idx] >> 4)    | (((qh_byte >> 4) & 0x03u) << 4);
    else                 q = ((unsigned int)ql[ql_idx] >> 4)    | (((qh_byte >> 6) & 0x03u) << 4);
    int scale = (int)(signed char)scales[half * 8u + l / 16u + quad * 2u];
    return d * (float)scale * (float)((int)q - 32);
}

__device__ static float ll_reduce_sum(float v) {
    __shared__ float red[256];
    unsigned int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    return red[0];
}

#define LL_ROW (blockIdx.y * gridDim.x + blockIdx.x)

extern "C" __global__ void ll_matvec_f32(const unsigned char *a,
                                         const float *b, float *out,
                                         LLParams p) {
    unsigned int row = LL_ROW;
    if (row >= p.rows) return;
    const float *w = (const float *)a + (size_t)row * p.cols;
    float acc = 0.0f;
    for (unsigned int c = threadIdx.x; c < p.cols; c += 256u)
        acc += w[c] * b[c];
    float total = ll_reduce_sum(acc);
    if (threadIdx.x == 0u) out[row] = total;
}

extern "C" __global__ void ll_matvec_q8_0(const unsigned char *a,
                                          const float *b, float *out,
                                          LLParams p) {
    unsigned int row = LL_ROW;
    if (row >= p.rows) return;
    const unsigned char *rowp = a + (size_t)row * p.row_stride_bytes;
    float acc = 0.0f;
    for (unsigned int c = threadIdx.x; c < p.cols; c += 256u) {
        const unsigned char *blk = rowp + (c / 32u) * 34u;
        float v = ll_f16(blk) * (float)(int)(signed char)blk[2u + (c % 32u)];
        acc += v * b[c];
    }
    float total = ll_reduce_sum(acc);
    if (threadIdx.x == 0u) out[row] = total;
}

extern "C" __global__ void ll_matvec_q4_k(const unsigned char *a,
                                          const float *b, float *out,
                                          LLParams p) {
    unsigned int row = LL_ROW;
    if (row >= p.rows) return;
    const unsigned char *rowp = a + (size_t)row * p.row_stride_bytes;
    float acc = 0.0f;
    for (unsigned int c = threadIdx.x; c < p.cols; c += 256u)
        acc += ll_value_q4_k(rowp + (c / 256u) * 144u, c % 256u) * b[c];
    float total = ll_reduce_sum(acc);
    if (threadIdx.x == 0u) out[row] = total;
}

extern "C" __global__ void ll_matvec_q6_k(const unsigned char *a,
                                          const float *b, float *out,
                                          LLParams p) {
    unsigned int row = LL_ROW;
    if (row >= p.rows) return;
    const unsigned char *rowp = a + (size_t)row * p.row_stride_bytes;
    float acc = 0.0f;
    for (unsigned int c = threadIdx.x; c < p.cols; c += 256u)
        acc += ll_value_q6_k(rowp + (c / 256u) * 210u, c % 256u) * b[c];
    float total = ll_reduce_sum(acc);
    if (threadIdx.x == 0u) out[row] = total;
}

extern "C" __global__ void ll_rmsnorm(const unsigned char *a,
                                      const float *b, float *out,
                                      LLParams p) {
    const float *w = (const float *)a;
    unsigned int n = p.rows;
    float ss = 0.0f;
    for (unsigned int i = threadIdx.x; i < n; i += 256u) ss += b[i] * b[i];
    float total = ll_reduce_sum(ss);
    float inv = rsqrtf(total / (float)n + p.eps);
    for (unsigned int i = threadIdx.x; i < n; i += 256u)
        out[i] = b[i] * inv * w[i];
}

extern "C" __global__ void ll_softmax(const unsigned char *a,
                                      const float *b, float *out,
                                      LLParams p) {
    (void)a;
    unsigned int n = p.rows;
    __shared__ float red[256];
    float mx = -__int_as_float(0x7f800000);
    for (unsigned int i = threadIdx.x; i < n; i += 256u)
        mx = fmaxf(mx, b[i] * p.scale);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x],
                                                       red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (unsigned int i = threadIdx.x; i < n; i += 256u) {
        float e = expf(b[i] * p.scale - mx);
        out[i] = e;
        sum += e;
    }
    float total = ll_reduce_sum(sum);
    float inv = 1.0f / total;
    for (unsigned int i = threadIdx.x; i < n; i += 256u) out[i] *= inv;
}

extern "C" __global__ void ll_silu_mul(const unsigned char *a,
                                       const float *b, float *out,
                                       LLParams p) {
    const float *gate = (const float *)a;
    unsigned int i = LL_ROW * 256u + threadIdx.x;
    if (i >= p.rows) return;
    float g = gate[i];
    out[i] = g / (1.0f + expf(-g)) * b[i];
}
