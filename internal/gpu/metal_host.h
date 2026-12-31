#ifndef LIGHTLLAMA_METAL_HOST_H
#define LIGHTLLAMA_METAL_HOST_H

// C ABI between cgo and the Objective-C Metal implementation.
#include <stddef.h>

void *ll_metal_create(const char *source, const char *names_csv,
                             char *err, int cap);

void ll_metal_destroy(void *vh);

// Same input and shape, three resident matrices per expert.
int ll_metal_run_moe(void *vh, const unsigned long long *ids, int count,
    const char *gate_kernel, const char *up_kernel, const char *down_kernel,
    const unsigned char *params, unsigned int inter,
    const float *x, size_t x_count, float *out, size_t out_count,
    char *err, int cap);
int ll_metal_run_mixed_moe(void *vh,const unsigned long long *ids,int count,
    const char *kernels,const unsigned char *params,const unsigned int *inters,
    int separate,const float *x,size_t x_count,float *out,size_t out_count,char *err,int cap);
int ll_metal_run_hc(void *vh,const unsigned long long *ids,const char *kernels,
 const unsigned char *params,unsigned int down_rows,unsigned int rank,
 const float *x,size_t x_count,float *gate,size_t gate_count,float *inject,size_t inject_count,char *err,int cap);
int ll_metal_run_hc_multi(void *vh,const unsigned long long *ids,const char *kernels,
 const unsigned char *params,unsigned int down_rows,unsigned int rank,
 const float *x,size_t x_count,float *gate,size_t gate_count,float *inject,size_t inject_count,int count,char *err,int cap);
unsigned long long ll_metal_gpu_ns(void *vh);
void ll_metal_free_buffer(void *vh, unsigned long long buf_id);

int ll_metal_probe(char *name, int name_cap, char *err, int cap);

int ll_metal_run(void *vh, const char *kernel,
                        const unsigned char *a, size_t a_bytes,
                        const float *b, size_t b_count,
                        float *out, size_t out_count,
                        const unsigned char *params, int params_bytes,
                        unsigned int grid_x, unsigned int grid_y,
                        char *err, int cap);

int ll_metal_run_resident(void *vh, unsigned long long buf_id,
                                 const char *kernel,
                                 const float *b, size_t b_count,
                                 float *out, size_t out_count,
                                 const unsigned char *params, int params_bytes,
                                 unsigned int grid_x, unsigned int grid_y,
                                 char *err, int cap);

unsigned long long ll_metal_upload(void *vh,
                                          const unsigned char *a,
                                          size_t a_bytes,
                                          char *err, int cap);

/* Aligned shared host bytes, owned and pinned by Go until buffer release. */
unsigned long long ll_metal_upload_shared(void *vh, void *a, size_t padded_bytes);

/* Grouped launches: one synchronous command buffer, same weights as
 * ordinary resident matvec. Params are packed 48-byte records. */
int ll_metal_run_batch(void *vh, const char *kernel, int kernel_stride,
                       const unsigned long long *ids, const unsigned int *rows,
                       const unsigned char *params, int count,
                       const float *x, size_t x_count, float *out, size_t out_count,
                       char *err, int cap);

int ll_metal_run_projection_multi(void *vh,const char *kernels,
    const unsigned long long *ids,const unsigned int *rows,const unsigned char *params,
    int matrices,int positions,const float *x,size_t x_count,float *out,size_t out_count,char *err,int cap);

int ll_metal_run_ffn(void *vh,
                     unsigned long long gate_id, unsigned long long up_id,
                     unsigned long long down_id,
                     const char *gate_kernel, const char *up_kernel,
                     const char *down_kernel,
                     const unsigned char *params, unsigned int inter,
                     const float *x, size_t x_count, float *out, size_t out_count,
                     char *err, int cap);
int ll_metal_run_multi(void *vh, unsigned long long buffer_id, const char *kernel,
    const unsigned char *params, unsigned int rows, unsigned int cols, int count,
    const float *x, size_t x_count, float *out, size_t out_count, char *err, int cap);
int ll_metal_run_ffn_multi(void *vh, const unsigned long long *ids,
    const char *g,const char *u,const char *d,const unsigned char *params,
    unsigned int inter,unsigned int hidden,int count,const float *x,size_t x_count,
    float *out,size_t out_count,char *err,int cap);
#endif
