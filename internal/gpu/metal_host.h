#ifndef LIGHTLLAMA_METAL_HOST_H
#define LIGHTLLAMA_METAL_HOST_H

// C ABI between cgo and the Objective-C Metal implementation.
#include <stddef.h>

void *ll_metal_create(const char *source, const char *names_csv,
                             char *err, int cap);

void ll_metal_destroy(void *vh);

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

#endif
