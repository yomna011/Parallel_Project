#ifndef COMMON_H
#define COMMON_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int width;
    int height;
    uint8_t *data;
} GrayImage;

typedef enum {
    KERNEL_GAUSSIAN,
    KERNEL_BOX
} KernelType;

GrayImage load_pgm(const char *path);
int save_pgm(const char *path, const GrayImage *img);
void free_image(GrayImage *img);
float *build_kernel(int ksize, KernelType type);
int max_abs_diff(const GrayImage *a, const GrayImage *b);

#ifdef __cplusplus
}
#endif

#endif
