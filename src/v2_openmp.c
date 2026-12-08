#include "common.h"
#include <omp.h>
#include <string.h>

static void convolve_omp(const uint8_t * restrict in, uint8_t * restrict out,
                         int W, int H, const float * restrict K, int ksize,
                         int num_threads, int use_dynamic) {
    int R = ksize / 2;
    if (use_dynamic) {
#pragma omp parallel for collapse(2) schedule(dynamic, 64) num_threads(num_threads)
        for (int y = R; y < H - R; ++y) {
            for (int x = R; x < W - R; ++x) {
                float s = 0.0f;
                for (int ky = -R; ky <= R; ++ky) {
                    const uint8_t *row_in = in + (y + ky) * W + x;
                    const float *row_k = K + (ky + R) * ksize + R;
                    for (int kx = -R; kx <= R; ++kx) {
                        s += (float)row_in[kx] * row_k[kx];
                    }
                }
                out[y * W + x] = (uint8_t)(s + 0.5f);
            }
        }
    } else {
#pragma omp parallel for collapse(2) schedule(static) num_threads(num_threads)
        for (int y = R; y < H - R; ++y) {
            for (int x = R; x < W - R; ++x) {
                float s = 0.0f;
                for (int ky = -R; ky <= R; ++ky) {
                    const uint8_t *row_in = in + (y + ky) * W + x;
                    const float *row_k = K + (ky + R) * ksize + R;
                    for (int kx = -R; kx <= R; ++kx) {
                        s += (float)row_in[kx] * row_k[kx];
                    }
                }
                out[y * W + x] = (uint8_t)(s + 0.5f);
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <in.pgm> <out.pgm> <ksize> <gauss|box> <threads> <static|dynamic>\n", argv[0]);
        return 1;
    }
    int ksize = atoi(argv[3]);
    KernelType kt = (strcmp(argv[4], "box") == 0) ? KERNEL_BOX : KERNEL_GAUSSIAN;
    int threads = atoi(argv[5]);
    int use_dynamic = (strcmp(argv[6], "dynamic") == 0) ? 1 : 0;
    GrayImage img = load_pgm(argv[1]);
    GrayImage out = {img.width, img.height, (uint8_t *)malloc((size_t)img.width * img.height)};
    float *K = build_kernel(ksize, kt);

    memcpy(out.data, img.data, (size_t)img.width * img.height);
    double t0 = omp_get_wtime();
    convolve_omp(img.data, out.data, img.width, img.height, K, ksize, threads, use_dynamic);
    double t1 = omp_get_wtime();

    save_pgm(argv[2], &out);
    printf("V2_OMP_%s,%d,%.6f\n", use_dynamic ? "DYN" : "STAT", threads, t1 - t0);
    free(K);
    free_image(&img);
    free_image(&out);
    return 0;
}
