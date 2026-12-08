#include "common.h"
#include <string.h>
#include <time.h>

#ifdef USE_RESTRICT
#define RESTRICT restrict
#else
#define RESTRICT
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void convolve_autopar(const uint8_t *RESTRICT in, uint8_t *RESTRICT out,
                               int W, int H, const float *RESTRICT K, int ksize) {
    int R = ksize / 2;
    for (int y = R; y < H - R; ++y) {
        for (int x = R; x < W - R; ++x) {
            float s = 0.0f;
            for (int ky = -R; ky <= R; ++ky) {
                for (int kx = -R; kx <= R; ++kx) {
                    s += (float)in[(y + ky) * W + (x + kx)] *
                         K[(ky + R) * ksize + (kx + R)];
                }
            }
            out[y * W + x] = (uint8_t)(s + 0.5f);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <in.pgm> <out.pgm> <ksize> <gauss|box>\n", argv[0]);
        return 1;
    }
    int ksize = atoi(argv[3]);
    KernelType kt = (strcmp(argv[4], "box") == 0) ? KERNEL_BOX : KERNEL_GAUSSIAN;
    GrayImage img = load_pgm(argv[1]);
    GrayImage out = {img.width, img.height, (uint8_t *)malloc((size_t)img.width * img.height)};
    float *K = build_kernel(ksize, kt);

    memcpy(out.data, img.data, (size_t)img.width * img.height);
    double t0 = now_sec();
    convolve_autopar(img.data, out.data, img.width, img.height, K, ksize);
    double t1 = now_sec();

    save_pgm(argv[2], &out);
#ifdef USE_RESTRICT
    printf("V1_AUTOPAR_RESTRICT,%.6f\n", t1 - t0);
#else
    printf("V1_AUTOPAR_NORESTRICT,%.6f\n", t1 - t0);
#endif
    free(K);
    free_image(&img);
    free_image(&out);
    return 0;
}
