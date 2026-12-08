#define _POSIX_C_SOURCE 199309L
#include "common.h"
#include <pthread.h>
#include <string.h>
#include <time.h>
typedef struct {
    const uint8_t *in;
    uint8_t *out;
    int W;
    int H;
    const float *K;
    int ksize;
    int R;
    int y_start;
    int y_end;
} ThreadArg;
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static void *worker_fn(void *arg) {
    const ThreadArg *a = (const ThreadArg *)arg;
    for (int y = a->y_start; y < a->y_end; ++y) {
        for (int x = a->R; x < a->W - a->R; ++x) {
            float s = 0.0f;
            for (int ky = -a->R; ky <= a->R; ++ky) {
                for (int kx = -a->R; kx <= a->R; ++kx) {
                    s += (float)a->in[(y + ky) * a->W + (x + kx)] *
                         a->K[(ky + a->R) * a->ksize + (kx + a->R)];
                }
            }
            a->out[y * a->W + x] = (uint8_t)(s + 0.5f);
        }
    }
    return NULL;
}
int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <in.pgm> <out.pgm> <ksize> <gauss|box> <threads>\n", argv[0]);
        return 1;
    }
    int ksize = atoi(argv[3]);
    KernelType kt = (strcmp(argv[4], "box") == 0) ? KERNEL_BOX : KERNEL_GAUSSIAN;
    int num_threads = atoi(argv[5]);
    if (num_threads < 1) num_threads = 1;
    GrayImage img = load_pgm(argv[1]);
    GrayImage out = {img.width, img.height, (uint8_t *)malloc((size_t)img.width * img.height)};
    memcpy(out.data, img.data, (size_t)img.width * img.height);
    float *K = build_kernel(ksize, kt);
    int R = ksize / 2;
    int active_start = R;
    int active_end = img.height - R;
    int total_rows = (active_end > active_start) ? (active_end - active_start) : 0;
    pthread_t *tids = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    ThreadArg *args = (ThreadArg *)malloc((size_t)num_threads * sizeof(ThreadArg));
    double t0 = now_sec();
    int chunk = (total_rows + num_threads - 1) / num_threads;
    int created = 0;
    for (int t = 0; t < num_threads; ++t) {
        int y0 = active_start + t * chunk;
        int y1 = y0 + chunk;
        if (y1 > active_end) y1 = active_end;
        if (y0 >= y1) continue;
        args[created] = (ThreadArg){
            img.data, out.data, img.width, img.height, K, ksize, R, y0, y1
        };
        pthread_create(&tids[created], NULL, worker_fn, &args[created]);
        created++;
    }
    for (int t = 0; t < created; ++t) {
        pthread_join(tids[t], NULL);
    }
    double t1 = now_sec();
    save_pgm(argv[2], &out);
    printf("V4_PTHREADS,%d,%.6f\n", num_threads, t1 - t0);
    free(tids);
    free(args);
    free(K);
    free_image(&img);
    free_image(&out);
    return 0;
}
