#include "common.h"
#include <math.h>
#include <string.h>
static int next_token(FILE *fp, char *buf, size_t size) {
    int c;
    while ((c = fgetc(fp)) != EOF) {
        if (c == '#') {
            while ((c = fgetc(fp)) != EOF && c != '\n') {}
        } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            continue;
        } else {
            ungetc(c, fp);
            break;
        }
    }
    if (fscanf(fp, "%255s", buf) == 1) {
        (void)size;
        return 1;
    }
    return 0;
}
GrayImage load_pgm(const char *path) {
    GrayImage img = {0, 0, NULL};
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror("fopen input PGM");
        exit(EXIT_FAILURE);
    }
    char tok[256];
    if (!next_token(fp, tok, sizeof(tok)) || strcmp(tok, "P5") != 0) {
        fprintf(stderr, "Unsupported PGM format in %s (expected P5)\n", path);
        exit(EXIT_FAILURE);
    }
    int w = 0, h = 0, maxval = 0;
    if (!next_token(fp, tok, sizeof(tok))) exit(EXIT_FAILURE);
    w = atoi(tok);
    if (!next_token(fp, tok, sizeof(tok))) exit(EXIT_FAILURE);
    h = atoi(tok);
    if (!next_token(fp, tok, sizeof(tok))) exit(EXIT_FAILURE);
    maxval = atoi(tok);
    fgetc(fp); /* consume single whitespace byte after maxval */
    if (w <= 0 || h <= 0 || maxval <= 0 || maxval > 255) {
        fprintf(stderr, "Invalid PGM header in %s\n", path);
        exit(EXIT_FAILURE);
    }
    img.width = w;
    img.height = h;
    img.data = (uint8_t *)malloc((size_t)w * (size_t)h);
    if (!img.data) {
        perror("malloc image");
        exit(EXIT_FAILURE);
    }
    size_t n = (size_t)w * (size_t)h;
    if (fread(img.data, 1, n, fp) != n) {
        perror("fread PGM pixels");
        exit(EXIT_FAILURE);
    }
    fclose(fp);
    return img;
}
int save_pgm(const char *path, const GrayImage *img) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        perror("fopen output PGM");
        return -1;
    }
    fprintf(fp, "P5\n%d %d\n255\n", img->width, img->height);
    size_t n = (size_t)img->width * (size_t)img->height;
    if (fwrite(img->data, 1, n, fp) != n) {
        perror("fwrite PGM pixels");
        fclose(fp);
        return -1;
    }
    fclose(fp);
    return 0;
}
void free_image(GrayImage *img) {
    free(img->data);
    img->data = NULL;
    img->width = 0;
    img->height = 0;
}
float *build_kernel(int ksize, KernelType type) {
    int r = ksize / 2;
    float *K = (float *)malloc((size_t)ksize * (size_t)ksize * sizeof(float));
    if (!K) {
        perror("malloc kernel");
        exit(EXIT_FAILURE);
    }
    double sum = 0.0;
    double sigma = (double)ksize / 6.0;
    double two_sig2 = 2.0 * sigma * sigma;
    for (int ky = -r; ky <= r; ++ky) {
        for (int kx = -r; kx <= r; ++kx) {
            double val = 1.0;
            if (type == KERNEL_GAUSSIAN) {
                val = exp(-((double)(kx * kx + ky * ky)) / two_sig2);
            }
            K[(ky + r) * ksize + (kx + r)] = (float)val;
            sum += val;
        }
    }
    for (int i = 0; i < ksize * ksize; ++i) {
        K[i] = (float)((double)K[i] / sum);
    }
    return K;
}
int max_abs_diff(const GrayImage *a, const GrayImage *b) {
    if (a->width != b->width || a->height != b->height) return 255;
    int max_d = 0;
    size_t n = (size_t)a->width * (size_t)a->height;
    for (size_t i = 0; i < n; ++i) {
        int d = abs((int)a->data[i] - (int)b->data[i]);
        if (d > max_d) max_d = d;
    }
    return max_d;
}
