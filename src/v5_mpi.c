#include "common.h"
#include <mpi.h>
#include <string.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc < 5) {
        if (rank == 0) {
            fprintf(stderr, "Usage: mpirun -np <P> %s <in.pgm> <out.pgm> <ksize> <gauss|box>\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }
    int ksize = atoi(argv[3]);
    KernelType kt = (strcmp(argv[4], "box") == 0) ? KERNEL_BOX : KERNEL_GAUSSIAN;
    int R = ksize / 2;
    GrayImage full_in = {0, 0, NULL};
    GrayImage full_out = {0, 0, NULL};
    int W = 0, H = 0;
    if (rank == 0) {
        full_in = load_pgm(argv[1]);
        W = full_in.width;
        H = full_in.height;
        full_out.width = W;
        full_out.height = H;
        full_out.data = (uint8_t *)malloc((size_t)W * (size_t)H);
        memcpy(full_out.data, full_in.data, (size_t)W * (size_t)H);
    }
    MPI_Bcast(&W, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&H, 1, MPI_INT, 0, MPI_COMM_WORLD);
    float *K = build_kernel(ksize, kt);
    int base_rows = H / size;
    int rem = H % size;
    int local_h = base_rows + (rank < rem ? 1 : 0);
    int y_global_start = rank * base_rows + (rank < rem ? rank : rem);
    int *sendcounts = NULL;
    int *displs = NULL;
    if (rank == 0) {
        sendcounts = (int *)malloc((size_t)size * sizeof(int));
        displs = (int *)malloc((size_t)size * sizeof(int));
        int offset = 0;
        for (int r = 0; r < size; ++r) {
            int rh = base_rows + (r < rem ? 1 : 0);
            sendcounts[r] = rh * W;
            displs[r] = offset * W;
            offset += rh;
        }
    }
    uint8_t *local_in = (uint8_t *)malloc((size_t)local_h * (size_t)W);
    uint8_t *local_out = (uint8_t *)malloc((size_t)local_h * (size_t)W);
    memset(local_out, 0, (size_t)local_h * (size_t)W);
    MPI_Scatterv(full_in.data, sendcounts, displs, MPI_UNSIGNED_CHAR,
                 local_in, local_h * W, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    uint8_t *top_halo = (uint8_t *)calloc((size_t)R * (size_t)W, 1);
    uint8_t *bot_halo = (uint8_t *)calloc((size_t)R * (size_t)W, 1);
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    int prev_rank = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int next_rank = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;
    int halo_bytes = R * W;
    if (halo_bytes > 0) {
        /* Exchange bottom halo upward to prev_rank, and receive top_halo from next_rank */
        uint8_t *send_up = (local_h >= R) ? local_in : local_in;
        uint8_t *send_dn = (local_h >= R) ? (local_in + (local_h - R) * W) : local_in;
        MPI_Sendrecv(send_dn, halo_bytes, MPI_UNSIGNED_CHAR, next_rank, 10,
                     top_halo, halo_bytes, MPI_UNSIGNED_CHAR, prev_rank, 10,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(send_up, halo_bytes, MPI_UNSIGNED_CHAR, prev_rank, 20,
                     bot_halo, halo_bytes, MPI_UNSIGNED_CHAR, next_rank, 20,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    for (int ly = 0; ly < local_h; ++ly) {
        int gy = y_global_start + ly;
        for (int x = 0; x < W; ++x) {
            if (gy < R || gy >= H - R || x < R || x >= W - R) {
                local_out[ly * W + x] = local_in[ly * W + x];
                continue;
            }
            float s = 0.0f;
            for (int ky = -R; ky <= R; ++ky) {
                int ny = ly + ky;
                for (int kx = -R; kx <= R; ++kx) {
                    int nx = x + kx;
                    uint8_t pv = 0;
                    if (ny < 0) {
                        int hrow = R + ny; /* 0 .. R-1 */
                        pv = (rank > 0) ? top_halo[hrow * W + nx] : 0;
                    } else if (ny >= local_h) {
                        int hrow = ny - local_h; /* 0 .. R-1 */
                        pv = (rank < size - 1) ? bot_halo[hrow * W + nx] : 0;
                    } else {
                        pv = local_in[ny * W + nx];
                    }
                    s += (float)pv * K[(ky + R) * ksize + (kx + R)];
                }
            }
            local_out[ly * W + x] = (uint8_t)(s + 0.5f);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    double max_t = 0.0;
    double local_dt = t1 - t0;
    MPI_Reduce(&local_dt, &max_t, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_out, local_h * W, MPI_UNSIGNED_CHAR,
                full_out.data, sendcounts, displs, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        save_pgm(argv[2], &full_out);
        printf("V5_MPI,%d,%.6f\n", size, max_t);
        free(sendcounts);
        free(displs);
        free_image(&full_in);
        free_image(&full_out);
    }
    free(K);
    free(local_in);
    free(local_out);
    free(top_halo);
    free(bot_halo);
    MPI_Finalize();
    return 0;
}
