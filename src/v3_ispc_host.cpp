#include "common.h"
#include "v3_ispc.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0] << " <in.pgm> <out.pgm> <ksize> <gauss|box> <tasks>\n";
        return 1;
    }
    int ksize = std::atoi(argv[3]);
    KernelType kt = (std::strcmp(argv[4], "box") == 0) ? KERNEL_BOX : KERNEL_GAUSSIAN;
    int num_threads = std::max(1, std::atoi(argv[5]));

    GrayImage img = load_pgm(argv[1]);
    GrayImage out = {
        img.width,
        img.height,
        static_cast<uint8_t *>(std::malloc(static_cast<size_t>(img.width) * img.height))
    };
    if (!out.data) {
        std::perror("malloc out");
        free_image(&img);
        return 1;
    }
    std::memcpy(out.data, img.data, static_cast<size_t>(img.width) * img.height);
    float *K = build_kernel(ksize, kt);

    int R = ksize / 2;
    int active_start = R;
    int active_end = img.height - R;
    int total_rows = (active_end > active_start) ? (active_end - active_start) : 0;

    auto t0 = std::chrono::steady_clock::now();

    if (total_rows > 0) {
        int chunk = (total_rows + num_threads - 1) / num_threads;
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(num_threads));

        for (int t = 0; t < num_threads; ++t) {
            int y0 = active_start + t * chunk;
            int y1 = std::min(y0 + chunk, active_end);
            if (y0 < y1) {
                threads.emplace_back([&, y0, y1]() {
                    ispc::ispc_convolve_rows(img.data, out.data, img.width, img.height,
                                             K, ksize, R, y0, y1);
                });
            }
        }
        for (auto &th : threads) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    save_pgm(argv[2], &out);
    std::cout << "V3_ISPC," << num_threads << "," << sec << "\n";

    std::free(K);
    free_image(&img);
    free_image(&out);
    return 0;
}
