# CSE444 Parallel Image Filtering (`V0` – `V5`)

Parallel and vectorized 2D separable image convolution/filtering implementations and benchmarking suite evaluated across multiple image resolutions (`512x512` to `8192x8192`), kernel sizes (`3x3`, `7x7`, `15x15`), and filter types (`box`, `gauss`).

## Implementations
* **`V0_SEQ` / `V0_FAST`**: Baseline sequential scalar implementation and compiler-optimized sequential baseline.
* **`V1_AUTOPAR` (`NORESTRICT` / `RESTRICT`)**: Compiler auto-parallelization variants.
* **`V2_OMP`**: OpenMP shared-memory parallelization (`static` and `dynamic` scheduling across `p1`, `p2`, `p4`, `p8`).
* **`V3_ISPC`**: Data-parallel SIMD vectorization using ISPC (AVX2) across task/thread counts (`p1`, `p2`, `p4`, `p8`).
* **`V4_PTHREADS`**: POSIX threads shared-memory implementation (`p1`, `p2`, `p4`, `p8`).
* **`V5_MPI`**: Distributed-memory MPI implementation (`p1`, `p2`, `p4`, `p8`).

## Repository Structure
* `Makefile`: Builds the sequential, auto-parallel, OpenMP, ISPC, Pthreads, and MPI executables.
* `run_benchmarks.py`: Executes interleaved benchmark runs with warm-up and median timing, logging results to `output/results.csv` and `output/summary_best.csv`.
* `generate_charts.py`: Generates speedup and throughput plots under `reports/charts/`.
* `profile_cachegrind.py` & `profile_gprof.py`: Automated profiling helpers for Valgrind/Cachegrind and gprof.
* `images/`: Input grayscale test images (`.pgm` / `.png`).
* `reports/charts/`: Speedup and throughput charts for `2048x2048` and `8192x8192` workloads.
* `reports/profiling/`: Cachegrind and profiling reports (`cachegrind_v0_seq.txt`, `cachegrind_v3_ispc.txt`, `interleaved_v0_vs_v0fast.txt`).
* `output/`: Benchmark CSV summaries (`results.csv`, `summary_best.csv`).

## Key Experimental & Profiling Highlights
* **Peak Speedup (`V3_ISPC`, 8 threads/tasks)**: Achieves **22.92x speedup** (`606.86 MPixels/s`) over `V0_SEQ` on `8192x8192` (`7x7_gauss`), outperforming `V5_MPI` (`4.64x`), `V4_PTHREADS` (`4.21x`), and `V2_OMP_STATIC` (`3.86x`).
* **Instruction Efficiency (`Cachegrind`)**: `V3_ISPC` reduces total instruction references (`Ir`) by **~5.2x** compared to `V0_SEQ` (`~1.64 instructions/tap` vs. `~8.52 instructions/tap` on `2048x2048` `7x7_gauss`), with **~99.3%** of compute time concentrated in `ispc_convolve_rows`.
