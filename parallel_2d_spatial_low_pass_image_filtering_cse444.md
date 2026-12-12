# Parallel 2D Spatial Low-Pass Image Filtering (CSE444)

A high-performance parallel computing study and implementation of **2D spatial low-pass image filtering** (Box and Gaussian convolution kernels) on grayscale PGM (`P5`) images. The project systematically evaluates sequential execution, compiler auto-parallelization, shared-memory multithreading, explicit SIMD vectorization, and distributed-memory message passing across multiple image resolutions (`512×512` up to `8192×8192`) and kernel sizes.

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Parallel Implementations](#-parallel-implementations)
- [Repository Structure](#-repository-structure)
- [Prerequisites & Build Instructions](#-prerequisites--build-instructions)
- [Usage & Benchmarking](#-usage--benchmarking)
- [Profiling & Compiler Diagnostics](#-profiling--compiler-diagnostics)
- [Performance Results](#-performance-results)
- [Sample Inputs & Outputs](#-sample-inputs--outputs)
- [Author](#-author)

---

## 🔍 Project Overview

2D spatial convolution applies a $K \times K$ filter kernel (with radius $R = \lfloor K / 2 \rfloor$) across every pixel $(x, y)$ of an $W \times H$ image:

$$I_{\text{out}}(x, y) = \sum_{k_y = -R}^{R} \sum_{k_x = -R}^{R} I_{\text{in}}(x + k_x,\, y + k_y) \cdot K(k_y + R,\, k_x + R)$$

* **Supported Filters:** Normalized **Box** filter (uniform smoothing) and **2D Gaussian** filter (weighted smoothing).
* **Boundary Handling:** Clamped/border-preserved pixel indexing for safe edge evaluation.
* **Image Format:** Binary Portable GrayMap (`PGM` / `P5`) for deterministic, low-overhead raw pixel I/O.

---

## ⚙️ Parallel Implementations

| Version | Binary | Paradigm / Technology | Description |
| :--- | :--- | :--- | :--- |
| **v0** | `v0_seq` | Sequential C11 (`-O2` / `-O3`) | Single-threaded baseline implementation for reference timing and profiling. |
| **v1a** | `v1_autopar_norestrict` | GCC Auto-Parallelization (`-ftree-parallelize-loops=4`) | Compiler-driven loop parallelization without pointer aliasing guarantees. |
| **v1b** | `v1_autopar_restrict` | GCC Auto-Parallelization + `restrict` | Adds C99/C11 `restrict` qualifiers to eliminate pointer aliasing barriers. |
| **v2** | `v2_openmp` | OpenMP (`-fopenmp`) | Shared-memory row-level parallelization across configurable thread counts. |
| **v3** | `v3_ispc` | Intel SPMD Program Compiler (`avx2-i32x8`) | Explicit 8-wide AVX2 SIMD lane vectorization combined with multi-core task launch. |
| **v4** | `v4_pthreads` | POSIX Threads (`-pthread`) | Manual static row-block decomposition with explicit thread lifecycle management. |
| **v5** | `v5_mpi` | MPI (`mpicc`) | Distributed-memory row-strip domain decomposition with halo exchange (`MPI_Scatterv` / `MPI_Gatherv`). |

---

## 📁 Repository Structure

```text
Parallel_Project/
├── Makefile                    # Builds all sequential, parallel, and profiling targets
├── run_benchmarks.py           # Automated benchmark runner across sizes, kernels, and workers
├── src/
│   ├── common.h / common.c     # PGM (P5) reader/writer & Box/Gaussian kernel generators
│   ├── v0_seq.c                # Sequential baseline
│   ├── v1_autopar.c            # GCC auto-parallelized version (with/without restrict)
│   ├── v2_openmp.c             # OpenMP shared-memory implementation
│   ├── v3_ispc.ispc            # ISPC SPMD/SIMD kernel (AVX2)
│   ├── v3_ispc_host.cpp        # C++ host driver for ISPC tasks
│   ├── v4_pthreads.c           # POSIX threads implementation
│   └── v5_mpi.c                # MPI distributed-memory implementation
├── images/                     # Benchmark test suite (512×512 to 8192×8192 PGM/PNG)
├── reports/
│   ├── optinfo.txt             # GCC loop & vectorization optimization diagnostics (-fopt-info)
│   └── profiling/
│       ├── gprof_flat.txt      # gprof flat profile & call graph
│       ├── perf_stat.txt       # OS-level perf counter summary
│       ├── perf_v0_seq.txt     # perf stat run on 2048×2048 Gaussian (15×15)
│       └── cachegrind_v0_seq.txt # Valgrind Cachegrind instruction & cache simulation
└── results/
    ├── results/
    │   ├── results.csv                         # Raw per-run execution timings
    │   ├── summary_by_size_kernel_workers.csv  # Aggregated speedup & throughput metrics
    │   ├── chart_scaling_workers.png           # Strong scaling across worker/thread counts
    │   ├── chart_speedup_by_size.png           # Speedup comparison across image resolutions
    │   └── chart_throughput_by_kernel.png      # Effective pixel throughput (MPixels/s)
    └── samples/
        └── input/              # Representative sample images (01: 512², 06: 2048², 11: 8192²)
```

---

## 🛠️ Prerequisites & Build Instructions

### Dependencies
* **Compiler Toolchain:** `gcc` / `g++` (C11/C++11 with OpenMP and Pthreads support)
* **MPI Implementation:** OpenMPI or MPICH (`mpicc`, `mpirun`)
* **SIMD Compiler:** Intel SPMD Program Compiler (`ispc`)
* **Profiling & Analysis (Optional):** `gprof`, `linux-tools` (`perf`), `valgrind` (`cachegrind`), Python 3 (`pandas`, `matplotlib`)

### Compilation
```bash
# Build all targets
make -j$(nproc)

# Or build individual targets
make build/v0_seq build/v2_openmp build/v4_pthreads build/v5_mpi
```

---

## 🚀 Usage & Benchmarking

### Running Individual Binaries
All executables follow a consistent CLI interface:
```bash
# Sequential / Auto-Par
./build/v0_seq <input.pgm> <output.pgm> <kernel_size> <gauss|box>

# OpenMP & Pthreads (with explicit thread count)
OMP_NUM_THREADS=8 ./build/v2_openmp images/img_06_2048_synth.pgm out_omp.pgm 15 gauss
./build/v4_pthreads images/img_06_2048_synth.pgm out_pth.pgm 15 gauss 8

# MPI (with explicit process count)
mpirun -np 4 ./build/v5_mpi images/img_06_2048_synth.pgm out_mpi.pgm 15 gauss
```

### Running the Full Benchmark Suite
```bash
python3 run_benchmarks.py
```

---

## 📊 Profiling & Compiler Diagnostics

To analyze hotspot distribution, memory behavior, and compiler auto-vectorization limits on `v0_seq` and `v1_autopar`, four complementary profiling methods were conducted (full logs available in `reports/`):

1. **Function-Level Hotspot Analysis (`gprof`):**
   * Under `-O3`, GCC inlines `convolve_seq` into `main`, attributing **100% of sampled compute time** to `main`, while disk I/O (`load_pgm`, `save_pgm`) and kernel generation (`build_kernel`) account for negligible overhead (`< 0.01s`).
2. **OS & Hardware Counter Profiling (`perf stat` on `2048×2048`, `15×15` Gaussian):**
   * **Execution Time:** `0.357s` kernel compute (`0.411s` total elapsed), `371.06 ms` `task-clock`, `1,101` minor page faults (buffer allocation), and `0` context switches / CPU migrations.
   * *Note on WSL2 Environment:* Virtualized Hyper-V kernels do not expose physical CPU Performance Monitoring Unit (PMU) counters (`cycles`, `cache-misses`), which report `<not supported>`.
3. **Instruction & Cache Profiling (`Valgrind Cachegrind` on `2048×2048`, `7×7` Gaussian):**
   * Recorded **`1,956,310,334` dynamic instructions (`I refs`)**, confirming the compute-bound nature of higher-order 2D spatial stencils.
4. **Compiler Optimization Remarks (`GCC -fopt-info`):**
   * GCC successfully parallelized the outer image row loop (`parallelizing outer loop 1` via `libgomp`) and vectorized 1D kernel normalization loops using 16-byte SIMD vectors.
   * Inner convolution loops were not auto-vectorized (`complicated access pattern`, `multiple nested loops`) due to strided 2D neighbor indexing and boundary clamping—motivating explicit SIMD vectorization (`v3_ispc`) and manual parallel decomposition (`v2_openmp`, `v4_pthreads`, `v5_mpi`).

---

## 📈 Performance Results

Benchmark datasets and generated visualizations are stored in `results/results/`:
* **`results.csv` & `summary_by_size_kernel_workers.csv`:** Complete timing, speedup, parallel efficiency, and MPixels/sec throughput across image sizes (`512×512` to `8192×8192`), kernel sizes (`3×3`, `7×7`, `15×15`), filter types (`box`, `gauss`), and worker counts (`1, 2, 4, 8`).
* **`chart_scaling_workers.png`:** Strong scaling behavior as thread/process count increases.
* **`chart_speedup_by_size.png`:** Impact of problem size ($W \times H$) on amortizing thread-creation and MPI halo-communication overhead.
* **`chart_throughput_by_kernel.png`:** Effective pixel processing rate across stencil radii.

---

## 🖼️ Sample Inputs & Outputs

Representative test images from the benchmark suite are included in `results/samples/`:
* **Image 01 (`512×512`):** High-frequency checkerboard pattern (`img_01_512_checker`) — highlights spatial aliasing suppression.
* **Image 06 (`2048×2048`):** Synthetic multi-frequency pattern (`img_06_2048_synth`) — primary workload for profiling and scaling analysis.
* **Image 11 (`8192×8192`):** Large-scale synthetic resolution (`img_11_8192_synth`) — evaluates memory bandwidth saturation and cache locality at scale.

---

## 👩‍💻 Author

**Yomna Osama Mostafa Emam**  
Computer and Artificial Intelligence Engineering — Ain Shams University  
Course: **CSE444 — Parallel Processing**