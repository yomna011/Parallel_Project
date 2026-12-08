# CSE444 Low-Pass Image Filter

Parallel Box and Gaussian low-pass filtering across Sequential, AutoPar, OpenMP, ISPC, Pthreads, and MPI.

## Build

Run `make clean && make` for benchmark binaries (`-O3`, no `-pg`), and `make build/v0_seq_pg` for `gprof` profiling.

## Profiling

- `gprof -b` on `build/v0_seq_pg` shows `main` (with inlined `convolve_seq` under `-O3`) dominating runtime over I/O and kernel setup.
- `perf stat` (`cycles`, `instructions`, `cache-references`, `cache-misses`) was checked on WSL2 (`kernel 6.6.87.2-microsoft`), where kernel-matched `linux-tools` packages are not installed.

## Benchmarks

Multi-worker runs (such as 8 workers on large images) show variance in WSL2; median times alongside min/max spread reflect true behavior.
