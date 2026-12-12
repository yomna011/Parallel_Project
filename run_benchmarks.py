import csv
from pathlib import Path
import statistics
import subprocess
import numpy as np


def read_pgm_array(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        tokens = []
        while len(tokens) < 4:
            line = f.readline()
            if not line:
                break
            for part in line.split():
                if part.startswith(b"#"):
                    break
                tokens.append(part)
        w, h = int(tokens[1]), int(tokens[2])
        raw = f.read(w * h)
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w))


def parse_elapsed_sec(cmd: list[str]) -> float:
    out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
    return float(out.split(",")[-1])


def warmup_cmd(cmd: list[str], warmup_runs: int = 1) -> None:
    for _ in range(warmup_runs):
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def main() -> None:
    build_dir = Path("build")
    img_dir = Path("images")
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    # Visual check across all PGM images on 3x3 gauss
    all_pgms = sorted(img_dir.glob("*.pgm"))
    for p in all_pgms:
        subprocess.run(
            [
                str(build_dir / "v2_openmp"),
                str(p),
                str(out_dir / f"v2_{p.name}"),
                "3",
                "gauss",
                "4",
                "static",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    bench_images = [
        p
        for p in [
            img_dir / "img_01_512_checker.pgm",
            img_dir / "img_06_2048_synth.pgm",
            img_dir / "img_11_8192_synth.pgm",
        ]
        if p.exists()
    ]
    kernels = [("3", "gauss"), ("7", "gauss"), ("15", "gauss"), ("15", "box")]
    counts = [1, 2, 4, 8]
    reps = 5
    warmup_runs = 1

    rows = []

    for img_path in bench_images:
        arr_in = read_pgm_array(img_path)
        h, w = arr_in.shape
        mpixels = (h * w) / 1e6

        for ksize, ktype in kernels:
            ref_out = out_dir / f"ref_v0_{img_path.stem}_k{ksize}_{ktype}.pgm"

            # Build interleaved task list for this (image, kernel)
            tasks: list[tuple[str, int, list[str], Path]] = [
                (
                    "V0_SEQ",
                    1,
                    [str(build_dir / "v0_seq"), str(img_path), str(ref_out), ksize, ktype],
                    ref_out,
                ),
                (
                    "V1_AUTOPAR_NORESTRICT",
                    4,
                    [
                        str(build_dir / "v1_autopar_norestrict"),
                        str(img_path),
                        str(out_dir / f"V1_AUTOPAR_NORESTRICT_{img_path.stem}_k{ksize}_{ktype}.pgm"),
                        ksize,
                        ktype,
                    ],
                    out_dir / f"V1_AUTOPAR_NORESTRICT_{img_path.stem}_k{ksize}_{ktype}.pgm",
                ),
                (
                    "V1_AUTOPAR_RESTRICT",
                    4,
                    [
                        str(build_dir / "v1_autopar_restrict"),
                        str(img_path),
                        str(out_dir / f"V1_AUTOPAR_RESTRICT_{img_path.stem}_k{ksize}_{ktype}.pgm"),
                        ksize,
                        ktype,
                    ],
                    out_dir / f"V1_AUTOPAR_RESTRICT_{img_path.stem}_k{ksize}_{ktype}.pgm",
                ),
            ]

            for p in counts:
                for sched in ["static", "dynamic"]:
                    p_out = out_dir / f"V2_OMP_{sched}_p{p}_{img_path.stem}_k{ksize}_{ktype}.pgm"
                    tasks.append((
                        f"V2_OMP_{sched.upper()}",
                        p,
                        [
                            str(build_dir / "v2_openmp"),
                            str(img_path),
                            str(p_out),
                            ksize,
                            ktype,
                            str(p),
                            sched,
                        ],
                        p_out,
                    ))

                v3_out = out_dir / f"V3_ISPC_p{p}_{img_path.stem}_k{ksize}_{ktype}.pgm"
                tasks.append((
                    "V3_ISPC",
                    p,
                    [
                        str(build_dir / "v3_ispc"),
                        str(img_path),
                        str(v3_out),
                        ksize,
                        ktype,
                        str(p),
                    ],
                    v3_out,
                ))

                v4_out = out_dir / f"V4_PTHREADS_p{p}_{img_path.stem}_k{ksize}_{ktype}.pgm"
                tasks.append((
                    "V4_PTHREADS",
                    p,
                    [
                        str(build_dir / "v4_pthreads"),
                        str(img_path),
                        str(v4_out),
                        ksize,
                        ktype,
                        str(p),
                    ],
                    v4_out,
                ))

                v5_out = out_dir / f"V5_MPI_p{p}_{img_path.stem}_k{ksize}_{ktype}.pgm"
                tasks.append((
                    "V5_MPI",
                    p,
                    [
                        "mpirun",
                        "--oversubscribe",
                        "-np",
                        str(p),
                        str(build_dir / "v5_mpi"),
                        str(img_path),
                        str(v5_out),
                        ksize,
                        ktype,
                    ],
                    v5_out,
                ))

            # 1) Warm-up pass across all tasks
            for _, _, cmd, _ in tasks:
                warmup_cmd(cmd, warmup_runs=warmup_runs)

            # 2) Interleaved timed passes across all tasks
            timings: list[list[float]] = [[] for _ in tasks]
            for _ in range(reps):
                for idx, (_, _, cmd, _) in enumerate(tasks):
                    sec = parse_elapsed_sec(cmd)
                    timings[idx].append(sec)

            # Baseline V0_SEQ median time
            t0 = statistics.median(timings[0])
            ref_arr = read_pgm_array(ref_out)

            for idx, (version, workers, _, cand_path) in enumerate(tasks):
                t_med = statistics.median(timings[idx])
                cand_arr = read_pgm_array(cand_path)
                max_diff = int(
                    np.max(np.abs(ref_arr.astype(np.int16) - cand_arr.astype(np.int16)))
                )
                speedup = t0 / t_med if t_med > 0 else 0.0
                eff = speedup / workers if workers > 0 else 0.0
                tput = mpixels / t_med if t_med > 0 else 0.0

                rows.append({
                    "image": img_path.name,
                    "pixels": h * w,
                    "kernel": f"{ksize}x{ksize}_{ktype}",
                    "version": version,
                    "workers": workers,
                    "median_sec": f"{t_med:.6f}",
                    "speedup": f"{speedup:.4f}",
                    "efficiency": f"{eff:.4f}",
                    "mpixels_per_sec": f"{tput:.2f}",
                    "max_gray_diff": max_diff,
                })

            print(
                f"Completed {img_path.name} [{ksize}x{ksize} {ktype}] | "
                f"V0_SEQ median = {t0:.6f}s"
            )

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} benchmark rows to {csv_path.resolve()}")


if __name__ == "__main__":
    main()
