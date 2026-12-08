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
def run_timed(cmd: list[str], reps: int = 5) -> float:
    # 1 warm-up run + 5 timed runs -> return median time in seconds
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    times = []
    for _ in range(reps):
        out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
        sec = float(out.split(",")[-1])
        times.append(sec)
    return statistics.median(times)
def main() -> None:
    build_dir = Path("build")
    img_dir = Path("images")
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    # Pick representative images for the benchmark matrix + run all 11 on 3x3 gauss for visual check
    all_pgms = sorted(img_dir.glob("*.pgm"))
    for p in all_pgms:
        subprocess.run(
            [str(build_dir / "v2_openmp"), str(p), str(out_dir / f"v2_{p.name}"), "3", "gauss", "4", "static"],
            check=True, stdout=subprocess.DEVNULL
        )
    bench_images = [
        p for p in [
            img_dir / "img_01_512_checker.pgm",
            img_dir / "img_06_2048_synth.pgm",
            img_dir / "img_11_8192_synth.pgm",
        ] if p.exists()
    ]
    kernels = [("3", "gauss"), ("7", "gauss"), ("15", "gauss"), ("15", "box")]
    counts = [1, 2, 4, 8]
    rows = []
    for img_path in bench_images:
        arr_in = read_pgm_array(img_path)
        h, w = arr_in.shape
        mpixels = (h * w) / 1e6
        for ksize, ktype in kernels:
            ref_out = out_dir / f"ref_v0_{img_path.stem}_k{ksize}_{ktype}.pgm"
            t0 = run_timed([str(build_dir / "v0_seq"), str(img_path), str(ref_out), ksize, ktype])
            ref_arr = read_pgm_array(ref_out)
            def record(version: str, workers: int, t_sec: float, cand_path: Path) -> None:
                cand_arr = read_pgm_array(cand_path)
                max_diff = int(np.max(np.abs(ref_arr.astype(np.int16) - cand_arr.astype(np.int16))))
                speedup = t0 / t_sec if t_sec > 0 else 0.0
                eff = speedup / workers if workers > 0 else 0.0
                tput = mpixels / t_sec if t_sec > 0 else 0.0
                rows.append({
                    "image": img_path.name,
                    "pixels": h * w,
                    "kernel": f"{ksize}x{ksize}_{ktype}",
                    "version": version,
                    "workers": workers,
                    "median_sec": f"{t_sec:.6f}",
                    "speedup": f"{speedup:.4f}",
                    "efficiency": f"{eff:.4f}",
                    "mpixels_per_sec": f"{tput:.2f}",
                    "max_gray_diff": max_diff,
                })
            record("V0_SEQ", 1, t0, ref_out)
            # V1 without and with restrict
            for tag, exe in [("V1_AUTOPAR_NORESTRICT", "v1_autopar_norestrict"),
                              ("V1_AUTOPAR_RESTRICT", "v1_autopar_restrict")]:
                p_out = out_dir / f"{tag}_{img_path.stem}_k{ksize}_{ktype}.pgm"
                t_v1 = run_timed([str(build_dir / exe), str(img_path), str(p_out), ksize, ktype])
                record(tag, 4, t_v1, p_out)
            for p in counts:
                # V2 OpenMP static & dynamic
                for sched in ["static", "dynamic"]:
                    p_out = out_dir / f"V2_OMP_{sched}_p{p}_{img_path.stem}_k{ksize}_{ktype}.pgm"
                    t_v2 = run_timed([
                        str(build_dir / "v2_openmp"), str(img_path), str(p_out),
                        ksize, ktype, str(p), sched
                    ])
                    record(f"V2_OMP_{sched.upper()}", p, t_v2, p_out)
                # V3 ISPC
                p_out = out_dir / f"V3_ISPC_p{p}_{img_path.stem}_k{ksize}_{ktype}.pgm"
                t_v3 = run_timed([
                    str(build_dir / "v3_ispc"), str(img_path), str(p_out),
                    ksize, ktype, str(p)
                ])
                record("V3_ISPC", p, t_v3, p_out)
                # V4 Pthreads
                p_out = out_dir / f"V4_PTHREADS_p{p}_{img_path.stem}_k{ksize}_{ktype}.pgm"
                t_v4 = run_timed([
                    str(build_dir / "v4_pthreads"), str(img_path), str(p_out),
                    ksize, ktype, str(p)
                ])
                record("V4_PTHREADS", p, t_v4, p_out)
                # V5 MPI
                p_out = out_dir / f"V5_MPI_p{p}_{img_path.stem}_k{ksize}_{ktype}.pgm"
                t_v5 = run_timed([
                    "mpirun", "--oversubscribe", "-np", str(p),
                    str(build_dir / "v5_mpi"), str(img_path), str(p_out),
                    ksize, ktype
                ])
                record("V5_MPI", p, t_v5, p_out)
    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} benchmark rows to {csv_path.resolve()}")
if __name__ == "__main__":
    main()
