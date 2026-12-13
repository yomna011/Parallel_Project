import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt


def load_results(csv_path: Path) -> list[dict]:
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    parsed = []
    for r in rows:
        parsed.append({
            "image": r["image"],
            "pixels": int(r["pixels"]),
            "kernel": r["kernel"],
            "version": r["version"],
            "workers": int(r["workers"]),
            "median_sec": float(r["median_sec"]),
            "speedup": float(r["speedup"]),
            "efficiency": float(r["efficiency"]),
            "mpixels_per_sec": float(r["mpixels_per_sec"]),
            "max_gray_diff": int(r["max_gray_diff"]),
        })
    return parsed


def write_summary_csv(rows: list[dict], out_csv: Path) -> None:
    # Summarize best speedup & median_sec per (image, kernel, version)
    best_by_key: dict[tuple[str, str, str], dict] = {}
    for r in rows:
        key = (r["image"], r["kernel"], r["version"])
        if key not in best_by_key or r["speedup"] > best_by_key[key]["speedup"]:
            best_by_key[key] = r

    fieldnames = [
        "image",
        "kernel",
        "version",
        "best_workers",
        "best_median_sec",
        "best_speedup",
        "best_mpixels_per_sec",
        "max_gray_diff",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(best_by_key.keys()):
            item = best_by_key[key]
            writer.writerow({
                "image": item["image"],
                "kernel": item["kernel"],
                "version": item["version"],
                "best_workers": item["workers"],
                "best_median_sec": f"{item['median_sec']:.6f}",
                "best_speedup": f"{item['speedup']:.4f}",
                "best_mpixels_per_sec": f"{item['mpixels_per_sec']:.2f}",
                "max_gray_diff": item["max_gray_diff"],
            })


def plot_scaling_for_kernel(
    rows: list[dict],
    img_name: str,
    kernel_name: str,
    charts_dir: Path,
) -> None:
    versions_order = [
        "V3_ISPC",
        "V2_OMP_DYNAMIC",
        "V2_OMP_STATIC",
        "V4_PTHREADS",
        "V5_MPI",
    ]
    worker_counts = [1, 2, 4, 8]

    series_spd: dict[str, list[float]] = defaultdict(list)
    series_tput: dict[str, list[float]] = defaultdict(list)

    lookup = {
        (r["version"], r["workers"]): r
        for r in rows
        if r["image"] == img_name and r["kernel"] == kernel_name
    }

    for v in versions_order:
        for p in worker_counts:
            rec = lookup.get((v, p))
            series_spd[v].append(rec["speedup"] if rec else 0.0)
            series_tput[v].append(rec["mpixels_per_sec"] if rec else 0.0)

    stem = f"{Path(img_name).stem}_{kernel_name}"

    # 1) Speedup vs Workers
    plt.figure(figsize=(8, 5))
    for v in versions_order:
        plt.plot(worker_counts, series_spd[v], marker="o", linewidth=2, label=v)
    plt.title(f"Speedup vs. Workers ({img_name} | {kernel_name})")
    plt.xlabel("Workers / Ranks")
    plt.ylabel("Speedup over V0_SEQ (-O3 -march=native)")
    plt.xticks(worker_counts)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / f"speedup_{stem}.png", dpi=180)
    plt.close()

    # 2) Throughput (MPix/s) vs Workers
    plt.figure(figsize=(8, 5))
    for v in versions_order:
        plt.plot(worker_counts, series_tput[v], marker="s", linewidth=2, label=v)
    plt.title(f"Throughput vs. Workers ({img_name} | {kernel_name})")
    plt.xlabel("Workers / Ranks")
    plt.ylabel("Throughput (MPixels/sec)")
    plt.xticks(worker_counts)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / f"throughput_{stem}.png", dpi=180)
    plt.close()


def main() -> None:
    results_csv = Path("output/results.csv")
    summary_csv = Path("output/summary_best.csv")
    charts_dir = Path("reports/charts")
    charts_dir.mkdir(parents=True, exist_ok=True)

    rows = load_results(results_csv)
    write_summary_csv(rows, summary_csv)

    for img_name in ["img_06_2048_synth.pgm", "img_11_8192_synth.pgm"]:
        for kernel_name in ["7x7_gauss", "15x15_gauss", "15x15_box"]:
            plot_scaling_for_kernel(rows, img_name, kernel_name, charts_dir)

    print(f"Saved summary CSV to: {summary_csv.resolve()}")
    print(f"Saved charts to: {charts_dir.resolve()}")


if __name__ == "__main__":
    main()
