import csv
from pathlib import Path
import subprocess


def parse_gprof_flat(report_text: str) -> list[dict]:
    entries = []
    in_flat = False
    for line in report_text.splitlines():
        if line.strip().startswith("%   cumulative   self"):
            in_flat = True
            continue
        if in_flat:
            if not line.strip() or line.lstrip().startswith("Call graph"):
                break
            parts = line.split()
            if len(parts) >= 7:
                func_name = " ".join(parts[6:])
                entries.append({
                    "pct_time": parts[0],
                    "cumulative_sec": parts[1],
                    "self_sec": parts[2],
                    "calls": parts[3],
                    "self_ns_call": parts[4],
                    "total_ns_call": parts[5],
                    "function": func_name,
                })
    return entries


def main() -> None:
    build_dir = Path("build")
    pg_exe = build_dir / "v0_seq_pg"
    if not pg_exe.exists():
        subprocess.run(["make", "build/v0_seq_pg"], check=True)

    prof_dir = Path("output/profiling")
    prof_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        (Path("images/img_06_2048_synth.pgm"), "7", "gauss"),
        (Path("images/img_06_2048_synth.pgm"), "15", "gauss"),
    ]

    summary_rows = []

    for img_path, ksize, ktype in targets:
        if not img_path.exists():
            continue
        stem = f"{img_path.stem}_k{ksize}_{ktype}"
        out_pgm = prof_dir / f"gprof_{stem}.pgm"
        gmon_path = Path("gmon.out")
        if gmon_path.exists():
            gmon_path.unlink()

        subprocess.run(
            [str(pg_exe), str(img_path), str(out_pgm), ksize, ktype],
            check=True,
            stdout=subprocess.DEVNULL,
        )

        if not gmon_path.exists():
            print(f"[WARN] gmon.out was not generated for {stem}")
            continue

        gprof_out = subprocess.check_output(
            ["gprof", "-b", str(pg_exe), str(gmon_path)],
            text=True,
        )
        txt_path = prof_dir / f"gprof_{stem}.txt"
        txt_path.write_text(gprof_out)

        flat_entries = parse_gprof_flat(gprof_out)
        print(f"\n=== gprof top functions: {stem} ===")
        for item in flat_entries[:6]:
            print(
                f"  {item['pct_time']:>6}% | self={item['self_sec']:>8}s | "
                f"calls={item['calls']:>10} | {item['function']}"
            )
            summary_rows.append({
                "target": stem,
                "pct_time": item["pct_time"],
                "self_sec": item["self_sec"],
                "calls": item["calls"],
                "function": item["function"],
            })

    if summary_rows:
        csv_path = prof_dir / "gprof_summary.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["target", "pct_time", "self_sec", "calls", "function"]
            )
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSaved gprof reports & summary to {prof_dir.resolve()}")


if __name__ == "__main__":
    main()
