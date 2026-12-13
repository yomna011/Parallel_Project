import csv
from pathlib import Path
import re
import subprocess


def parse_total_line(annotate_text: str) -> dict[str, str]:
    for line in annotate_text.splitlines():
        if "PROGRAM TOTALS" in line:
            nums = re.findall(r"[0-9][0-9,]*", line)
            if nums:
                return {
                    "ir": nums[0].replace(",", ""),
                    "i1mr": nums[1].replace(",", "") if len(nums) > 1 else "",
                    "ilmr": nums[2].replace(",", "") if len(nums) > 2 else "",
                    "dr": nums[3].replace(",", "") if len(nums) > 3 else "",
                    "d1mr": nums[4].replace(",", "") if len(nums) > 4 else "",
                    "dlmr": nums[5].replace(",", "") if len(nums) > 5 else "",
                }
    return {"ir": "", "i1mr": "", "ilmr": "", "dr": "", "d1mr": "", "dlmr": ""}


def main() -> None:
    build_dir = Path("build")
    prof_dir = Path("output/profiling")
    prof_dir.mkdir(parents=True, exist_ok=True)

    img_path = Path("images/img_06_2048_synth.pgm")
    if not img_path.exists():
        print("Missing images/img_06_2048_synth.pgm")
        return

    ksize, ktype = "7", "gauss"
    stem = f"{img_path.stem}_k{ksize}_{ktype}"

    cases = [
        ("V0_SEQ", 1, [str(build_dir / "v0_seq"), str(img_path), str(prof_dir / f"cg_v0_{stem}.pgm"), ksize, ktype]),
        ("V2_OMP_DYNAMIC", 4, [str(build_dir / "v2_openmp"), str(img_path), str(prof_dir / f"cg_v2_{stem}.pgm"), ksize, ktype, "4", "dynamic"]),
        ("V3_ISPC", 4, [str(build_dir / "v3_ispc"), str(img_path), str(prof_dir / f"cg_v3_{stem}.pgm"), ksize, ktype, "4"]),
    ]

    summary_rows = []

    for version, workers, target_cmd in cases:
        exe_path = Path(target_cmd[0])
        if not exe_path.exists():
            print(f"[SKIP] Missing binary: {exe_path}")
            continue

        cg_out_file = prof_dir / f"cachegrind_{version}_p{workers}_{stem}.out"
        ann_txt_file = prof_dir / f"cachegrind_{version}_p{workers}_{stem}.txt"

        subprocess.run(
            [
                "valgrind",
                "--tool=cachegrind",
                "--cache-sim=yes",
                f"--cachegrind-out-file={cg_out_file}",
                *target_cmd,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        ann_text = subprocess.check_output(
            ["cg_annotate", str(cg_out_file)],
            text=True,
        )
        ann_txt_file.write_text(ann_text)

        totals = parse_total_line(ann_text)
        row = {
            "version": version,
            "workers": workers,
            "target": stem,
            **totals,
        }
        summary_rows.append(row)
        print(
            f"{version:<16} (p={workers}) | Ir={row['ir'] or 'N/A'} | "
            f"D1mr={row['d1mr'] or 'N/A'} | DLmr={row['dlmr'] or 'N/A'}"
        )

    if summary_rows:
        csv_path = prof_dir / "cachegrind_summary.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["version", "workers", "target", "ir", "i1mr", "ilmr", "dr", "d1mr", "dlmr"]
            )
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSaved cachegrind summary to {csv_path.resolve()}")


if __name__ == "__main__":
    main()
