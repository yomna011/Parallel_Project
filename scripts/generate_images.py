from pathlib import Path
import numpy as np
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
def save_pgm_p5(path: Path, arr: np.ndarray) -> None:
    h, w = arr.shape
    with open(path, "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(arr.astype(np.uint8).tobytes())
def main() -> None:
    img_dir = Path("images")
    out_dir = Path("output")
    img_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    # Required benchmark sizes + extra distinct test patterns (11 images total)
    specs = [
        ("img_01_512_checker.pgm", 512, 512, "checker"),
        ("img_02_512_noise.pgm", 512, 512, "noise"),
        ("img_03_512_grad.pgm", 512, 512, "grad"),
        ("img_04_1024_rings.pgm", 1024, 1024, "rings"),
        ("img_05_1024_stripes.pgm", 1024, 1024, "stripes"),
        ("img_06_2048_synth.pgm", 2048, 2048, "mixed"),
        ("img_07_2048_noise.pgm", 2048, 2048, "noise"),
        ("img_08_2048_grid.pgm", 2048, 2048, "checker"),
        ("img_09_4096_grad.pgm", 4096, 4096, "grad"),
        ("img_10_4096_rings.pgm", 4096, 4096, "rings"),
        ("img_11_8192_synth.pgm", 8192, 8192, "mixed"),
    ]
    for fname, h, w, kind in specs:
        yy, xx = np.mgrid[0:h, 0:w]
        if kind == "checker":
            arr = (((xx // 32) + (yy // 32)) % 2) * 200 + 25
        elif kind == "noise":
            arr = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        elif kind == "grad":
            arr = ((xx * 255) // max(w - 1, 1)).astype(np.uint8)
        elif kind == "rings":
            dist = np.sqrt((xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2)
            arr = (127.5 + 127.5 * np.sin(dist / 24.0)).astype(np.uint8)
        else:
            base = ((xx * 180) // max(w - 1, 1) + (yy * 75) // max(h - 1, 1)) % 256
            noisy = rng.integers(-15, 16, size=(h, w))
            arr = np.clip(base.astype(np.int16) + noisy, 0, 255).astype(np.uint8)
        pgm_path = img_dir / fname
        save_pgm_p5(pgm_path, arr)
        if HAS_PIL:
            Image.fromarray(arr, mode="L").save(img_dir / pgm_path.with_suffix(".png").name)
    print(f"Generated {len(specs)} PGM test images in {img_dir.resolve()}")
if __name__ == "__main__":
    main()
