import argparse
import csv
from pathlib import Path

import numpy as np


def load(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    image = np.load(path, allow_pickle=False)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D single-band image: {path}")
    return image.astype(np.float64, copy=False)


def line_metrics(image: np.ndarray, window: int, orientation: str) -> tuple[float, float]:
    profile = np.median(image, axis=0 if orientation == "vertical" else 1)
    kernel = np.ones(window, dtype=np.float64) / window
    pad = window // 2
    smooth = np.convolve(np.pad(profile, (pad, pad), mode="reflect"), kernel, mode="valid")
    residual = profile - smooth
    return float(np.sqrt(np.mean(residual**2))), float(np.percentile(np.abs(residual), 95))


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure stripe-direction line variation before and after correction.")
    parser.add_argument("--input", type=Path, default=Path("data/real_test/hyperion_band_097_striped.npy"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hyperion"))
    parser.add_argument("--reference", type=Path, help="Optional comparison image; not assumed clean ground truth.")
    parser.add_argument("--window", type=int, default=15)
    parser.add_argument("--orientation", choices=("vertical", "horizontal"), default="vertical")
    args = parser.parse_args()
    if args.window < 3 or args.window % 2 == 0:
        parser.error("--window must be an odd integer of at least 3")

    images = {"input": load(args.input), "corrected": load(args.output_dir / "corrected.npy")}
    mask = load(args.output_dir / "detection_mask.npy")
    if args.reference:
        images["published_reference"] = load(args.reference)
    shape = images["input"].shape
    if any(image.shape != shape for image in images.values()) or mask.shape != shape:
        raise ValueError("All images and the detection mask must have matching shapes.")

    rows = []
    for name, image in images.items():
        rms, p95 = line_metrics(image, args.window, args.orientation)
        rows.append({"image": name, "line_profile_rms": rms, "line_profile_p95_abs": p95})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "stripe_metrics.csv"
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    before, after = rows[0]["line_profile_rms"], rows[1]["line_profile_rms"]
    reduction = 100 * (before - after) / before if before else 0.0
    print(f"Input {args.orientation} line-profile RMS:     {before:.6f}")
    print(f"Corrected {args.orientation} line-profile RMS: {after:.6f}")
    print(f"Change: {reduction:+.1f}% (positive means less measured {args.orientation} variation)")
    print(f"Mask positive: {100 * np.mean(mask > 0):.1f}% of pixels")
    print(f"Saved {destination}")
    print("These are image-based indicators, not a clean-reference accuracy score.")


if __name__ == "__main__":
    main()
