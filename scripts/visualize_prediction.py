import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return np.load(path, allow_pickle=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a destriping prediction and its intermediate outputs.")
    parser.add_argument("--input", type=Path, default=Path("data/real_test/hyperion_band_097_striped.npy"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hyperion"))
    parser.add_argument("--reference", type=Path, help="Optional comparison image (may not be clean ground truth).")
    parser.add_argument("--orientation", choices=("vertical", "horizontal"), default="vertical")
    args = parser.parse_args()

    image = load(args.input)
    corrected = load(args.output_dir / "corrected.npy")
    stripe = load(args.output_dir / "stripe_estimate.npy")
    mask = load(args.output_dir / "detection_mask.npy")
    reference = load(args.reference) if args.reference else None
    arrays = [corrected, stripe, mask] + ([reference] if reference is not None else [])
    if image.ndim != 2 or any(array.shape != image.shape for array in arrays):
        raise ValueError("Input, prediction outputs, and optional reference must have matching 2D shapes.")

    low, high = np.percentile(image, [1, 99])
    stripe_limit = max(float(np.percentile(np.abs(stripe), 99.5)), 1e-8)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    panels = [
        (image, "Striped input", "gray", low, high),
        (corrected, "Model correction", "gray", low, high),
        (reference, "Reference (not verified ground truth)", "gray", low, high),
        (stripe, "Estimated stripe pattern", "coolwarm", -stripe_limit, stripe_limit),
        (mask, "Detected-pixel mask", "gray", 0, 1),
    ]
    for ax, (array, title, cmap, vmin, vmax) in zip(axes.flat, panels):
        if array is None:
            ax.set_visible(False)
            continue
        ax.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")

    line_axis = 0 if args.orientation == "vertical" else 1
    line_name = "column" if args.orientation == "vertical" else "row"
    axes[1, 2].plot(np.median(image, axis=line_axis), label="Input")
    axes[1, 2].plot(np.median(corrected, axis=line_axis), label="Corrected")
    axes[1, 2].set_title(f"Median value by {line_name}")
    axes[1, 2].legend()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "diagnostic.png"
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    print(f"Saved {destination}")
    print(f"Mask positive: {100 * np.mean(mask > 0):.1f}% of pixels")


if __name__ == "__main__":
    main()
