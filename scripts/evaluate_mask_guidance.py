import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def phase_rms(image, valid, window=101):
    profile = np.nanmedian(np.where(valid, image, np.nan), axis=1)
    finite = np.isfinite(profile)
    profile = np.interp(np.arange(profile.size), np.flatnonzero(finite), profile[finite])
    half = window // 2
    smooth = np.convolve(np.pad(profile, (half, half), mode="reflect"), np.ones(window) / window, mode="valid")
    residual = profile - smooth
    phases = np.array([np.median(residual[p::10]) for p in range(10)])
    phases -= phases.mean()
    median = abs(float(np.nanmedian(np.where(valid, image, np.nan))))
    return float(np.sqrt(np.mean(phases**2)) / max(median, 1e-8) * 100)


def tile_phase_rms(image, valid, tiles=8):
    values = []
    for tile in range(tiles):
        left = round(tile * image.shape[1] / tiles)
        right = round((tile + 1) * image.shape[1] / tiles)
        values.append(phase_rms(image[:, left:right], valid[:, left:right]))
    return float(np.median(values))


def edge_correlation(image, corrected, valid, axis):
    before = np.diff(image, axis=axis)
    after = np.diff(corrected, axis=axis)
    mask = (valid[:-1, :] & valid[1:, :]) if axis == 0 else (valid[:, :-1] & valid[:, 1:])
    return float(np.corrcoef(before[mask], after[mask])[0, 1])


parser = argparse.ArgumentParser(description="Evaluate confidence-mask gating for the CNN stripe correction.")
parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/modis_scenes"))
parser.add_argument("--predictions-dir", type=Path, default=Path("outputs/modis_new_scenes"))
parser.add_argument("--output-dir", type=Path, default=Path("outputs/mask_guidance"))
parser.add_argument("--tiles", type=int, default=8)
args = parser.parse_args()

scenes = sorted(
    path for path in args.processed_dir.glob("MOD021KM.*")
    if (path / "band30_normalized.npy").is_file()
)
if not scenes:
    parser.error(f"No prepared scenes found in {args.processed_dir}")

args.output_dir.mkdir(parents=True, exist_ok=True)
rows = []
for scene_dir in scenes:
    image = np.load(scene_dir / "band30_normalized.npy", allow_pickle=False)
    valid = np.load(scene_dir / "band30_valid_mask.npy", allow_pickle=False).astype(bool)
    pred_dir = args.predictions_dir / scene_dir.name
    stripe = np.load(pred_dir / "stripe_estimate.npy", allow_pickle=False)
    mask = np.load(pred_dir / "detection_mask.npy", allow_pickle=False).astype(bool)
    baseline = np.load(pred_dir / "phase_baseline_corrected.npy", allow_pickle=False)
    if any(array.shape != image.shape for array in (stripe, mask, baseline)):
        raise ValueError(f"Array shape mismatch in {scene_dir.name}")

    candidates = {
        "cnn_full": image - stripe,
        "cnn_half": image - 0.5 * stripe,
        "cnn_masked": image - stripe * mask,
        "cnn_masked_half": image - 0.5 * stripe * mask,
        "phase_baseline": baseline,
    }
    input_global = phase_rms(image, valid)
    input_tile = tile_phase_rms(image, valid, args.tiles)
    input_std = float(np.std(image[valid]))
    scene_output_dir = args.output_dir / scene_dir.name
    scene_output_dir.mkdir(parents=True, exist_ok=True)
    for name, corrected in candidates.items():
        np.save(scene_output_dir / f"{name}.npy", corrected.astype(np.float32))
        correction = (corrected - image)[valid]
        output_global = phase_rms(corrected, valid)
        output_tile = tile_phase_rms(corrected, valid, args.tiles)
        rows.append({
            "scene": scene_dir.name,
            "method": name,
            "mask_coverage_pct": float(mask[valid].mean() * 100),
            "global_phase_reduction_pct": 100 * (input_global - output_global) / max(input_global, 1e-8),
            "median_tile_phase_reduction_pct": 100 * (input_tile - output_tile) / max(input_tile, 1e-8),
            "correction_rms_over_input_std": float(np.sqrt(np.mean(correction**2)) / max(input_std, 1e-8)),
            "cross_track_edge_correlation": edge_correlation(image, corrected, valid, axis=1),
            "along_track_edge_correlation": edge_correlation(image, corrected, valid, axis=0),
        })

    shown = ("Input", "CNN full", "CNN mask-gated ×0.5", "Phase baseline")
    arrays = (image, candidates["cnn_full"], candidates["cnn_masked_half"], baseline)
    figure, axes = plt.subplots(1, 4, figsize=(16, 7), constrained_layout=True)
    for axis, data, title in zip(axes, arrays, shown):
        axis.imshow(np.where(valid, data, np.nan), cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle(f"Mask-guided correction candidates: {scene_dir.name}")
    figure.savefig(scene_output_dir / "mask_guidance_comparison.png", dpi=150)
    plt.close(figure)

csv_path = args.output_dir / "mask_guidance_metrics.csv"
with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"Saved {csv_path}")
for row in rows:
    print(
        f"{row['scene']} {row['method']}: tile phase reduction="
        f"{row['median_tile_phase_reduction_pct']:.1f}%, "
        f"change/input std={row['correction_rms_over_input_std']:.3f}, "
        f"along-track edge corr={row['along_track_edge_correlation']:.3f}"
    )
print("Mask gating is an experimental variant; these proxy metrics do not verify clean image quality.")
