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
    smooth = np.convolve(
        np.pad(profile, (half, half), mode="reflect"), np.ones(window) / window, mode="valid"
    )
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
    if axis == 0:
        before = np.diff(image, axis=0)
        after = np.diff(corrected, axis=0)
        mask = valid[:-1, :] & valid[1:, :]
    else:
        before = np.diff(image, axis=1)
        after = np.diff(corrected, axis=1)
        mask = valid[:, :-1] & valid[:, 1:]
    return float(np.corrcoef(before[mask], after[mask])[0, 1])


parser = argparse.ArgumentParser(
    description="Sweep CNN correction strengths and compare to the 10-row phase baseline."
)
parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/modis_scenes"))
parser.add_argument("--predictions-dir", type=Path, default=Path("outputs/modis_new_scenes"))
parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/modis_new_scenes"))
parser.add_argument("--output-dir", type=Path, default=Path("outputs/strength_sweep"))
parser.add_argument("--strengths", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.75, 1.0])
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
    prediction_dir = args.predictions_dir / scene_dir.name
    cnn = np.load(prediction_dir / "corrected.npy", allow_pickle=False)
    baseline_path = prediction_dir / "phase_baseline_corrected.npy"
    if not baseline_path.is_file():
        baseline_path = args.baseline_dir / scene_dir.name / "phase_baseline_corrected.npy"
    baseline = np.load(baseline_path, allow_pickle=False)
    if image.shape != cnn.shape or image.shape != baseline.shape:
        raise ValueError(f"Array shape mismatch in {scene_dir.name}")

    input_global = phase_rms(image, valid)
    input_tile = tile_phase_rms(image, valid, args.tiles)
    methods = [(f"cnn_alpha_{strength:g}", image + strength * (cnn - image)) for strength in args.strengths]
    methods.append(("phase_baseline", baseline))
    input_std = float(np.std(image[valid]))
    for method, corrected in methods:
        correction = (corrected - image)[valid]
        output_global = phase_rms(corrected, valid)
        output_tile = tile_phase_rms(corrected, valid, args.tiles)
        rows.append({
            "scene": scene_dir.name,
            "method": method,
            "global_phase_rms_pct": output_global,
            "global_phase_reduction_pct": 100 * (input_global - output_global) / max(input_global, 1e-8),
            "median_tile_phase_rms_pct": output_tile,
            "median_tile_phase_reduction_pct": 100 * (input_tile - output_tile) / max(input_tile, 1e-8),
            "correction_rms_over_input_std": float(np.sqrt(np.mean(correction**2)) / max(input_std, 1e-8)),
            "cross_track_edge_correlation": edge_correlation(image, corrected, valid, axis=1),
            "along_track_edge_correlation": edge_correlation(image, corrected, valid, axis=0),
        })

csv_path = args.output_dir / "correction_strength_sweep.csv"
with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

figure, axes = plt.subplots(1, len(scenes), figsize=(5 * len(scenes), 4.5), squeeze=False)
for axis, scene_dir in zip(axes[0], scenes):
    scene_rows = [row for row in rows if row["scene"] == scene_dir.name]
    cnn_rows = [row for row in scene_rows if row["method"].startswith("cnn_alpha_")]
    baseline_row = next(row for row in scene_rows if row["method"] == "phase_baseline")
    for row in cnn_rows:
        alpha = row["method"].replace("cnn_alpha_", "")
        axis.scatter(row["correction_rms_over_input_std"], row["median_tile_phase_rms_pct"], s=55)
        axis.annotate(alpha, (row["correction_rms_over_input_std"], row["median_tile_phase_rms_pct"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axis.scatter(
        baseline_row["correction_rms_over_input_std"],
        baseline_row["median_tile_phase_rms_pct"],
        marker="*", s=180, color="black", label="Phase baseline",
    )
    axis.set_title(scene_dir.name.split(".")[1])
    axis.set_xlabel("Correction RMS / input standard deviation")
    axis.set_ylabel("Median tile 10-row phase RMS (%)")
    axis.grid(alpha=0.25)
    axis.legend()
figure.suptitle("Correction strength tradeoff (CNN labels are alpha values)")
figure.tight_layout()
plot_path = args.output_dir / "correction_strength_sweep.png"
figure.savefig(plot_path, dpi=160)
plt.close(figure)

print(f"Saved {csv_path}")
print(f"Saved {plot_path}")
for scene_dir in scenes:
    scene_rows = [row for row in rows if row["scene"] == scene_dir.name]
    print(scene_dir.name)
    for row in scene_rows:
        print(
            f"  {row['method']}: tile phase reduction={row['median_tile_phase_reduction_pct']:.1f}%, "
            f"change/input std={row['correction_rms_over_input_std']:.3f}, "
            f"along-track edge corr={row['along_track_edge_correlation']:.3f}"
        )
print("Proxy tradeoff only; no clean-reference score or best strength is inferred.")
