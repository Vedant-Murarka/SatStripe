import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def phase_profile(image, valid, window):
    profile = np.nanmedian(np.where(valid, image, np.nan), axis=1)
    finite = np.isfinite(profile)
    if finite.sum() < window:
        return None
    profile = np.interp(np.arange(profile.size), np.flatnonzero(finite), profile[finite])
    half = window // 2
    smooth = np.convolve(
        np.pad(profile, (half, half), mode="reflect"),
        np.ones(window) / window,
        mode="valid",
    )
    residual = profile - smooth
    phases = np.array([np.median(residual[p::10]) for p in range(10)])
    phases -= phases.mean()
    median = abs(float(np.nanmedian(np.where(valid, image, np.nan))))
    return phases / max(median, 1e-8) * 100


parser = argparse.ArgumentParser(
    description="Check whether the MODIS 10-row signature is consistent across swath tiles."
)
parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/modis_scenes"))
parser.add_argument("--predictions-dir", type=Path, default=Path("outputs/modis_new_scenes"))
parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/modis_new_scenes"))
parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase_consistency"))
parser.add_argument("--tiles", type=int, default=8)
parser.add_argument("--window", type=int, default=101)
args = parser.parse_args()

scene_dirs = sorted(
    path for path in args.processed_dir.glob("MOD021KM.*")
    if (path / "band30_normalized.npy").is_file()
)
if not scene_dirs:
    parser.error(f"No prepared MODIS scenes found in {args.processed_dir}")

args.output_dir.mkdir(parents=True, exist_ok=True)
rows = []
plot_rows = []
for scene_dir in scene_dirs:
    image = np.load(scene_dir / "band30_normalized.npy", allow_pickle=False)
    valid = np.load(scene_dir / "band30_valid_mask.npy", allow_pickle=False).astype(bool)
    prediction_dir = args.predictions_dir / scene_dir.name
    corrected_path = prediction_dir / "corrected.npy"
    baseline_path = prediction_dir / "phase_baseline_corrected.npy"
    if not baseline_path.is_file():
        baseline_path = args.baseline_dir / scene_dir.name / "phase_baseline_corrected.npy"
    if not corrected_path.is_file() or not baseline_path.is_file():
        print(f"Skipping {scene_dir.name}: missing CNN or phase-baseline prediction")
        continue
    corrected = np.load(corrected_path, allow_pickle=False)
    baseline = np.load(baseline_path, allow_pickle=False)
    scene_phases = phase_profile(image, valid, args.window)
    scene_tiles = []
    for tile in range(args.tiles):
        left = round(tile * image.shape[1] / args.tiles)
        right = round((tile + 1) * image.shape[1] / args.tiles)
        before = phase_profile(image[:, left:right], valid[:, left:right], args.window)
        after = phase_profile(corrected[:, left:right], valid[:, left:right], args.window)
        baseline_after = phase_profile(baseline[:, left:right], valid[:, left:right], args.window)
        if before is None or after is None or baseline_after is None:
            continue
        before_rms = float(np.sqrt(np.mean(before**2)))
        after_rms = float(np.sqrt(np.mean(after**2)))
        baseline_rms = float(np.sqrt(np.mean(baseline_after**2)))
        coherence = float(np.dot(before, scene_phases) / max(np.linalg.norm(before) * np.linalg.norm(scene_phases), 1e-8))
        rows.append({
            "scene": scene_dir.name,
            "tile": tile + 1,
            "sample_start": left,
            "sample_end": right,
            "input_phase_rms_pct": before_rms,
            "cnn_phase_rms_pct": after_rms,
            "cnn_phase_rms_reduction_pct": 100 * (before_rms - after_rms) / max(before_rms, 1e-8),
            "baseline_phase_rms_pct": baseline_rms,
            "baseline_phase_rms_reduction_pct": 100 * (before_rms - baseline_rms) / max(before_rms, 1e-8),
            "cnn_minus_baseline_rms_pct_points": after_rms - baseline_rms,
            "input_phase_coherence_with_scene": coherence,
        })
        scene_tiles.append((before, after, baseline_after))
    if scene_tiles:
        plot_rows.append((scene_dir.name, scene_tiles))

csv_path = args.output_dir / "phase_consistency_model_vs_baseline.csv"
with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

figure, axes = plt.subplots(len(plot_rows), 3, figsize=(16, 3.2 * len(plot_rows)), squeeze=False)
for row_index, (scene, tiles) in enumerate(plot_rows):
    for col, label in enumerate(("Input", "CNN corrected", "Phase baseline")):
        phases = np.stack([tile[col] for tile in tiles])
        image_plot = axes[row_index, col].imshow(
            phases, aspect="auto", cmap="coolwarm", vmin=-1.5, vmax=1.5,
            interpolation="nearest",
        )
        axes[row_index, col].set_title(f"{scene}\n{label}: phase residual by swath tile")
        axes[row_index, col].set_xlabel("Row phase (index mod 10)")
        axes[row_index, col].set_ylabel("Across-track tile")
        axes[row_index, col].set_xticks(range(10))
        axes[row_index, col].set_yticks(range(len(tiles)), range(1, len(tiles) + 1))
        figure.colorbar(image_plot, ax=axes[row_index, col], label="Residual (% of tile median)")
figure.tight_layout()
plot_path = args.output_dir / "phase_consistency_model_vs_baseline.png"
figure.savefig(plot_path, dpi=160)
plt.close(figure)

print(f"Saved {csv_path}")
print(f"Saved {plot_path}")
for scene, tiles in plot_rows:
    scene_rows = [row for row in rows if row["scene"] == scene]
    cnn_reduction = np.median([row["cnn_phase_rms_reduction_pct"] for row in scene_rows])
    baseline_reduction = np.median([row["baseline_phase_rms_reduction_pct"] for row in scene_rows])
    cnn_wins = sum(row["cnn_minus_baseline_rms_pct_points"] < 0 for row in scene_rows)
    coherence = np.median([row["input_phase_coherence_with_scene"] for row in scene_rows])
    print(
        f"{scene}: median tile reduction CNN={cnn_reduction:.1f}%, "
        f"baseline={baseline_reduction:.1f}%; CNN lower residual in {cnn_wins}/{len(scene_rows)} tiles; "
        f"pattern coherence={coherence:.2f}"
    )
print("Diagnostic only: consistent row variation is not proof of sensor striping or clean-reference accuracy.")
