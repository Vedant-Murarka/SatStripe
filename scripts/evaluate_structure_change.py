import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def edge_metrics(image, corrected, valid, axis):
    if axis == 1:
        first, second = image[:, :-1], image[:, 1:]
        out_first, out_second = corrected[:, :-1], corrected[:, 1:]
        mask = valid[:, :-1] & valid[:, 1:]
    else:
        first, second = image[:-1, :], image[1:, :]
        out_first, out_second = corrected[:-1, :], corrected[1:, :]
        mask = valid[:-1, :] & valid[1:, :]
    before = (second - first)[mask].astype(np.float64)
    after = (out_second - out_first)[mask].astype(np.float64)
    correlation = float(np.corrcoef(before, after)[0, 1]) if before.size > 2 else float("nan")
    energy_ratio = float(np.sqrt(np.mean(after**2)) / max(np.sqrt(np.mean(before**2)), 1e-8))
    return correlation, energy_ratio


parser = argparse.ArgumentParser(
    description="Measure edge changes and visualize corrections without a clean reference."
)
parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/modis_scenes"))
parser.add_argument("--predictions-dir", type=Path, default=Path("outputs/modis_new_scenes"))
parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/modis_new_scenes"))
parser.add_argument("--output-dir", type=Path, default=Path("outputs/structure_change"))
parser.add_argument("--change-gain", type=float, default=5.0)
args = parser.parse_args()

scenes = sorted(
    path for path in args.processed_dir.glob("MOD021KM.*")
    if (path / "band30_normalized.npy").is_file()
)
if not scenes:
    parser.error(f"No prepared scenes found in {args.processed_dir}")

args.output_dir.mkdir(parents=True, exist_ok=True)
results = []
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
        raise ValueError(f"Image shape mismatch in {scene_dir.name}")

    outputs = {"cnn": cnn, "phase_baseline": baseline}
    display = np.where(valid, image, np.nan)
    changes = [np.where(valid, output - image, np.nan) for output in outputs.values()]
    comparison = np.where(valid, cnn - baseline, np.nan)
    change_limit = max(
        float(np.nanpercentile(np.abs(change), 99.5)) * args.change_gain
        for change in (*changes, comparison)
    )
    change_limit = max(change_limit, 0.01)

    for method, corrected in outputs.items():
        x_corr, x_ratio = edge_metrics(image, corrected, valid, axis=1)
        y_corr, y_ratio = edge_metrics(image, corrected, valid, axis=0)
        correction = (corrected - image)[valid]
        results.append({
            "scene": scene_dir.name,
            "method": method,
            "cross_track_edge_correlation": x_corr,
            "cross_track_edge_energy_ratio": x_ratio,
            "along_track_edge_correlation": y_corr,
            "along_track_edge_energy_ratio": y_ratio,
            "correction_rms_over_input_std": float(np.sqrt(np.mean(correction**2)) / max(float(np.std(image[valid])), 1e-8)),
            "correction_abs_p95": float(np.percentile(np.abs(correction), 95)),
        })

    figure, axes = plt.subplots(2, 3, figsize=(14, 9), constrained_layout=True)
    for axis, data, title in zip(
        axes[0], (display, np.where(valid, cnn, np.nan), np.where(valid, baseline, np.nan)),
        ("Input", "CNN corrected", "Phase baseline"),
    ):
        axis.imshow(data, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
        axis.axis("off")
    difference_panels = (
        (changes[0] * args.change_gain, f"{args.change_gain:g}× (CNN − input)"),
        (changes[1] * args.change_gain, f"{args.change_gain:g}× (baseline − input)"),
        (comparison * args.change_gain, f"{args.change_gain:g}× (CNN − baseline)"),
    )
    for axis, (data, title) in zip(axes[1], difference_panels):
        axis.imshow(data, cmap="RdBu_r", vmin=-change_limit, vmax=change_limit)
        axis.set_title(title)
        axis.set_xlabel("Sample")
        axis.set_ylabel("Along-track row")
    figure.suptitle(f"Structure-change diagnostic: {scene_dir.name}\nColor limits are shared; change maps are amplified")
    output_path = args.output_dir / f"{scene_dir.name}_structure_change.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

csv_path = args.output_dir / "structure_change_metrics.csv"
with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
print(f"Saved {csv_path}")
for row in results:
    print(
        f"{row['scene']} {row['method']}: "
        f"cross-track edge corr={row['cross_track_edge_correlation']:.3f}, "
        f"along-track edge corr={row['along_track_edge_correlation']:.3f}, "
        f"correction RMS/input std={row['correction_rms_over_input_std']:.3f}"
    )
print("No-reference structure diagnostics only; they do not measure correction accuracy.")
