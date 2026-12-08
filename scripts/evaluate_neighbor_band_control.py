import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pyhdf.SD import SD, SDC

from destriping.model import PeriodicProfileCNN


def read_band(path: Path, band: int):
    source = SD(str(path), SDC.READ)
    try:
        dataset = source.select("EV_1KM_Emissive")
        attributes = dataset.attributes()
        names = attributes["band_names"]
        if isinstance(names, bytes):
            names = names.decode("ascii")
        index = [name.strip() for name in names.split(",")].index(str(band))
        raw = np.asarray(dataset.get()[index], dtype=np.uint16)
        low, high = np.asarray(attributes.get("valid_range", [0, 32767])).astype(int)
        valid = (raw >= low) & (raw <= high)
        scale = np.asarray(attributes["radiance_scales"], dtype=np.float64)[index]
        offset = np.asarray(attributes["radiance_offsets"], dtype=np.float64)[index]
        radiance = np.full(raw.shape, np.nan, dtype=np.float32)
        radiance[valid] = scale * (raw[valid].astype(np.float64) - offset)
    finally:
        source.end()
    low, high = np.nanpercentile(radiance[valid], [1, 99])
    normalized = np.zeros(raw.shape, dtype=np.float32)
    normalized[valid] = np.clip((radiance[valid] - low) / max(high - low, 1e-8), 0, 1)
    return normalized, valid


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


def median_tile_phase_rms(image, valid, tiles=8):
    values = []
    for tile in range(tiles):
        left = round(tile * image.shape[1] / tiles)
        right = round((tile + 1) * image.shape[1] / tiles)
        values.append(phase_rms(image[:, left:right], valid[:, left:right]))
    return float(np.median(values))


def along_track_edge_correlation(image, corrected, valid):
    before = np.diff(image, axis=0)
    after = np.diff(corrected, axis=0)
    mask = valid[:-1, :] & valid[1:, :]
    return float(np.corrcoef(before[mask], after[mask])[0, 1])


parser = argparse.ArgumentParser(
    description="Run the period-constrained band-30 model on same-scene MODIS bands 29-31."
)
parser.add_argument("--input-dir", type=Path, default=Path("data/raw/modis_scenes"))
parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/destriping_periodic_profile.pt"))
parser.add_argument("--output-dir", type=Path, default=Path("outputs/neighbor_band_control"))
parser.add_argument("--tiles", type=int, default=8)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
model = PeriodicProfileCNN(period=checkpoint.get("period", 10)).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()
files = sorted(args.input_dir.glob("MOD021KM*.hdf"))
if not files:
    parser.error(f"No MOD021KM HDF files found in {args.input_dir}")

args.output_dir.mkdir(parents=True, exist_ok=True)
rows = []
for path in files:
    scene_dir = args.output_dir / path.stem
    scene_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for axis, band in zip(axes, (29, 30, 31)):
        image, valid = read_band(path, band)
        profile = np.nanmedian(np.where(valid, image, np.nan), axis=1).astype(np.float32)
        profile = np.interp(
            np.arange(profile.size), np.flatnonzero(np.isfinite(profile)), profile[np.isfinite(profile)]
        ).astype(np.float32)
        tensor = torch.from_numpy(profile[None, None]).to(device)
        with torch.inference_mode():
            stripe, _ = model(tensor)
        stripe = stripe[0, 0].cpu().numpy()
        corrected = image - stripe[:, None]
        input_global = phase_rms(image, valid)
        output_global = phase_rms(corrected, valid)
        input_tile = median_tile_phase_rms(image, valid, args.tiles)
        output_tile = median_tile_phase_rms(corrected, valid, args.tiles)
        correction = stripe[:, None]
        input_std = float(np.std(image[valid]))
        np.save(scene_dir / f"band{band}_corrected.npy", corrected)
        rows.append({
            "scene": path.name,
            "band": band,
            "input_phase_rms_pct": input_global,
            "corrected_phase_rms_pct": output_global,
            "global_phase_reduction_pct": 100 * (input_global - output_global) / max(input_global, 1e-8),
            "median_tile_phase_reduction_pct": 100 * (input_tile - output_tile) / max(input_tile, 1e-8),
            "correction_rms_over_input_std": float(np.sqrt(np.mean(correction**2)) / max(input_std, 1e-8)),
            "along_track_edge_correlation": along_track_edge_correlation(image, corrected, valid),
        })
        axis.bar(["input", "corrected"], [input_tile, output_tile], color=["#78909c", "#d97745"])
        axis.set_title(f"Band {band}")
        axis.set_ylabel("Median tile 10-row phase RMS (%)")
    figure.suptitle(f"Neighbor-band negative control: {path.name}")
    figure.savefig(scene_dir / "neighbor_band_control.png", dpi=150)
    plt.close(figure)

csv_path = args.output_dir / "neighbor_band_control.csv"
with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"Saved {csv_path}")
for row in rows:
    print(
        f"{row['scene']} band {row['band']}: tile phase reduction="
        f"{row['median_tile_phase_reduction_pct']:.1f}%, "
        f"change/input std={row['correction_rms_over_input_std']:.3f}, "
        f"along-track edge corr={row['along_track_edge_correlation']:.3f}"
    )
print("Neighbor bands are negative controls, not exact clean references; band spectra differ.")
