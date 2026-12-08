import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyhdf.SD import SD, SDC


def extract_band30(path: Path):
    source = SD(str(path), SDC.READ)
    try:
        dataset = source.select("EV_1KM_Emissive")
        attributes = dataset.attributes()
        band_names = attributes["band_names"]
        if isinstance(band_names, bytes):
            band_names = band_names.decode("ascii")
        band_index = [name.strip() for name in band_names.split(",")].index("30")
        raw = np.asarray(dataset.get()[band_index], dtype=np.uint16)
        valid_min, valid_max = np.asarray(attributes.get("valid_range", [0, 32767])).astype(int)
        valid = (raw >= valid_min) & (raw <= valid_max)
        scales = np.asarray(attributes["radiance_scales"], dtype=np.float64)
        offsets = np.asarray(attributes["radiance_offsets"], dtype=np.float64)
        radiance = np.full(raw.shape, np.nan, dtype=np.float32)
        radiance[valid] = scales[band_index] * (raw[valid].astype(np.float64) - offsets[band_index])
    finally:
        source.end()

    if not valid.any():
        raise ValueError(f"No valid band 30 pixels in {path.name}")
    low, high = np.nanpercentile(radiance, [1, 99])
    if high <= low:
        raise ValueError(f"Invalid radiance range in {path.name}")
    normalized = np.zeros(raw.shape, dtype=np.float32)
    normalized[valid] = np.clip((radiance[valid] - low) / (high - low), 0, 1)
    return radiance, normalized, valid, float(low), float(high), float(scales[band_index]), float(offsets[band_index])


def main():
    parser = argparse.ArgumentParser(description="Extract and normalize band 30 from Terra MODIS granules.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw/modis_scenes"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/modis_scenes"))
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("MOD021KM*.hdf"))
    if not files:
        parser.error(f"No MOD021KM HDF files found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in files:
        radiance, normalized, valid, low, high, scale, offset = extract_band30(path)
        output = args.output_dir / path.stem
        output.mkdir(parents=True, exist_ok=True)
        np.save(output / "band30_radiance.npy", radiance)
        np.save(output / "band30_normalized.npy", normalized)
        np.save(output / "band30_valid_mask.npy", valid.astype(np.uint8))

        profile = np.nanmedian(np.where(valid, normalized, np.nan), axis=1)
        finite = np.isfinite(profile)
        if not finite.all():
            profile = np.interp(np.arange(profile.size), np.flatnonzero(finite), profile[finite])
        window = 101
        smooth = np.convolve(np.pad(profile, (window // 2, window // 2), mode="reflect"),
                             np.ones(window) / window, mode="valid")
        residual = profile - smooth
        phase_medians = [float(np.median(residual[index::10])) for index in range(10)]
        figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
        axes[0].imshow(normalized, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Terra MODIS band 30")
        axes[0].set_xlabel("Across-track samples")
        axes[0].set_ylabel("Along-track lines")
        axes[1].plot(profile, linewidth=0.6, label="Row median")
        axes[1].plot(smooth, linewidth=1, label="101-line smooth")
        axes[1].set_title("Median radiance by along-track line")
        axes[1].set_xlabel("Along-track line")
        axes[1].set_ylabel("Normalized radiance")
        axes[1].legend()
        axes[2].plot(residual, linewidth=0.6, label="High-pass residual")
        axes[2].set_title("Row residual (scene texture remains)")
        axes[2].set_xlabel("Along-track line")
        axes[2].set_ylabel("Normalized radiance")
        figure.savefig(output / "preview.png", dpi=150)
        plt.close(figure)

        rows.append({
            "source_file": path.name,
            "output_dir": str(output),
            "height": normalized.shape[0],
            "width": normalized.shape[1],
            "valid_fraction": float(valid.mean()),
            "radiance_p01": low,
            "radiance_p99": high,
            "band30_radiance_scale": scale,
            "band30_radiance_offset": offset,
            "row_profile_residual_rms": float(np.sqrt(np.mean(residual ** 2))),
            "row_profile_residual_p95_abs": float(np.percentile(np.abs(residual), 95)),
            "ten_line_phase_span": max(phase_medians) - min(phase_medians),
        })
        print(f"Prepared {path.name}: {normalized.shape[1]} x {normalized.shape[0]}, "
              f"valid={100 * valid.mean():.2f}% -> {output}")

    manifest = args.output_dir / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {manifest}")


if __name__ == "__main__":
    main()
