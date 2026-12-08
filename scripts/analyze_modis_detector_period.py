import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyhdf.SD import SD, SDC


def analyze_image(image, valid):
    profile = np.nanmedian(np.where(valid, image, np.nan), axis=1)
    finite = np.isfinite(profile)
    if finite.sum() < 101:
        raise ValueError("Too few valid line profiles for analysis")
    if not finite.all():
        profile = np.interp(np.arange(profile.size), np.flatnonzero(finite), profile[finite])
    window = 101
    smooth = np.convolve(np.pad(profile, (50, 50), mode="reflect"), np.ones(window) / window, mode="valid")
    residual = profile - smooth
    phases = np.array([np.median(residual[phase::10]) for phase in range(10)])
    phases -= phases.mean()
    median_radiance = float(np.nanmedian(np.where(valid, image, np.nan)))
    return {
        "profile_rms_pct": float(np.sqrt(np.mean(residual**2)) / abs(median_radiance) * 100),
        "phase_rms_pct": float(np.sqrt(np.mean(phases**2)) / abs(median_radiance) * 100),
        "phase_profile_pct": phases / abs(median_radiance) * 100,
    }


def analyze_band(dataset, attributes, index):
    raw = np.asarray(dataset.get()[index], dtype=np.uint16)
    low, high = np.asarray(attributes.get("valid_range", [0, 32767])).astype(int)
    valid = (raw >= low) & (raw <= high)
    scale = np.asarray(attributes["radiance_scales"], dtype=float)[index]
    offset = np.asarray(attributes["radiance_offsets"], dtype=float)[index]
    radiance = np.full(raw.shape, np.nan, dtype=np.float32)
    radiance[valid] = scale * (raw[valid].astype(np.float64) - offset)
    return {**analyze_image(radiance, valid), "valid_fraction": float(valid.mean())}


def phase_baseline(image, valid):
    profile = np.nanmedian(np.where(valid, image, np.nan), axis=1)
    finite = np.isfinite(profile)
    if not finite.all():
        profile = np.interp(np.arange(profile.size), np.flatnonzero(finite), profile[finite])
    window = 101
    smooth = np.convolve(np.pad(profile, (50, 50), mode="reflect"), np.ones(window) / window, mode="valid")
    residual = profile - smooth
    offsets = np.array([np.median(residual[phase::10]) for phase in range(10)])
    offsets -= offsets.mean()
    corrected = image.copy()
    for phase, offset in enumerate(offsets):
        corrected[phase::10] -= offset
    return corrected


def main():
    parser = argparse.ArgumentParser(
        description="Compare 10-line detector-period signatures in MODIS bands 29, 30, and 31."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw/modis_scenes"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/processed/modis_scenes")
    )
    parser.add_argument(
        "--predictions-dir", type=Path, default=Path("outputs/modis_new_scenes")
    )
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("MOD021KM*.hdf"))
    if not files:
        parser.error(f"No MOD021KM HDF files found in {args.input_dir}")

    results = []
    phase_profiles = {}
    for path in files:
        source = SD(str(path), SDC.READ)
        try:
            dataset = source.select("EV_1KM_Emissive")
            attributes = dataset.attributes()
            names = attributes["band_names"]
            if isinstance(names, bytes):
                names = names.decode("ascii")
            bands = [name.strip() for name in names.split(",")]
            metrics = {
                band: analyze_band(dataset, attributes, bands.index(str(band)))
                for band in (29, 30, 31)
            }
        finally:
            source.end()

        control = np.mean([metrics[29]["phase_rms_pct"], metrics[31]["phase_rms_pct"]])
        normalized_path = args.output_dir / path.stem / "band30_normalized.npy"
        valid_path = args.output_dir / path.stem / "band30_valid_mask.npy"
        corrected_path = args.predictions_dir / path.stem / "corrected.npy"
        model_input_phase = model_output_phase = float("nan")
        model_reduction = float("nan")
        baseline_input_phase = baseline_output_phase = float("nan")
        baseline_reduction = float("nan")
        if normalized_path.is_file() and valid_path.is_file() and corrected_path.is_file():
            normalized = np.load(normalized_path, allow_pickle=False)
            valid = np.load(valid_path, allow_pickle=False).astype(bool)
            corrected = np.load(corrected_path, allow_pickle=False)
            input_analysis = analyze_image(normalized, valid)
            output_analysis = analyze_image(corrected, valid)
            baseline = phase_baseline(normalized, valid)
            baseline_analysis = analyze_image(baseline, valid)
            model_input_phase = input_analysis["phase_rms_pct"]
            model_output_phase = output_analysis["phase_rms_pct"]
            model_reduction = 100 * (model_input_phase - model_output_phase) / model_input_phase
            baseline_input_phase = input_analysis["phase_rms_pct"]
            baseline_output_phase = baseline_analysis["phase_rms_pct"]
            baseline_reduction = 100 * (baseline_input_phase - baseline_output_phase) / baseline_input_phase
            metrics["cnn_input"] = input_analysis
            metrics["cnn_corrected"] = output_analysis
            metrics["phase_baseline_corrected"] = baseline_analysis
            baseline_path = args.predictions_dir / path.stem / "phase_baseline_corrected.npy"
            np.save(baseline_path, baseline)
            figure, axes = plt.subplots(1, 4, figsize=(17, 5), constrained_layout=True)
            for axis, image, title in zip(
                axes[:3],
                (normalized, corrected, baseline),
                ("Input", "CNN correction", "10-line phase baseline"),
            ):
                axis.imshow(image, cmap="gray", vmin=0, vmax=1)
                axis.set_title(title)
                axis.axis("off")
            axes[3].plot(np.median(normalized, axis=1), label="Input", linewidth=0.7)
            axes[3].plot(np.median(corrected, axis=1), label="CNN", linewidth=0.7)
            axes[3].plot(np.median(baseline, axis=1), label="10-line baseline", linewidth=0.7)
            axes[3].set_title("Median by along-track line")
            axes[3].set_xlabel("Row")
            axes[3].legend()
            comparison_path = args.output_dir / path.stem / "correction_comparison.png"
            figure.savefig(comparison_path, dpi=150)
            plt.close(figure)
        results.append({
            "granule": path.name,
            "band29_valid_fraction": metrics[29]["valid_fraction"],
            "band29_phase_rms_pct": metrics[29]["phase_rms_pct"],
            "band30_valid_fraction": metrics[30]["valid_fraction"],
            "band30_profile_rms_pct": metrics[30]["profile_rms_pct"],
            "band30_phase_rms_pct": metrics[30]["phase_rms_pct"],
            "band31_valid_fraction": metrics[31]["valid_fraction"],
            "band31_phase_rms_pct": metrics[31]["phase_rms_pct"],
            "band30_to_neighbor_phase_ratio": metrics[30]["phase_rms_pct"] / control if control else 0.0,
            "cnn_input_phase_rms_pct": model_input_phase,
            "cnn_corrected_phase_rms_pct": model_output_phase,
            "cnn_phase_rms_reduction_pct": model_reduction,
            "phase_baseline_input_rms_pct": baseline_input_phase,
            "phase_baseline_corrected_rms_pct": baseline_output_phase,
            "phase_baseline_reduction_pct": baseline_reduction,
        })
        phase_profiles[path.stem] = metrics

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "detector_period_analysis.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    figure, axes = plt.subplots(len(phase_profiles), 1, figsize=(9, 3 * len(phase_profiles)), squeeze=False)
    for ax, (scene, metrics) in zip(axes[:, 0], phase_profiles.items()):
        for band, label in ((29, "Band 29"), (30, "Band 30"), (31, "Band 31")):
            ax.plot(metrics[band]["phase_profile_pct"], marker="o", label=label)
        for key, label, style in (
            ("cnn_input", "Band 30 CNN input", "--"),
            ("cnn_corrected", "Band 30 CNN corrected", ":"),
            ("phase_baseline_corrected", "10-line phase baseline", "-.") ,
        ):
            if key in metrics:
                ax.plot(metrics[key]["phase_profile_pct"], linestyle=style, label=label)
        ax.set_title(scene)
        ax.set_xlabel("Line phase (mod 10)")
        ax.set_ylabel("Residual (% median radiance)")
        ax.set_xticks(range(10))
        ax.legend()
        ax.grid(alpha=0.25)
    figure.tight_layout()
    plot_path = args.output_dir / "detector_period_analysis.png"
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)

    print(f"Saved {csv_path}")
    print(f"Saved {plot_path}")
    for row in results:
        print(
            f"{row['granule']}: band-30/neighbor 10-line phase ratio="
            f"{row['band30_to_neighbor_phase_ratio']:.2f}"
        )
    print("Exploratory detector-period indicator only; it is not a clean-reference score.")


if __name__ == "__main__":
    main()
