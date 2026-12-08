import argparse
from pathlib import Path

import h5py
import numpy as np
import rasterio


def save_normalized(image: np.ndarray, path: Path, limits: tuple[float, float] | None = None) -> tuple[float, float]:
    image = np.asarray(image, dtype=np.float32)
    valid = np.isfinite(image)
    if not valid.any():
        raise ValueError(f"No finite pixels in {path}")
    low, high = limits or tuple(np.nanpercentile(image[valid], (1, 99)))
    if high <= low:
        raise ValueError(f"Invalid normalization range for {path}: {low}, {high}")
    normalized = np.zeros(image.shape, dtype=np.float32)
    normalized[valid] = np.clip((image[valid] - low) / (high - low), 0.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, normalized)
    return float(low), float(high)


def read_h5_image(path: Path, dataset_name: str) -> np.ndarray:
    with h5py.File(path, "r") as source:
        if dataset_name not in source:
            raise KeyError(f"{dataset_name!r} not found in {path}")
        return np.asarray(source[dataset_name], dtype=np.float32)


def prepare_wdc(source: Path, output_dir: Path, bands: list[int]) -> None:
    with rasterio.open(source) as dataset:
        if dataset.count < max(bands):
            raise ValueError(f"{source} has only {dataset.count} bands")
        for band in bands:
            image = dataset.read(band).astype(np.float32)
            if dataset.nodata is not None:
                image[image == dataset.nodata] = np.nan
            target = output_dir / f"wdc_band_{band:03d}.npy"
            low, high = save_normalized(image, target)
            print(f"clean {target.name}: shape={image.shape}, p1={low:.3f}, p99={high:.3f}")


def prepare_hyperion(raw_dir: Path, output_dir: Path, profile_dir: Path) -> None:
    base = raw_dir / "mendeley_striped" / "EO-1 Hyperion (band 97)"
    noisy = read_h5_image(base / "Striped" / "Hyperion_striped.h5", "Striped Image")
    reference = read_h5_image(base / "Destriped" / "Hyperion_destriped.h5", "Striped Image")
    if noisy.shape != reference.shape or noisy.ndim != 2:
        raise ValueError("Expected paired 2D Hyperion images with matching dimensions")

    limits = tuple(np.nanpercentile(noisy[np.isfinite(noisy)], (1, 99)))
    noisy_out = output_dir / "hyperion_band_097_striped.npy"
    ref_out = output_dir / "hyperion_band_097_destriped_reference.npy"
    save_normalized(noisy, noisy_out, limits)
    save_normalized(reference, ref_out, limits)

    residual = noisy - reference
    profile = np.nanmedian(residual, axis=0)
    profile -= np.nanmedian(profile)
    if not np.isfinite(profile).all() or np.nanstd(profile) < 1e-8:
        raise ValueError("Could not estimate a usable vertical stripe profile from Hyperion")
    profile_path = profile_dir / "hyperion_band_097_vertical.npy"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(profile_path, profile.astype(np.float32))
    print(
        f"stripe {profile_path.name}: length={profile.size}, "
        f"std={np.std(profile):.6g}; source=striped minus reference output"
    )
    print(f"real test pair: shape={noisy.shape}, saved in {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert downloaded imagery and estimate an empirical Hyperion stripe profile."
    )
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--bands",
        type=int,
        nargs="+",
        default=[10, 30, 50, 70, 90, 110, 130, 150, 170, 190],
        help="1-based Washington DC Mall bands exported as clean training backgrounds",
    )
    args = parser.parse_args()

    data_dir = args.project_dir / "data"
    raw_dir = data_dir / "raw"
    prepare_wdc(raw_dir / "washington_dc_mall.tif", data_dir / "clean", args.bands)
    prepare_hyperion(raw_dir, data_dir / "real_test", data_dir / "stripe_bank")


if __name__ == "__main__":
    main()
