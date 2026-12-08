import argparse
from pathlib import Path

import h5py
import numpy as np
import rasterio


def save_profiles(residual: np.ndarray, prefix: str, output_dir: Path) -> None:
    for axis, orientation in ((0, "vertical"), (1, "horizontal")):
        profile = np.nanmedian(residual, axis=axis).astype(np.float32)
        finite = np.isfinite(profile)
        if finite.sum() < 2:
            continue
        if not finite.all():
            indices = np.arange(profile.size)
            profile[~finite] = np.interp(indices[~finite], indices[finite], profile[finite])
        profile -= np.median(profile)
        if np.std(profile) < 1e-8:
            continue
        path = output_dir / f"{prefix}_{orientation}.npy"
        np.save(path, profile)
        print(f"{path.name}: length={profile.size}, std={profile.std():.6g}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract empirical profiles from separate Landsat and MODIS stripe pairs.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project_dir / "data" / "raw" / "mendeley_striped"
    output_dir = args.project_dir / "data" / "stripe_bank_real"
    output_dir.mkdir(parents=True, exist_ok=True)

    tirs = root / "Landsat 8 TIRS (band 10)"
    with rasterio.open(tirs / "Striped" / "Striped_LS8_patch.tif") as striped:
        noisy = striped.read(1).astype(np.float32)
    with rasterio.open(tirs / "Destriped" / "Destriped_LS8_patch.tiff") as reference:
        clean_estimate = reference.read(1).astype(np.float32)
    if noisy.shape != clean_estimate.shape:
        raise ValueError("Landsat striped and reference images must have matching dimensions")
    save_profiles(noisy - clean_estimate, "landsat_tirs", output_dir)

    modis = root / "MODIS (bands 27 - 30)"
    with h5py.File(modis / "Striped" / "MODIS_striped.h5", "r") as striped:
        noisy_bands = np.asarray(striped["Striped Image"], dtype=np.float32)
    with h5py.File(modis / "Destriped" / "MODIS_destriped.h5", "r") as reference:
        clean_bands = np.asarray(reference["Striped Image"], dtype=np.float32)
    if noisy_bands.shape != clean_bands.shape or noisy_bands.ndim != 3:
        raise ValueError("MODIS striped and reference arrays must have matching band-first shapes")
    for index, (noisy, clean_estimate) in enumerate(zip(noisy_bands, clean_bands)):
        save_profiles(noisy - clean_estimate, f"modis_band_{27 + index}", output_dir)

    print(f"Saved profiles to {output_dir}")
    print("Reference products are algorithm outputs, not verified clean ground truth.")


if __name__ == "__main__":
    main()
