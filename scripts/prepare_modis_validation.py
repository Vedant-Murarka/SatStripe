import argparse
from pathlib import Path

import h5py
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Export paired MODIS band 30 for in-domain validation.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project_dir / "data" / "raw" / "mendeley_striped" / "MODIS (bands 27 - 30)"
    with h5py.File(root / "Striped" / "MODIS_striped.h5", "r") as source:
        noisy = np.asarray(source["Striped Image"][3], dtype=np.float32)
    with h5py.File(root / "Destriped" / "MODIS_destriped.h5", "r") as source:
        reference = np.asarray(source["Striped Image"][3], dtype=np.float32)
    if noisy.shape != reference.shape:
        raise ValueError("MODIS band 30 striped and reference images must have matching shapes")
    low, high = np.nanpercentile(noisy, (1, 99))
    if high <= low:
        raise ValueError("Invalid MODIS normalization range")
    noisy = np.clip((noisy - low) / (high - low), 0.0, 1.0).astype(np.float32)
    reference = np.clip((reference - low) / (high - low), 0.0, 1.0).astype(np.float32)
    output = args.project_dir / "data" / "real_test"
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "modis_band_030_striped.npy", noisy)
    np.save(output / "modis_band_030_reference.npy", reference)
    print(f"Saved band 30 validation pair to {output}")
    print("The reference is an algorithm output, not verified clean ground truth.")


if __name__ == "__main__":
    main()
