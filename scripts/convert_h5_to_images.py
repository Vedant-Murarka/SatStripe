import argparse
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def save_image(array: np.ndarray, path: Path) -> None:
    array = np.asarray(array, dtype=np.float32)
    valid = np.isfinite(array)
    if not valid.any():
        return
    low, high = np.percentile(array[valid], (1, 99))
    if high <= low:
        image = np.zeros(array.shape, dtype=np.uint8)
    else:
        scaled = np.zeros(array.shape, dtype=np.float32)
        scaled[valid] = np.clip((array[valid] - low) / (high - low), 0, 1)
        image = np.rint(scaled * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Export numeric HDF5 image datasets as PNG previews.')
    parser.add_argument('--input-dir', type=Path, default=project / 'data/raw/mendeley_striped')
    parser.add_argument('--output-dir', type=Path, default=project / 'outputs/h5_images')
    args = parser.parse_args()
    files = sorted(p for p in args.input_dir.rglob('*') if p.suffix.lower() in {'.h5', '.hdf5'})
    if not files:
        raise SystemExit(f'No .h5 or .hdf5 files found under {args.input_dir}')

    written = 0
    for h5_path in files:
        relative = h5_path.relative_to(args.input_dir)
        destination = args.output_dir / relative.parent / h5_path.stem
        datasets = []
        with h5py.File(h5_path, 'r') as handle:
            handle.visititems(lambda name, obj: datasets.append((name, obj)) if isinstance(obj, h5py.Dataset) else None)
            for name, dataset in datasets:
                if not np.issubdtype(dataset.dtype, np.number):
                    continue
                values = dataset[()]
                safe_name = name.replace('/', '_')
                if values.ndim == 2:
                    save_image(values, destination / f'{safe_name}.png')
                    written += 1
                elif values.ndim == 3:
                    band_axis = int(np.argmin(values.shape))
                    for band in range(values.shape[band_axis]):
                        save_image(np.take(values, band, axis=band_axis), destination / f'{safe_name}_band_{band + 1:02d}.png')
                        written += 1
        print(f'Converted: {relative}')
    print(f'Saved {written} PNG images in {args.output_dir}')


if __name__ == '__main__':
    main()
