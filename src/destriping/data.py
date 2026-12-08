from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_image(path: Path) -> np.ndarray:
    image = np.load(path, allow_pickle=False).astype(np.float32)
    if image.ndim != 2:
        raise ValueError(f"{path} must contain a 2D single-band image")
    return image


def mask_from_profile(profile: np.ndarray) -> np.ndarray:
    magnitude = np.abs(np.asarray(profile, dtype=np.float32).reshape(-1))
    if magnitude.max(initial=0.0) < 1e-8:
        return np.zeros(magnitude.shape, dtype=np.float32)
    center = np.median(magnitude)
    mad = np.median(np.abs(magnitude - center))
    mask = magnitude > center + 3.0 * 1.4826 * mad
    if not mask.any():
        count = max(1, magnitude.size // 10)
        mask[np.argpartition(magnitude, -count)[-count:]] = True
    return mask.astype(np.float32)


class StripeTrainingDataset(Dataset):
    """Mixes clean patches, sparse stripes, and empirical stripe profiles."""

    def __init__(
        self,
        clean_dir: str | Path,
        stripe_dir: str | Path,
        patch_size: int = 128,
        samples_per_image: int = 64,
    ) -> None:
        self.clean_paths = sorted(Path(clean_dir).glob("*.npy"))
        self.stripe_paths = sorted(Path(stripe_dir).glob("*.npy"))
        self.patch_size = patch_size
        self.samples_per_image = samples_per_image
        if not self.clean_paths:
            raise ValueError(f"No .npy clean images found in {clean_dir}")
        if not self.stripe_paths:
            raise ValueError(f"No .npy stripe profiles found in {stripe_dir}")

    def __len__(self) -> int:
        return len(self.clean_paths) * self.samples_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_path = self.clean_paths[index % len(self.clean_paths)]
        clean = load_image(image_path)
        size = self.patch_size
        height, width = clean.shape
        if height < size or width < size:
            raise ValueError(f"Image must be at least {size}x{size}: {image_path}")

        top = np.random.randint(0, height - size + 1)
        left = np.random.randint(0, width - size + 1)
        clean = clean[top : top + size, left : left + size]

        stripe_path = self.stripe_paths[np.random.randint(len(self.stripe_paths))]
        profile = np.load(stripe_path, allow_pickle=False).astype(np.float32).reshape(-1)
        if profile.size < 2:
            raise ValueError(f"Stripe profile must have at least two values: {stripe_path}")

        if profile.size > size:
            start = np.random.randint(0, profile.size - size + 1)
            profile = profile[start : start + size]
        elif profile.size < size:
            profile = np.interp(
                np.linspace(0.0, 1.0, size),
                np.linspace(0.0, 1.0, profile.size),
                profile,
            ).astype(np.float32)
        profile -= np.median(profile)
        peak = np.max(np.abs(profile))
        if peak < 1e-8:
            raise ValueError(f"Stripe profile is empty: {stripe_path}")

        strength = np.random.uniform(0.01, 0.08) * max(float(clean.std()), 0.05)
        profile = profile / peak * strength
        mode = np.random.choice(3, p=(0.2, 0.4, 0.4))
        if mode == 0:
            profile = np.zeros_like(profile)
            mask_line = np.zeros(size, dtype=np.float32)
        elif mode == 1:
            source = profile.copy()
            cutoff = np.percentile(np.abs(source), 75)
            candidates = np.flatnonzero(np.abs(source) >= cutoff)
            profile = np.zeros_like(source)
            mask_line = np.zeros(size, dtype=np.float32)
            for _ in range(np.random.randint(1, 6)):
                start = np.random.randint(size)
                width = np.random.randint(1, 4)
                end = min(start + width, size)
                value = source[np.random.choice(candidates)]
                profile[start:end] = value
                mask_line[start:end] = 1.0
        else:
            mask_line = mask_from_profile(profile)

        profile -= profile.mean()
        stripe = np.broadcast_to(profile[None, :], clean.shape).copy()
        mask = np.broadcast_to(mask_line[None, :], clean.shape).copy()
        noisy = clean + stripe

        return (
            torch.from_numpy(noisy[None]),
            torch.from_numpy(stripe[None]),
            torch.from_numpy(mask[None]),
        )
