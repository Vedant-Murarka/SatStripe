import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from destriping.data import mask_from_profile
from destriping.model import ProfileCNN


def line_profile(image: np.ndarray, axis: int) -> np.ndarray:
    return np.nanmedian(image, axis=axis).astype(np.float32)


def high_frequency_score(profile: np.ndarray) -> float:
    window = min(15, profile.size if profile.size % 2 else profile.size - 1)
    kernel = np.ones(window, dtype=np.float32) / window
    smooth = np.convolve(
        np.pad(profile, (window // 2, window // 2), mode="reflect"),
        kernel,
        mode="valid",
    )
    return float(np.std(profile - smooth))


def load_modis_profiles(project_dir: Path) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    root = project_dir / "data" / "raw" / "mendeley_striped" / "MODIS (bands 27 - 30)"
    with h5py.File(root / "Striped" / "MODIS_striped.h5", "r") as source:
        striped = np.asarray(source["Striped Image"], dtype=np.float32)
    with h5py.File(root / "Destriped" / "MODIS_destriped.h5", "r") as source:
        reference = np.asarray(source["Striped Image"], dtype=np.float32)
    if striped.shape != reference.shape or striped.ndim != 3:
        raise ValueError("Expected matching band-first MODIS arrays")

    pairs = []
    for index, (noisy, clean_estimate) in enumerate(zip(striped, reference)):
        low, high = np.nanpercentile(noisy, (1, 99))
        if high <= low:
            raise ValueError(f"Invalid normalization range for MODIS band {27 + index}")
        noisy = np.clip((noisy - low) / (high - low), 0.0, 1.0)
        clean_estimate = np.clip((clean_estimate - low) / (high - low), 0.0, 1.0)
        residual = noisy - clean_estimate
        vertical_score = high_frequency_score(line_profile(residual, axis=0))
        horizontal_score = high_frequency_score(line_profile(residual, axis=1))
        if horizontal_score > vertical_score:
            noisy = noisy.T
            residual = residual.T
            orientation = "horizontal, transposed for profile CNN"
        else:
            orientation = "vertical"
        input_profile = line_profile(noisy, axis=0)
        target_profile = line_profile(residual, axis=0)
        target_profile -= target_profile.mean()
        pairs.append((input_profile, target_profile, mask_from_profile(target_profile)))
        print(
            f"MODIS band {27 + index}: selected {orientation}; "
            f"correction-profile std={target_profile.std():.6f}"
        )
    return pairs


class PairedProfilePatches(Dataset):
    def __init__(self, pairs, patch_size: int, samples_per_pair: int) -> None:
        self.pairs = pairs
        self.patch_size = patch_size
        self.samples_per_pair = samples_per_pair

    def __len__(self) -> int:
        return len(self.pairs) * self.samples_per_pair

    def __getitem__(self, index: int):
        noisy, target, mask = self.pairs[index % len(self.pairs)]
        if noisy.size < self.patch_size:
            raise ValueError("Profile length must be at least the training patch size")
        start = np.random.randint(0, noisy.size - self.patch_size + 1)
        end = start + self.patch_size
        return tuple(
            torch.from_numpy(array[start:end][None].copy())
            for array in (noisy, target, mask)
        )


def mask_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    positives = target.sum()
    negatives = target.numel() - positives
    pos_weight = (negatives / positives.clamp_min(1)).clamp(max=20)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


def validate(model, pair, device) -> tuple[float, float]:
    noisy, target, target_mask = pair
    x = torch.from_numpy(noisy[None, None]).to(device)
    y = torch.from_numpy(target[None, None]).to(device)
    mask = torch.from_numpy(target_mask[None, None]).to(device)
    with torch.inference_mode():
        prediction, _ = model(x)
        mae = F.l1_loss(prediction, y).item()
        predicted = mask_from_profile(prediction[0, 0].cpu().numpy())
        predicted_mask = torch.from_numpy(predicted).to(device) > 0.5
        true_positive = (predicted_mask & (mask[0, 0] > 0.5)).sum().item()
        denominator = predicted_mask.sum().item() + (mask[0, 0] > 0.5).sum().item()
        f1 = 2 * true_positive / denominator if denominator else 1.0
    return mae, f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Train on paired MODIS stripes and algorithmic destriping references.")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("checkpoints/destriping_paired_modis.pt"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--samples-per-band", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = load_modis_profiles(args.project_dir)
    train_pairs, validation_pair = pairs[:3], pairs[3]
    dataset = PairedProfilePatches(train_pairs, args.patch_size, args.samples_per_band)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = ProfileCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_validation_mae = float("inf")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for noisy, target, target_mask in loader:
            noisy, target, target_mask = noisy.to(device), target.to(device), target_mask.to(device)
            predicted, mask_logits = model(noisy)
            loss = F.l1_loss(predicted, target) + 0.25 * mask_loss(mask_logits, target_mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        validation_mae, validation_f1 = validate(model, validation_pair, device)
        print(
            f"epoch {epoch + 1:03d}/{args.epochs}  "
            f"train_loss={total_loss / len(loader):.6f}  "
            f"band30_profile_mae={validation_mae:.6f}  mask_f1={validation_f1:.3f}"
        )
        if validation_mae < best_validation_mae:
            best_validation_mae = validation_mae
            output = args.project_dir / args.output
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_type": "profile_cnn", "model": model.state_dict(), "validation_band": 30},
                output,
            )

    print(f"saved best checkpoint: {args.project_dir / args.output}")
    print("Band 30 validation is same-scene band holdout; references are algorithm outputs, not clean truth.")


if __name__ == "__main__":
    main()
