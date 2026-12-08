import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from destriping.model import PeriodicProfileCNN
from train_paired import load_modis_profiles


def periodic_component(profile: np.ndarray, period: int, window: int = 101) -> np.ndarray:
    window = min(window, profile.size if profile.size % 2 else profile.size - 1)
    window = max(window, 3)
    if window % 2 == 0:
        window -= 1
    smooth = np.convolve(
        np.pad(profile, (window // 2, window // 2), mode="reflect"),
        np.ones(window, dtype=np.float32) / window,
        mode="valid",
    )
    residual = profile - smooth
    phases = np.array([np.median(residual[p::period]) for p in range(period)], dtype=np.float32)
    phases -= phases.mean()
    return phases[np.arange(profile.size) % period]


class PeriodicProfilePatches(Dataset):
    def __init__(self, pairs, patch_size: int, period: int, samples_per_band: int) -> None:
        self.pairs = pairs
        self.patch_size = patch_size
        self.period = period
        self.samples_per_band = samples_per_band
        self.targets = [periodic_component(target, period) for _, target, _ in pairs]
        if patch_size % period:
            raise ValueError("patch-size must be divisible by period")
        if any(input_profile.size < patch_size for input_profile, _, _ in pairs):
            raise ValueError("Profile length must be at least patch-size")

    def __len__(self) -> int:
        return len(self.pairs) * self.samples_per_band

    def __getitem__(self, index: int):
        pair_index = index % len(self.pairs)
        input_profile = self.pairs[pair_index][0]
        target = self.targets[pair_index]
        last_start = input_profile.size - self.patch_size
        starts = np.arange(0, last_start + 1, self.period)
        start = int(np.random.choice(starts))
        end = start + self.patch_size
        return (
            torch.from_numpy(input_profile[start:end][None].copy()),
            torch.from_numpy(target[start:end][None].copy()),
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a CNN constrained to predict a repeating detector-phase correction."
    )
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("checkpoints/destriping_periodic_profile.pt"))
    parser.add_argument("--period", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=120)
    parser.add_argument("--samples-per-band", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.period < 2:
        parser.error("--period must be at least 2")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = load_modis_profiles(args.project_dir)
    train_pairs, validation_pair = pairs[:3], pairs[3]
    dataset = PeriodicProfilePatches(train_pairs, args.patch_size, args.period, args.samples_per_band)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = PeriodicProfileCNN(period=args.period).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    validation_target = periodic_component(validation_pair[1], args.period)
    validation_input = torch.from_numpy(validation_pair[0][None, None]).to(device)
    validation_target_tensor = torch.from_numpy(validation_target[None, None]).to(device)
    best_validation_mae = float("inf")
    output = args.project_dir / args.output

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for noisy, target in loader:
            noisy, target = noisy.to(device), target.to(device)
            predicted, _ = model(noisy)
            loss = F.l1_loss(predicted, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        with torch.inference_mode():
            validation_prediction, _ = model(validation_input)
            validation_mae = F.l1_loss(validation_prediction, validation_target_tensor).item()
        print(
            f"epoch {epoch + 1:03d}/{args.epochs} "
            f"train_loss={total_loss / len(loader):.6f} "
            f"band30_periodic_mae={validation_mae:.6f}"
        )
        if validation_mae < best_validation_mae:
            best_validation_mae = validation_mae
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_type": "periodic_profile_cnn",
                "period": args.period,
                "model": model.state_dict(),
                "validation_band": 30,
            }, output)

    print(f"saved best checkpoint: {output}")
    print("Validation uses the algorithmic MODIS band-30 reference; it is not clean ground truth.")


if __name__ == "__main__":
    main()
