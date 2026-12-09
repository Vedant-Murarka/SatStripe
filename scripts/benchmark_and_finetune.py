import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from destriping.inference import normalize_image, predict_normalized
from destriping.model import PeriodicProfileCNN


PERIOD = 10
PATCH_SIZE = 120


def load_profiles(scene_dir: Path, tiles: int = 8) -> list[np.ndarray]:
    image = np.load(scene_dir / "band30_normalized.npy", allow_pickle=False)
    valid = np.load(scene_dir / "band30_valid_mask.npy", allow_pickle=False).astype(bool)
    profiles = []
    for tile in range(tiles):
        left = round(tile * image.shape[1] / tiles)
        right = round((tile + 1) * image.shape[1] / tiles)
        tile_image = np.where(valid[:, left:right], image[:, left:right], np.nan)
        profile = np.nanmedian(tile_image, axis=1)
        finite = np.isfinite(profile)
        profile = np.interp(np.arange(profile.size), np.flatnonzero(finite), profile[finite])
        profiles.append(profile.astype(np.float32))
    return profiles


def random_stripe(rng: np.random.Generator, amplitude: float) -> np.ndarray:
    if rng.random() < 0.25:
        phase = np.zeros(PERIOD, dtype=np.float32)
        phase[rng.integers(PERIOD)] = rng.choice((-1.0, 1.0))
    else:
        phase = rng.normal(size=PERIOD).astype(np.float32)
    phase -= phase.mean()
    phase *= amplitude / max(float(np.max(np.abs(phase))), 1e-8)
    return phase


def periodic_profile(phase: np.ndarray, size: int) -> np.ndarray:
    return np.resize(phase, size).astype(np.float32)


class StripeProfiles(Dataset):
    def __init__(self, profiles: list[np.ndarray], count: int, seed: int) -> None:
        self.profiles = profiles
        self.count = count
        self.seed = seed

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int):
        rng = np.random.default_rng(self.seed + index)
        profile = self.profiles[int(rng.integers(len(self.profiles)))]
        start = int(rng.integers((profile.size - PATCH_SIZE) // PERIOD + 1)) * PERIOD
        clean = profile[start : start + PATCH_SIZE]
        amplitude = float(rng.uniform(0.004, 0.035))
        stripe = periodic_profile(random_stripe(rng, amplitude), PATCH_SIZE)
        return (
            torch.from_numpy((clean + stripe)[None].copy()),
            torch.from_numpy(stripe[None].copy()),
        )


def smooth_profile(profile: np.ndarray, window: int = 101) -> np.ndarray:
    window = min(window, profile.size if profile.size % 2 else profile.size - 1)
    window = max(3, window | 1)
    half = window // 2
    return np.convolve(
        np.pad(profile, (half, half), mode="reflect"),
        np.ones(window, dtype=np.float32) / window,
        mode="valid",
    )


def phase_baseline(image: np.ndarray) -> np.ndarray:
    profile = np.median(image, axis=1)
    residual = profile - smooth_profile(profile)
    phases = np.array(
        [np.median(residual[p::PERIOD]) for p in range(PERIOD)], dtype=np.float32
    )
    phases -= phases.mean()
    return periodic_profile(phases, image.shape[0])


def image_metrics(image: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    error = image.astype(np.float64) - reference.astype(np.float64)
    mae = float(np.mean(np.abs(error)))
    mse = float(np.mean(error**2))
    rmse = float(np.sqrt(mse))
    psnr = float(20 * np.log10(1.0 / max(rmse, 1e-12)))
    mean_x, mean_y = float(image.mean()), float(reference.mean())
    var_x, var_y = float(image.var()), float(reference.var())
    covariance = float(np.mean((image - mean_x) * (reference - mean_y)))
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / (
        (mean_x**2 + mean_y**2 + c1) * (var_x + var_y + c2)
    )
    return {"mae": mae, "rmse": rmse, "psnr_db": psnr, "global_ssim": float(ssim)}


def tune_strength(
    scene_dir: Path,
    model: PeriodicProfileCNN,
    strengths: tuple[float, ...],
    samples: int,
    output_dir: Path,
) -> float:
    clean = np.load(scene_dir / "band30_normalized.npy", allow_pickle=False).astype(np.float32)
    valid = np.load(scene_dir / "band30_valid_mask.npy", allow_pickle=False).astype(bool)
    rng = np.random.default_rng(20261208)
    device = next(model.parameters()).device
    values = {strength: [] for strength in strengths}
    for sample in range(samples):
        amplitude = (0.006, 0.012, 0.020, 0.030)[sample % 4]
        phase = random_stripe(rng, amplitude)
        noisy = np.clip(clean + periodic_profile(phase, clean.shape[0])[:, None], 0.0, 1.0)
        normalized, image_valid, low, high = normalize_image(noisy)
        reference = np.clip((clean - low) / (high - low), 0.0, 1.0)
        for strength in strengths:
            if strength == 0:
                corrected = normalized
            else:
                corrected, _, _ = predict_normalized(
                    normalized,
                    image_valid,
                    model,
                    device,
                    orientation="horizontal",
                    strength=strength,
                )
                corrected = np.clip(corrected, 0.0, 1.0)
            values[strength].append(float(np.mean(np.abs(corrected[valid] - reference[valid]))))

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "validation_strength_sweep.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("validation_scene", "strength", "mean_mae"))
        writer.writeheader()
        writer.writerows(
            {"validation_scene": scene_dir.name, "strength": strength, "mean_mae": np.mean(scores)}
            for strength, scores in values.items()
        )
    best = min(values, key=lambda strength: np.mean(values[strength]))
    print(f"validation-selected strength={best:.2f}; scores saved to {path}")
    return best


def stripe_profile_mae(correction: np.ndarray, true_correction: np.ndarray) -> float:
    estimate = np.median(correction, axis=1)
    target = np.median(true_correction, axis=1)
    return float(np.mean(np.abs(estimate - target)))


def train_candidate(
    model: PeriodicProfileCNN,
    train_profiles: list[np.ndarray],
    validation_profiles: list[np.ndarray],
    epochs: int,
    samples: int,
    batch_size: int,
    learning_rate: float,
    output: Path,
) -> None:
    train_data = StripeProfiles(train_profiles, samples, seed=42)
    validation_data = StripeProfiles(validation_profiles, max(256, samples // 4), seed=9000)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False, num_workers=0)
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_validation = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            predicted, _ = model(inputs)
            loss = F.l1_loss(predicted, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        validation_loss = 0.0
        with torch.inference_mode():
            for inputs, targets in validation_loader:
                predicted, _ = model(inputs.to(device))
                validation_loss += F.l1_loss(predicted, targets.to(device)).item()
        validation_loss /= len(validation_loader)
        print(
            f"epoch {epoch + 1:02d}/{epochs} "
            f"train_mae={train_loss / len(train_loader):.6f} "
            f"validation_mae={validation_loss:.6f}"
        )
        if validation_loss < best_validation:
            best_validation = validation_loss
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_type": "periodic_profile_cnn",
                    "period": PERIOD,
                    "model": model.state_dict(),
                    "fine_tune": "synthetic 10-line profiles on MODIS scene backgrounds",
                    "validation_mae": best_validation,
                },
                output,
            )

    checkpoint = torch.load(output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"saved best fine-tuned checkpoint: {output}")


def evaluate(
    scene_dir: Path,
    pretrained: PeriodicProfileCNN,
    finetuned: PeriodicProfileCNN,
    samples: int,
    strength: float,
    output_dir: Path,
) -> list[dict[str, object]]:
    clean = np.load(scene_dir / "band30_normalized.npy", allow_pickle=False).astype(np.float32)
    valid = np.load(scene_dir / "band30_valid_mask.npy", allow_pickle=False).astype(bool)
    rng = np.random.default_rng(20261209)
    device = next(pretrained.parameters()).device
    rows: list[dict[str, object]] = []
    saved_example = None

    for sample in range(samples):
        amplitude = float((0.006, 0.012, 0.020, 0.030)[sample % 4])
        stripe_line = periodic_profile(random_stripe(rng, amplitude), clean.shape[0])
        noisy = np.clip(clean + stripe_line[:, None], 0.0, 1.0)
        normalized, image_valid, low, high = normalize_image(noisy)
        reference = np.clip((clean - low) / (high - low), 0.0, 1.0)
        true_delta = normalized - reference

        for name, model in (("pretrained", pretrained), ("finetuned", finetuned)):
            corrected, estimated, _ = predict_normalized(
                normalized,
                image_valid,
                model,
                device,
                orientation="horizontal",
                strength=strength,
            )
            corrected = np.clip(corrected, 0.0, 1.0)
            metrics = image_metrics(corrected[valid], reference[valid])
            rows.append(
                {
                    "scene": scene_dir.name,
                    "sample": sample,
                    "amplitude": amplitude,
                    "correction_strength": strength,
                    "method": name,
                    **metrics,
                    "stripe_profile_mae": stripe_profile_mae(
                        strength * estimated, true_delta
                    ),
                }
            )

        baseline_profile = phase_baseline(normalized)
        baseline_corrected = np.clip(
            normalized - strength * baseline_profile[:, None], 0.0, 1.0
        )
        rows.append(
            {
                "scene": scene_dir.name,
                "sample": sample,
                "amplitude": amplitude,
                "correction_strength": strength,
                "method": "phase_baseline",
                **image_metrics(baseline_corrected[valid], reference[valid]),
                "stripe_profile_mae": stripe_profile_mae(
                    strength * baseline_profile[:, None], true_delta
                ),
            }
        )
        rows.append(
            {
                "scene": scene_dir.name,
                "sample": sample,
                "amplitude": amplitude,
                "correction_strength": strength,
                "method": "input",
                **image_metrics(normalized[valid], reference[valid]),
                "stripe_profile_mae": stripe_profile_mae(
                    np.zeros_like(true_delta), true_delta
                ),
            }
        )
        if sample == 2:
            with torch.inference_mode():
                corrected, _, _ = predict_normalized(
                    normalized,
                    image_valid,
                    finetuned,
                    device,
                    orientation="horizontal",
                    strength=strength,
                )
            saved_example = (reference, normalized, np.clip(corrected, 0.0, 1.0))

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "heldout_synthetic_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for method in ("input", "pretrained", "phase_baseline", "finetuned"):
        method_rows = [row for row in rows if row["method"] == method]
        summary.append(
            {
                "scene": scene_dir.name,
                "method": method,
                "correction_strength": strength,
                **{
                    metric: float(np.mean([row[metric] for row in method_rows]))
                    for metric in ("mae", "rmse", "psnr_db", "global_ssim", "stripe_profile_mae")
                },
            }
        )
    summary_path = output_dir / "heldout_synthetic_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    strength_summary = []
    for amplitude in sorted({float(row["amplitude"]) for row in rows}):
        for method in ("input", "pretrained", "phase_baseline", "finetuned"):
            selected = [
                row for row in rows
                if row["method"] == method and float(row["amplitude"]) == amplitude
            ]
            strength_summary.append(
                {
                    "scene": scene_dir.name,
                    "amplitude": amplitude,
                    "method": method,
                    "correction_strength": strength,
                    "sample_count": len(selected),
                    **{
                        metric: float(np.mean([row[metric] for row in selected]))
                        for metric in ("mae", "rmse", "psnr_db", "global_ssim", "stripe_profile_mae")
                    },
                }
            )
    strength_path = output_dir / "heldout_synthetic_by_strength.csv"
    with strength_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=strength_summary[0].keys())
        writer.writeheader()
        writer.writerows(strength_summary)

    if saved_example is not None:
        reference, noisy, corrected = saved_example
        figure, axes = plt.subplots(1, 3, figsize=(12, 6), constrained_layout=True)
        for axis, image, label in zip(
            axes,
            (reference, noisy, corrected),
            ("Clean held-out scene", "Synthetic striped input", "Fine-tuned CNN output"),
        ):
            axis.imshow(image, cmap="gray", vmin=0, vmax=1)
            axis.set_title(label)
            axis.axis("off")
        figure.savefig(output_dir / "heldout_example.png", dpi=150)
        plt.close(figure)

    print(f"saved {csv_path}")
    print(f"saved {summary_path}")
    print(f"saved {strength_path}")
    for row in summary:
        print(
            f"{row['method']:14s} MAE={row['mae']:.6f} "
            f"RMSE={row['rmse']:.6f} PSNR={row['psnr_db']:.2f}dB "
            f"SSIM={row['global_ssim']:.6f} "
            f"profile_MAE={row['stripe_profile_mae']:.6f}"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune and benchmark the periodic CNN on known synthetic stripes over held-out MODIS scenes."
    )
    parser.add_argument("--scene-dir", type=Path, default=Path("data/processed/modis_scenes"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/destriping_periodic_profile.pt"))
    parser.add_argument("--output-checkpoint", type=Path, default=Path("checkpoints/destriping_periodic_profile_finetuned.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/synthetic_benchmark"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--test-samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--strength", type=float, default=-1.0, help="Set a value, or leave below zero to select using validation data.")
    parser.add_argument("--skip-training", action="store_true", help="Use the existing fine-tuned checkpoint.")
    args = parser.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scenes = sorted(path for path in args.scene_dir.glob("MOD021KM.*") if (path / "band30_normalized.npy").is_file())
    if len(scenes) < 3:
        parser.error("Need at least three prepared MODIS scenes for train, validation, and held-out test.")
    train_scene, validation_scene, test_scene = scenes[:3]
    train_profiles = load_profiles(train_scene)
    validation_profiles = load_profiles(validation_scene)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("model_type") != "periodic_profile_cnn":
        parser.error("--checkpoint must be a periodic_profile_cnn checkpoint.")
    model = PeriodicProfileCNN(period=checkpoint.get("period", PERIOD)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    print(f"device={device}; train={train_scene.name}; validation={validation_scene.name}; test={test_scene.name}")
    print("Synthetic stripe peak amplitude: 0.006–0.030 of normalized range; period=10 rows")
    if args.skip_training:
        tuned_checkpoint = torch.load(args.output_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(tuned_checkpoint["model"])
        model.eval()
        print(f"loaded fine-tuned checkpoint: {args.output_checkpoint}")
    else:
        train_candidate(
            model=model,
            train_profiles=train_profiles,
            validation_profiles=validation_profiles,
            epochs=args.epochs,
            samples=args.samples,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            output=args.output_checkpoint,
        )
    tuned_checkpoint = torch.load(args.output_checkpoint, map_location=device, weights_only=True)
    tuned = PeriodicProfileCNN(period=tuned_checkpoint.get("period", PERIOD)).to(device)
    tuned.load_state_dict(tuned_checkpoint["model"])
    tuned.eval()
    pretrained_checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    pretrained = PeriodicProfileCNN(period=pretrained_checkpoint.get("period", PERIOD)).to(device)
    pretrained.load_state_dict(pretrained_checkpoint["model"])
    pretrained.eval()
    strength = args.strength
    if strength < 0:
        strength = tune_strength(
            validation_scene,
            tuned,
            strengths=(0.0, 0.25, 0.5, 0.75, 1.0),
            samples=40,
            output_dir=args.output_dir,
        )
    evaluate(test_scene, pretrained, tuned, args.test_samples, strength, args.output_dir)


if __name__ == "__main__":
    main()
