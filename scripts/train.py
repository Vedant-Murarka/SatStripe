import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from destriping.data import StripeTrainingDataset
from destriping.model import ProfileCNN


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CNN to estimate vertical stripe profiles.")
    parser.add_argument("--clean-dir", required=True)
    parser.add_argument("--stripe-dir", required=True)
    parser.add_argument("--output", default="checkpoints/destriping.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = StripeTrainingDataset(args.clean_dir, args.stripe_dir, args.patch_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = ProfileCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for noisy, true_stripe, stripe_mask in loader:
            noisy = noisy.to(device)
            stripe_target = true_stripe.to(device).median(dim=-2).values
            mask_target = stripe_mask.to(device).median(dim=-2).values
            column_profile = noisy.median(dim=-2).values
            predicted_stripe, mask_logits = model(column_profile)
            loss = F.l1_loss(predicted_stripe, stripe_target)
            positives = mask_target.sum()
            negatives = mask_target.numel() - positives
            pos_weight = (negatives / positives.clamp_min(1)).clamp(max=20)
            mask_loss = F.binary_cross_entropy_with_logits(
                mask_logits, mask_target, pos_weight=pos_weight
            )
            loss += 0.25 * mask_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"epoch {epoch + 1:03d}/{args.epochs}  loss={total_loss / len(loader):.6f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_type": "profile_cnn", "model": model.state_dict()}, output)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
