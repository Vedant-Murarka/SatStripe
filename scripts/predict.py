import argparse
from pathlib import Path

import numpy as np
import torch

from destriping.data import load_image, mask_from_profile
from destriping.model import DestripingUNet, PeriodicProfileCNN, ProfileCNN


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and correct stripes in a single-band .npy image.")
    parser.add_argument("--input", required=True, help="Normalized 2D single-band .npy image")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--orientation", choices=("vertical", "horizontal"), default="vertical")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model_type = checkpoint.get("model_type", "unet")
    if model_type == "periodic_profile_cnn":
        model = PeriodicProfileCNN(period=checkpoint.get("period", 10))
    elif model_type == "profile_cnn":
        model = ProfileCNN()
    else:
        model = DestripingUNet()
    model = model.to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    image = load_image(Path(args.input))
    oriented = image.T.copy() if args.orientation == "horizontal" else image
    tensor = torch.from_numpy(oriented[None, None]).to(device)
    with torch.inference_mode():
        if model_type in ("profile_cnn", "periodic_profile_cnn"):
            stripe_profile, _ = model(tensor.median(dim=-2).values)
            stripe_line = stripe_profile[0, 0].cpu().numpy()
            mask_line = mask_from_profile(stripe_line)
            stripe = np.broadcast_to(stripe_line[None, :], oriented.shape).copy()
            mask = np.broadcast_to(mask_line[None, :], oriented.shape).copy()
        else:
            stripe_tensor, mask_logits = model(tensor)
            stripe = stripe_tensor[0, 0].cpu().numpy()
            mask = (torch.sigmoid(mask_logits[0, 0]) >= args.threshold).cpu().numpy()
    if args.orientation == "horizontal":
        stripe, mask = stripe.T.copy(), mask.T.copy()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "corrected.npy", image - stripe)
    np.save(output_dir / "stripe_estimate.npy", stripe)
    np.save(output_dir / "detection_mask.npy", mask.astype(np.uint8))


if __name__ == "__main__":
    main()
