from pathlib import Path

import numpy as np
import torch

from destriping.data import mask_from_profile
from destriping.model import PeriodicProfileCNN


def load_periodic_model(checkpoint_path: str | Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("model_type") != "periodic_profile_cnn":
        raise ValueError("Select a periodic-profile CNN checkpoint for the Streamlit app.")
    model = PeriodicProfileCNN(period=checkpoint.get("period", 10)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, device


def normalize_image(image: np.ndarray):
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("Upload a single grayscale band or a 2D .npy array.")
    valid = np.isfinite(image)
    if valid.sum() < 128 * 128:
        raise ValueError("The image needs at least 128 x 128 valid pixels.")
    low, high = np.percentile(image[valid], (1, 99))
    if not np.isfinite(high - low) or high <= low:
        raise ValueError("The uploaded image has no usable intensity range.")
    normalized = np.zeros(image.shape, dtype=np.float32)
    normalized[valid] = np.clip((image[valid] - low) / (high - low), 0.0, 1.0)
    return normalized, valid, float(low), float(high)


def predict_normalized(image, valid, model, device, orientation="horizontal", strength=1.0):
    if orientation not in ("horizontal", "vertical"):
        raise ValueError("orientation must be horizontal or vertical")
    oriented = image.T.copy() if orientation == "horizontal" else image
    oriented_valid = valid.T if orientation == "horizontal" else valid
    profile = np.nanmedian(np.where(oriented_valid, oriented, np.nan), axis=0)
    finite = np.isfinite(profile)
    if finite.sum() < 10:
        raise ValueError("Not enough valid lines to estimate a stripe profile.")
    profile = np.interp(np.arange(profile.size), np.flatnonzero(finite), profile[finite]).astype(np.float32)
    tensor = torch.from_numpy(profile[None, None]).to(device)
    with torch.inference_mode():
        stripe_tensor, _ = model(tensor)
    stripe_profile = stripe_tensor[0, 0].cpu().numpy()
    stripe = np.broadcast_to(stripe_profile[None, :], oriented.shape).copy()
    mask_line = mask_from_profile(stripe_profile)
    mask = np.broadcast_to(mask_line[None, :], oriented.shape).copy()
    if orientation == "horizontal":
        stripe, mask = stripe.T.copy(), mask.T.copy()
    corrected = image - float(strength) * stripe
    corrected[~valid] = np.nan
    stripe[~valid] = np.nan
    mask = mask.astype(bool) & valid
    return corrected, stripe, mask


def phase_rms_percent(image, valid, orientation="horizontal", period=10, window=101):
    profile_axis = 1 if orientation == "horizontal" else 0
    profile = np.nanmedian(np.where(valid, image, np.nan), axis=profile_axis)
    finite = np.isfinite(profile)
    if finite.sum() < 10:
        return float("nan")
    profile = np.interp(np.arange(profile.size), np.flatnonzero(finite), profile[finite])
    window = min(window, profile.size if profile.size % 2 else profile.size - 1)
    window = max(window, 3)
    if window % 2 == 0:
        window -= 1
    half = window // 2
    smooth = np.convolve(
        np.pad(profile, (half, half), mode="reflect"),
        np.ones(window) / window,
        mode="valid",
    )
    residual = profile - smooth
    phases = np.array([np.median(residual[index::period]) for index in range(period)])
    phases -= phases.mean()
    median = abs(float(np.nanmedian(np.where(valid, image, np.nan))))
    return float(np.sqrt(np.mean(phases**2)) / max(median, 1e-8) * 100)
