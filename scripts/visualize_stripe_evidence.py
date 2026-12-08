import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


parser = argparse.ArgumentParser(description="Visualize the measured 10-row banding indicator.")
parser.add_argument(
    "--scene-dir",
    type=Path,
    default=Path("data/processed/modis_scenes/MOD021KM.A2018166.0345.061.2018166133345"),
)
args = parser.parse_args()

image = np.load(args.scene_dir / "band30_normalized.npy", allow_pickle=False)
valid = np.load(args.scene_dir / "band30_valid_mask.npy", allow_pickle=False).astype(bool)
profile = np.nanmedian(np.where(valid, image, np.nan), axis=1)
profile = np.interp(np.arange(profile.size), np.flatnonzero(np.isfinite(profile)), profile[np.isfinite(profile)])
smooth = np.convolve(np.pad(profile, (50, 50), mode="reflect"), np.ones(101) / 101, mode="valid")
residual = profile - smooth
phases = np.array([np.median(residual[p::10]) for p in range(10)])
phases -= phases.mean()
phases_pct = 100 * phases / abs(np.nanmedian(image[valid]))
marked_phases = np.argsort(np.abs(phases))[-2:]
marked_rows = np.isin(np.arange(image.shape[0]) % 10, marked_phases)

overlay = np.zeros((*image.shape, 4), dtype=np.float32)
overlay[marked_rows, :, :] = (1.0, 0.1, 0.1, 0.22)
fig, (image_ax, phase_ax) = plt.subplots(1, 2, figsize=(12, 8), gridspec_kw={"width_ratios": [1.35, 1]})
image_ax.imshow(image, cmap="gray", vmin=0, vmax=1)
image_ax.imshow(overlay)
image_ax.set_title("Input band 30\nRed = two strongest measured row phases")
image_ax.set_xlabel("Sample")
image_ax.set_ylabel("Along-track row")
phase_ax.bar(np.arange(10), phases_pct, color=["#d9534f" if p in marked_phases else "#7a9e9f" for p in range(10)])
phase_ax.axhline(0, color="black", linewidth=0.8)
phase_ax.set_xticks(range(10))
phase_ax.set_xlabel("Row phase (row index mod 10)")
phase_ax.set_ylabel("Median residual (% of image median)")
phase_ax.set_title("Measured repeating 10-row component")
phase_ax.legend(handles=[Patch(facecolor="#d9534f", label="Phases highlighted on input")])
fig.suptitle("Detected stripe-like periodic signal (diagnostic overlay, not visible stripe labels)")
fig.tight_layout()
output = args.scene_dir / "striping_evidence.png"
fig.savefig(output, dpi=180)
print(f"Saved {output}")
