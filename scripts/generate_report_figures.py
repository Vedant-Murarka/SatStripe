"""Generate the DASID report figures from the current app and saved MODIS run."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "report"
SCENE = "MOD021KM.A2024167.0255.061.2024167131159"
SCENE_DIR = ROOT / "data" / "processed" / "modis_scenes" / SCENE
PRED_DIR = ROOT / "outputs" / "modis_periodic_cnn" / SCENE
STRENGTH = 0.75

NAVY = "#17324D"
BLUE = "#377AA8"
TEAL = "#2A8C82"
ORANGE = "#D98437"
PALE = "#EFF4F7"
PALE_BLUE = "#E5F0F6"
PALE_TEAL = "#E5F2EF"
TEXT = "#263746"
MUTED = "#637586"
WHITE = "#FFFFFF"
RED = "#C84C4C"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "savefig.facecolor": WHITE,
    }
)


def save_figure(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def box(ax, xy, width, height, title, detail="", face=PALE, edge=BLUE, title_size=10):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=1.2,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height * 0.64, title, ha="center", va="center", color=NAVY,
            weight="bold", fontsize=title_size, wrap=True)
    if detail:
        ax.text(x + width / 2, y + height * 0.30, detail, ha="center", va="center", color=MUTED,
                fontsize=8.3, linespacing=1.25, wrap=True)
    return patch


def arrow(ax, start, end, color=BLUE, lw=1.6, connectionstyle="arc3"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            color=color,
            connectionstyle=connectionstyle,
        )
    )


def fig_4_1_pipeline():
    fig, ax = plt.subplots(figsize=(14.4, 6.2))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.text(0.30, 5.80, "DASID processing pipeline", fontsize=17, weight="bold", color=NAVY)
    ax.text(0.30, 5.46, "Single-band input → line-profile estimate → period-constrained correction",
            fontsize=10, color=MUTED)

    w, h = 2.72, 1.15
    top_y, bottom_y = 3.65, 1.72
    top_xs = [0.35, 3.82, 7.29, 10.76]
    top_nodes = [
        ("Single-band image", "PNG / JPEG / TIFF\nor 2D NPY", PALE_BLUE, BLUE),
        ("Validate & normalize", "Valid pixels; percentiles\np1–p99 mapped to [0, 1]", PALE, BLUE),
        ("Orient & estimate profile", "Median intensity across\neach image line", PALE, BLUE),
        ("Periodic-profile CNN", "1D CNN estimates the\nline-wise correction", PALE_TEAL, TEAL),
    ]
    for x, (title, detail, face, edge) in zip(top_xs, top_nodes):
        box(ax, (x, top_y), w, h, title, detail, face=face, edge=edge, title_size=10)
    for x in top_xs[:-1]:
        arrow(ax, (x + w + 0.08, top_y + h / 2), (x + 3.38, top_y + h / 2))

    bottom_xs = [10.76, 7.29, 3.82]
    bottom_nodes = [
        ("10-line projection", "Average by phase; center\nto zero mean; repeat", PALE_TEAL, TEAL),
        ("Apply strength", "Corrected = input − α ×\nestimated correction", PALE_BLUE, BLUE),
        ("Outputs", "Corrected image, estimate,\ncandidate mask, RMS", PALE, BLUE),
    ]
    for x, (title, detail, face, edge) in zip(bottom_xs, bottom_nodes):
        box(ax, (x, bottom_y), w, h, title, detail, face=face, edge=edge, title_size=10)
    arrow(ax, (12.12, top_y - 0.05), (12.12, bottom_y + h + 0.05), color=TEAL)
    arrow(ax, (10.68, bottom_y + h / 2), (10.08, bottom_y + h / 2))
    arrow(ax, (7.21, bottom_y + h / 2), (6.62, bottom_y + h / 2))

    ax.text(0.38, 0.94,
            "Horizontal mode transposes the image for profile estimation; vertical mode uses it as-is. The candidate mask thresholds predicted correction magnitude.",
            color=TEXT, fontsize=8.7)
    ax.text(0.38, 0.52,
            "Scope: additive striping with a repeating 10-line profile. Transmission data loss and missing-data wedges are outside scope.",
            color=MUTED, fontsize=8.7)
    save_figure(fig, "fig_4_1_dasid_processing_pipeline")


def fig_4_2_architecture():
    fig, ax = plt.subplots(figsize=(14.4, 7.2))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.text(0.25, 6.82, "Period-constrained profile CNN", fontsize=17, weight="bold", color=NAVY)
    ax.text(0.25, 6.49, "A 1D network predicts a correction profile; the stripe output is projected onto a repeating 10-line cycle.",
            fontsize=9.5, color=MUTED)

    y, h = 4.46, 1.24
    box(ax, (0.35, y), 1.55, h, "Input profile", "1 × L median\nline intensities", face=PALE_BLUE, title_size=9.4)
    box(ax, (2.18, y), 1.72, h, "Input convolution", "Conv1D k=5\n1 → 32 channels\nGN(8) + SiLU", face=PALE, title_size=9.2)
    box(ax, (4.20, y - 0.14), 2.75, 1.52, "Residual feature stack", "3 blocks · 32 channels\nPer block: k=5, dilation 1 / 2 / 4\nGN(8) + SiLU; k=3 + GN(8)\nSkip addition + SiLU", face=PALE_TEAL, edge=TEAL, title_size=10)
    box(ax, (7.34, 4.86), 1.55, 0.92, "Stripe head", "Conv1D k=1\nraw correction", face=PALE_BLUE, title_size=9.4)
    box(ax, (7.34, 3.45), 1.55, 0.92, "Mask head", "Conv1D k=1\nauxiliary logits", face=PALE, title_size=9.4)
    box(ax, (9.35, 4.86), 1.76, 0.92, "Group by phase", "indices mod 10\nmean each phase", face=PALE_TEAL, edge=TEAL, title_size=9.2)
    box(ax, (11.55, 4.86), 1.76, 0.92, "Center & repeat", "zero-mean 10 values\nrepeat across L", face=PALE_TEAL, edge=TEAL, title_size=9.2)
    arrow(ax, (1.96, y + h / 2), (2.13, y + h / 2))
    arrow(ax, (3.96, y + h / 2), (4.14, y + h / 2))
    arrow(ax, (7.00, 5.15), (7.28, 5.28))
    arrow(ax, (7.00, 4.88), (7.28, 3.93), color=MUTED)
    arrow(ax, (8.93, 5.32), (9.29, 5.32))
    arrow(ax, (11.15, 5.32), (11.49, 5.32), color=TEAL)

    box(ax, (11.55, 2.42), 1.76, 1.00, "Estimated profile", "10-line correction\nrepeated over image", face=PALE_BLUE, title_size=9.2)
    arrow(ax, (12.43, 4.80), (12.43, 3.48), color=TEAL)
    box(ax, (8.70, 2.42), 2.30, 1.00, "Corrected image", "input − strength ×\nestimated profile", face=PALE_BLUE, title_size=9.4)
    arrow(ax, (11.49, 2.92), (11.06, 2.92))
    box(ax, (5.45, 2.42), 2.55, 1.00, "App candidate mask", "robust threshold on |profile|;\nmask-head logits unused at inference", face="#F7F1E9", edge=ORANGE, title_size=9.2)
    ax.plot([12.43, 12.43, 6.72], [2.40, 1.92, 1.92], color=ORANGE, linewidth=1.5)
    arrow(ax, (6.72, 1.94), (6.72, 2.36), color=ORANGE)

    ax.text(0.35, 1.48,
            "Period = 10 lines · base width = 32 · the zero-mean phase constraint prevents a global brightness shift.",
            fontsize=9, color=TEXT)
    ax.text(0.35, 1.08,
            "The model returns auxiliary mask logits, but the app’s displayed candidate mask is created from the predicted correction profile.",
            fontsize=8.7, color=MUTED)
    save_figure(fig, "fig_4_2_periodic_profile_cnn_architecture")


def load_scene_arrays():
    required = [
        SCENE_DIR / "band30_normalized.npy",
        SCENE_DIR / "band30_valid_mask.npy",
        PRED_DIR / "stripe_estimate.npy",
        PRED_DIR / "detection_mask.npy",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing prepared input or saved inference arrays:\n" + "\n".join(missing))
    image = np.load(required[0], allow_pickle=False).astype(np.float32)
    valid = np.load(required[1], allow_pickle=False).astype(bool)
    estimated_full = np.load(required[2], allow_pickle=False).astype(np.float32)
    mask = np.load(required[3], allow_pickle=False).astype(bool)
    applied = estimated_full * STRENGTH
    corrected = image - applied
    corrected[~valid] = np.nan
    return image, corrected, applied, mask & valid, valid


def phase_rms_percent(image, valid, period=10, window=101):
    profile = np.nanmedian(np.where(valid, image, np.nan), axis=1)
    finite = np.isfinite(profile)
    profile = np.interp(np.arange(profile.size), np.flatnonzero(finite), profile[finite])
    window = min(window, profile.size if profile.size % 2 else profile.size - 1)
    window = max(window, 3)
    if window % 2 == 0:
        window -= 1
    half = window // 2
    smooth = np.convolve(
        np.pad(profile, (half, half), mode="reflect"),
        np.ones(window, dtype=np.float32) / window,
        mode="valid",
    )
    residual = profile - smooth
    phases = np.array([np.median(residual[p::period]) for p in range(period)])
    phases -= phases.mean()
    scene_median = abs(float(np.nanmedian(np.where(valid, image, np.nan))))
    return float(np.sqrt(np.mean(phases**2)) / max(scene_median, 1e-8) * 100)


def fig_6_2_comparison(image, corrected, valid):
    # A fixed crop is used in both panels; full scenes are shown above it.
    r0, r1 = int(image.shape[0] * 0.34), int(image.shape[0] * 0.66)
    c0, c1 = int(image.shape[1] * 0.28), int(image.shape[1] * 0.72)
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.1), gridspec_kw={"height_ratios": [1.18, 1]})
    panels = [
        (axes[0, 0], image, "Input · full MODIS band 30"),
        (axes[0, 1], corrected, f"Corrected · full scene (strength {STRENGTH:.2f})"),
        (axes[1, 0], image[r0:r1, c0:c1], "Input · enlarged detail"),
        (axes[1, 1], corrected[r0:r1, c0:c1], "Corrected · same detail"),
    ]
    for ax, data, title in panels:
        ax.imshow(np.ma.masked_invalid(data), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, color=NAVY, pad=8, weight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor=ORANGE, linewidth=1.5))
    fig.suptitle("Input and DASID-corrected image", fontsize=16, weight="bold", color=NAVY, y=0.99)
    fig.text(0.5, 0.015,
             f"Terra MODIS MOD021KM band 30 · {SCENE} · same normalized grayscale stretch in all panels · saved CNN profile scaled by α={STRENGTH:.2f}",
             ha="center", fontsize=8.3, color=MUTED)
    fig.tight_layout(rect=(0.02, 0.045, 0.98, 0.96))
    save_figure(fig, "fig_6_2_input_and_corrected_image")


def fig_6_3_diagnostics(image, corrected, applied, mask, valid):
    before = phase_rms_percent(image, valid)
    after = phase_rms_percent(corrected, valid)
    reduction = 100 * (before - after) / before if before > 1e-8 else 0.0
    correction_limit = max(float(np.nanpercentile(np.abs(applied), 99.5)), 1e-7)
    coverage = float(mask[valid].mean() * 100)

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.0), gridspec_kw={"width_ratios": [1.12, 1.12, 0.92]})
    estimate = np.ma.masked_invalid(applied)
    im0 = axes[0].imshow(estimate, cmap="RdBu_r", vmin=-correction_limit, vmax=correction_limit,
                         aspect="auto", interpolation="nearest")
    axes[0].set_title("Estimated correction", color=NAVY, weight="bold")
    axes[0].set_xlabel("Sample")
    axes[0].set_ylabel("Line")
    colorbar = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)
    colorbar.set_label("Applied correction (normalized intensity)", fontsize=8)

    axes[1].imshow(np.ma.masked_invalid(image), cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay[mask] = (0.78, 0.18, 0.16, 0.72)
    axes[1].imshow(overlay, aspect="auto", interpolation="nearest")
    axes[1].set_title("Candidate stripe mask", color=NAVY, weight="bold")
    axes[1].set_xlabel("Sample")
    axes[1].set_ylabel("Line")
    axes[1].text(0.02, 0.02, f"Positive coverage: {coverage:.1f}%", transform=axes[1].transAxes,
                 color=WHITE, fontsize=8, bbox={"facecolor": NAVY, "alpha": 0.8, "pad": 3, "edgecolor": "none"})

    ax = axes[2]
    bars = ax.bar([0, 1], [before, after], color=["#7E9BAF", TEAL], width=0.62)
    ax.set_xticks([0, 1], ["Input", "Corrected"])
    ax.set_ylabel("10-line phase RMS (%)")
    ax.set_title("10-line phase diagnostic", color=NAVY, weight="bold")
    ax.grid(axis="y", color="#DCE4EA", linewidth=0.7)
    ax.set_axisbelow(True)
    top = max(before, after) * 1.32
    ax.set_ylim(0, top)
    for bar, value in zip(bars, (before, after)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.035,
                f"{value:.3f}%", ha="center", va="bottom", color=TEXT, fontsize=9, weight="bold")
    ax.text(0.5, 0.93, f"Measured reduction: {reduction:+.1f}%", transform=ax.transAxes,
            ha="center", va="top", color=NAVY, fontsize=9.2, weight="bold",
            bbox={"facecolor": PALE_BLUE, "edgecolor": "none", "boxstyle": "round,pad=0.35"})

    fig.suptitle("DASID correction diagnostics", fontsize=16, weight="bold", color=NAVY, y=1.02)
    fig.text(0.5, -0.015,
             "MODIS band 30 · 10-row phase residual after 101-row smooth-trend removal · α=0.75 · diagnostic only, no clean reference",
             ha="center", fontsize=8.2, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    save_figure(fig, "fig_6_3_correction_mask_phase_rms")
    return before, after, reduction, coverage


def main():
    fig_4_1_pipeline()
    fig_4_2_architecture()
    image, corrected, applied, mask, valid = load_scene_arrays()
    fig_6_2_comparison(image, corrected, valid)
    before, after, reduction, coverage = fig_6_3_diagnostics(image, corrected, applied, mask, valid)
    print(f"Figures saved to {FIG_DIR}")
    print(f"Scene: {SCENE}; strength={STRENGTH:.2f}")
    print(f"10-line phase RMS: {before:.4f}% -> {after:.4f}% (reduction {reduction:+.1f}%)")
    print(f"Candidate mask positive coverage: {coverage:.2f}%")


if __name__ == "__main__":
    main()
